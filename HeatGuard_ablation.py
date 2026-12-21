"""
HeatGuard / HopKAN -- PHASE 2: multi-seed ablation harness.

Derived from HeatGuard_hopkan.py (same data recipe, features, PSI labels,
alarm logic, metrics). Runs 6 model variants x N_SEEDS seeds; each seed
changes BOTH the synthetic session noise and the model init.

Variants
  HopKAN_full     : KAN encoder + stored-pattern Hopfield energy  (current model)
  HopKAN_slots    : KAN encoder + LEARNED-slot retrieval mismatch (no stored patterns)
  KAN_kNN         : KAN encoder, no Hopfield -- score = mean top-k latent distance
  MLP_Hopfield    : plain MLP (SiLU) encoder, no splines + stored-pattern energy
  MLP_kNN         : plain MLP encoder + kNN score (no Hopfield at all)
  Raw_Hopfield    : no learned encoder -- Hopfield energy on standardized features

Baselines per seed: IsolationForest, OneClassSVM.

Outputs:
  HeatGuard_ablation_results.csv   (per-run rows)
  HeatGuard_ablation_summary.csv   (mean +/- std per variant)
"""
import os, math, json, sys
import numpy as np, pandas as pd
import jax, jax.numpy as jnp
from jax.example_libraries import optimizers
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))
N_SEEDS = 5
SEEDS = [42, 7, 123, 2026, 555]

# ---------------------------------------------------------------- data ----
def make_session(seed):
    rng = np.random.default_rng(seed)
    fs, T = 1, 60 * 60
    t = np.arange(T)
    ramp_start = 38 * 60

    def ramp(x, start, lo, hi, dur):
        y = np.full_like(x, lo, dtype=float)
        m = x >= start
        y[m] = lo + (hi - lo) * np.clip((x[m] - start) / dur, 0, 1)
        return y

    HR    = 75 + ramp(t, ramp_start, 0, 70, 18*60) + rng.normal(0, 2.5, T)
    skinT = 33 + ramp(t, ramp_start, 0, 5.5, 20*60) + rng.normal(0, 0.08, T)
    EDA   = 2.0 + ramp(t, ramp_start, 0, 6, 16*60)
    EDA  += rng.normal(0, 0.15, T) + (t > ramp_start) * rng.normal(0, 0.4, T)
    ambT  = 30 + ramp(t, ramp_start, 0, 8, 22*60) + rng.normal(0, 0.2, T)
    humid = 55 + rng.normal(0, 1.5, T)
    df = pd.DataFrame(dict(t=t, HR=HR, skinT=skinT, EDA=EDA, ambT=ambT, humid=humid))

    T0, HR0 = df.skinT[:300].mean(), df.HR[:300].mean()
    df["PSI"] = np.clip(5*(df.skinT-T0)/(39.5-T0) + 5*(df.HR-HR0)/(180-HR0), 0, 10)
    event_t = int(np.where(df.PSI.values >= 7.5)[0][0])

    WIN, STRIDE = 60, 10
    sig_cols = ["HR", "skinT", "EDA", "ambT", "humid"]
    def slope(a):
        x = np.arange(len(a)); return np.polyfit(x, a, 1)[0]
    rows, w_end = [], []
    for s in range(0, T-WIN+1, STRIDE):
        w = df.iloc[s:s+WIN]; feat = {}
        for c in sig_cols:
            feat[f"{c}_mean"] = w[c].mean(); feat[f"{c}_std"] = w[c].std()
            feat[f"{c}_slope"] = slope(w[c].values)
        feat["heat_index"] = w.ambT.mean() + 0.05*w.humid.mean()
        rows.append(feat); w_end.append(s+WIN)
    W = pd.DataFrame(rows); w_end = np.array(w_end)
    y = (w_end >= event_t).astype(int)

    train_mask = w_end <= 30*60
    scaler = StandardScaler().fit(W[train_mask].values)
    X_all = scaler.transform(W.values).astype(np.float32)
    idx_tr = np.where(train_mask)[0]
    n_val = max(8, int(0.2*len(idx_tr)))
    return dict(X=X_all, y=y, w_end=w_end, event_t=event_t, train_mask=train_mask,
                idx_fit=idx_tr[:-n_val], idx_val=idx_tr[-n_val:],
                feat_names=list(W.columns))

# ------------------------------------------------------------- KAN core ----
GRID_SIZE, SPLINE_K, GRID_RANGE = 5, 3, (-3.0, 3.0)
h = (GRID_RANGE[1]-GRID_RANGE[0]) / GRID_SIZE
KNOTS = jnp.arange(-SPLINE_K, GRID_SIZE+SPLINE_K+1, dtype=jnp.float32) * h + GRID_RANGE[0]
N_BASIS = GRID_SIZE + SPLINE_K
D_Z, N_MEM, BETA_TRAIN = 8, 32, 4.0

def kan_init(key, d_in, d_out, spline=True):
    k1, k2 = jax.random.split(key)
    p = {"base_w": jax.random.normal(k2, (d_out, d_in)) / math.sqrt(d_in)}
    p["spline_w"] = (jax.random.normal(k1, (d_out, d_in, N_BASIS)) * 0.1
                     if spline else jnp.zeros((d_out, d_in, N_BASIS)))
    return p

def b_splines(x):
    g = KNOTS
    x = jnp.clip(x, g[SPLINE_K], g[-SPLINE_K-1])
    x = x[..., None]
    B = ((x >= g[:-1]) & (x < g[1:])).astype(jnp.float32)
    for k in range(1, SPLINE_K+1):
        left  = (x - g[:-(k+1)]) / (g[k:-1] - g[:-(k+1)]) * B[..., :-1]
        right = (g[k+1:] - x) / (g[k+1:] - g[1:-k]) * B[..., 1:]
        B = left + right
    return B

def kan_apply(p, x, use_spline=True):
    base = jax.nn.silu(x) @ p["base_w"].T
    if not use_spline:
        return base
    spl = jnp.einsum("bin,oin->bo", b_splines(x), p["spline_w"])
    return base + spl

def normalize(v):
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# ------------------------------------------------- encoder train (shared) ----
def train_encoder(model_seed, X_fit, d_in, use_spline):
    key = jax.random.PRNGKey(model_seed)
    k1, k2, k3 = jax.random.split(key, 3)
    params = {"kan1": kan_init(k1, d_in, 24, spline=use_spline),
              "kan2": kan_init(k2, 24, D_Z, spline=use_spline),
              "M":    jax.random.normal(k3, (N_MEM, D_Z)) / math.sqrt(D_Z)}

    def enc(p, x):
        return normalize(kan_apply(p["kan2"], kan_apply(p["kan1"], x, use_spline), use_spline))

    def loss_fn(p, x):
        z = enc(p, x)
        Mn = normalize(p["M"])
        attn = jax.nn.softmax(BETA_TRAIN * z @ Mn.T, axis=1)
        r = attn @ Mn
        score = ((z - r)**2).sum(1)
        loss_var = jax.nn.relu(0.3 - z.std(0)).mean()
        ent = -(attn * jnp.log(attn + 1e-9)).sum(1).mean()
        return score.mean() + 1.0*loss_var + 0.01*ent

    opt_init, opt_update, get_params = optimizers.adam(5e-3)
    opt_state = opt_init(params)
    Xf = jnp.array(X_fit)

    @jax.jit
    def step(i, opt_state):
        loss, g = jax.value_and_grad(loss_fn)(get_params(opt_state), Xf)
        return opt_update(i, g, opt_state), loss

    for epoch in range(300):
        opt_state, loss = step(epoch, opt_state)
    return get_params(opt_state), enc

# --------------------------------------------------------------- scoring ----
def hop_energy(z_query, Z_store, beta):
    sim = z_query @ Z_store.T
    return -(1.0/beta) * jax.scipy.special.logsumexp(beta * sim, axis=1)

def knn_score(z_query, Z_store, k=5):
    d = ((z_query[:, None, :] - Z_store[None, :, :])**2).sum(-1)
    return jnp.sort(d, axis=1)[:, :k].mean(1)

def slot_mismatch(z_query, M, beta):
    Mn = normalize(M)
    attn = jax.nn.softmax(beta * z_query @ Mn.T, axis=1)
    r = attn @ Mn
    return ((z_query - r)**2).sum(1)

def calibrate_beta(score_fn, Xval, seed=7):
    neg_rng = np.random.default_rng(seed)
    neg_noise = Xval + neg_rng.normal(0, 1.5, Xval.shape).astype(np.float32)
    neg_shuf = Xval.copy()
    for j in range(neg_shuf.shape[1]):
        neg_rng.shuffle(neg_shuf[:, j])
    neg = np.vstack([neg_noise, neg_shuf * 2.0])
    y_cal = np.r_[np.zeros(len(Xval)), np.ones(len(neg))]
    best_beta, best_auc = 4.0, -np.inf
    for b in [0.5, 1, 2, 4, 8, 16, 32]:
        s = np.r_[np.array(score_fn(jnp.array(Xval), b)),
                  np.array(score_fn(jnp.array(neg), b))]
        auc = roc_auc_score(y_cal, s)
        if auc > best_auc:
            best_auc, best_beta = auc, b
    return best_beta

# ----------------------------------------------------------- alarm logic ----
def norm01(a): return (a-a.min())/(a.max()-a.min()+1e-9)

def alarm_leadtime(score, train_mask, w_end, event_t, thr_pct=99.0, persist=4):
    sm = pd.Series(score).rolling(6, min_periods=1).mean().values
    thr = np.percentile(sm[train_mask], thr_pct)
    hot = sm >= thr
    fire = None
    for i in range(len(hot)-persist+1):
        if hot[i:i+persist].all():
            fire = w_end[i]; break
    lead = (event_t - fire) if fire is not None else None
    return lead

def evaluate(name, score, D, rows, seed):
    sc = norm01(np.asarray(score))
    pr = average_precision_score(D["y"], sc)
    roc = roc_auc_score(D["y"], sc)
    lead = alarm_leadtime(sc, D["train_mask"], D["w_end"], D["event_t"])
    rows.append(dict(variant=name, seed=seed, PR_AUC=pr, ROC_AUC=roc,
                     lead_min=(lead/60 if lead is not None else np.nan),
                     fired=int(lead is not None)))
    print(f"  seed {seed} {name:14s} PR {pr:.3f} ROC {roc:.3f} lead "
          f"{lead/60 if lead is not None else float('nan'):.1f}", flush=True)

# ------------------------------------------------------------------ main ----
rows = []
for seed in SEEDS:
    print(f"=== seed {seed} ===", flush=True)
    D = make_session(seed)
    X, Xfit, Xval = D["X"], D["X"][D["idx_fit"]], np.array(D["X"][D["idx_val"]])
    d_in = X.shape[1]

    # ---- KAN encoder (shared by 3 variants)
    pK, encK = train_encoder(seed, Xfit, d_in, use_spline=True)
    Zs_K = encK(pK, jnp.array(Xfit))
    Zall_K = encK(pK, jnp.array(X))

    bK = calibrate_beta(lambda xx, b: hop_energy(encK(pK, xx), Zs_K, b), Xval)
    evaluate("HopKAN_full", hop_energy(Zall_K, Zs_K, bK), D, rows, seed)
    evaluate("HopKAN_slots", slot_mismatch(Zall_K, pK["M"], BETA_TRAIN), D, rows, seed)
    evaluate("KAN_kNN", knn_score(Zall_K, Zs_K), D, rows, seed)

    # ---- MLP encoder (no splines)
    pM, encM = train_encoder(seed, Xfit, d_in, use_spline=False)
    Zs_M = encM(pM, jnp.array(Xfit))
    Zall_M = encM(pM, jnp.array(X))
    bM = calibrate_beta(lambda xx, b: hop_energy(encM(pM, xx), Zs_M, b), Xval)
    evaluate("MLP_Hopfield", hop_energy(Zall_M, Zs_M, bM), D, rows, seed)
    evaluate("MLP_kNN", knn_score(Zall_M, Zs_M), D, rows, seed)

    # ---- Raw features + Hopfield energy (no learned encoder)
    Zs_R = normalize(jnp.array(Xfit))
    bR = calibrate_beta(lambda xx, b: hop_energy(normalize(xx), Zs_R, b), Xval)
    evaluate("Raw_Hopfield", hop_energy(normalize(jnp.array(X)), Zs_R, bR), D, rows, seed)

    # ---- classic baselines
    Xtr = X[D["train_mask"]]
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=seed).fit(Xtr)
    evaluate("IsolationForest", -iso.score_samples(X), D, rows, seed)
    ocs = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Xtr)
    evaluate("OneClassSVM", -ocs.decision_function(X), D, rows, seed)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "HeatGuard_ablation_results.csv"), index=False)

summ = res.groupby("variant").agg(
    PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
    ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_std=("ROC_AUC", "std"),
    lead_min_mean=("lead_min", "mean"), lead_min_std=("lead_min", "std"),
    alarms_fired=("fired", "sum")).round(3).sort_values("PR_AUC_mean", ascending=False)
summ.to_csv(os.path.join(OUT, "HeatGuard_ablation_summary.csv"))
print("\n=== SUMMARY (mean over 5 seeds) ==="); print(summ.to_string())
print("DONE", flush=True)
