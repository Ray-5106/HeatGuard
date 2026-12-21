"""
HeatGuard / HopKAN -- PHASE 3: attribution faithfulness (deletion/insertion).

Question: does the grad x input attribution actually identify the features
driving HopKAN's anomaly score, or is it decoration?

Protocol (RISE/ROAD-style, adapted to tabular windows):
  For each seed: train HopKAN_full, score all windows, take the anomalous
  windows (y==1). For each such window:
    DELETION : replace features one at a time -- most-attributed first --
               with the normal-training mean (0 in standardized space).
               Faithful attribution => score collapses fast => LOW curve AUC.
    INSERTION: start from the all-normal baseline and re-insert features
               most-attributed first. Faithful => score recovers fast =>
               HIGH curve AUC.
  Baseline: same curves with RANDOM feature order (5 permutations, averaged).
  Scores mapped through the norm01 fitted on the original window scores so
  curves are comparable across windows/seeds.

Outputs:
  HeatGuard_faithfulness.csv        per-seed deletion/insertion AUCs
  HeatGuard_result_faithfulness.png mean curves, attribution vs random
"""
import os, math
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax, jax.numpy as jnp
from jax.example_libraries import optimizers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))
SEEDS = [42, 7, 123, 2026, 555]
N_RAND_PERMS = 5

# ---- data (identical recipe to HeatGuard_ablation.py) ----------------------
def make_session(seed):
    rng = np.random.default_rng(seed)
    T = 60 * 60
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
    return dict(X=X_all, y=y, idx_fit=idx_tr[:-n_val], idx_val=idx_tr[-n_val:],
                feat_names=list(W.columns))

# ---- HopKAN core (same as ablation) ----------------------------------------
GRID_SIZE, SPLINE_K, GRID_RANGE = 5, 3, (-3.0, 3.0)
h = (GRID_RANGE[1]-GRID_RANGE[0]) / GRID_SIZE
KNOTS = jnp.arange(-SPLINE_K, GRID_SIZE+SPLINE_K+1, dtype=jnp.float32) * h + GRID_RANGE[0]
N_BASIS = GRID_SIZE + SPLINE_K
D_Z, N_MEM, BETA_TRAIN = 8, 32, 4.0

def kan_init(key, d_in, d_out):
    k1, k2 = jax.random.split(key)
    return {"spline_w": jax.random.normal(k1, (d_out, d_in, N_BASIS)) * 0.1,
            "base_w":   jax.random.normal(k2, (d_out, d_in)) / math.sqrt(d_in)}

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

def kan_apply(p, x):
    base = jax.nn.silu(x) @ p["base_w"].T
    spl = jnp.einsum("bin,oin->bo", b_splines(x), p["spline_w"])
    return base + spl

def normalize(v):
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def train_hopkan(model_seed, X_fit, d_in):
    key = jax.random.PRNGKey(model_seed)
    k1, k2, k3 = jax.random.split(key, 3)
    params = {"kan1": kan_init(k1, d_in, 24), "kan2": kan_init(k2, 24, D_Z),
              "M": jax.random.normal(k3, (N_MEM, D_Z)) / math.sqrt(D_Z)}

    def enc(p, x):
        return normalize(kan_apply(p["kan2"], kan_apply(p["kan1"], x)))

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
        opt_state, _ = step(epoch, opt_state)
    return get_params(opt_state), enc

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

# ---- faithfulness ----------------------------------------------------------
def curve_auc(curve):
    x = np.linspace(0, 1, len(curve))
    return np.trapz(curve, x)

rows, del_curves, ins_curves = [], {"attr": [], "rand": []}, {"attr": [], "rand": []}
for seed in SEEDS:
    print(f"=== seed {seed} ===", flush=True)
    D = make_session(seed)
    X, Xfit, Xval = D["X"], D["X"][D["idx_fit"]], np.array(D["X"][D["idx_val"]])
    params, enc = train_hopkan(seed, Xfit, X.shape[1])
    Z_store = enc(params, jnp.array(Xfit))

    def energy(xx, beta):
        sim = enc(params, xx) @ Z_store.T
        return -(1.0/beta) * jax.scipy.special.logsumexp(beta * sim, axis=1)

    beta = calibrate_beta(energy, Xval)
    s_all = np.array(energy(jnp.array(X), beta))
    lo, hi = s_all.min(), s_all.max()
    n01 = lambda s: (s - lo) / (hi - lo + 1e-9)

    grad_fn = jax.jit(jax.grad(lambda xx: energy(xx, beta).sum()))
    energy_j = jax.jit(lambda xx: energy(xx, beta))

    anom_idx = np.where(D["y"] == 1)[0]
    d = X.shape[1]
    perm_rng = np.random.default_rng(seed)

    def run_curves(x0, order):
        # deletion: progressively zero features in `order`
        dele, ins = [], []
        x_del = x0.copy()
        x_ins = np.zeros_like(x0)
        dele.append(x_del.copy()); ins.append(x_ins.copy())
        for j in order:
            x_del[j] = 0.0
            x_ins[j] = x0[j]
            dele.append(x_del.copy()); ins.append(x_ins.copy())
        batch = jnp.array(np.stack(dele + ins))
        s = n01(np.array(energy_j(batch)))
        return s[:d+1], s[d+1:]

    dA, dR, iA, iR = [], [], [], []
    for i in anom_idx:
        x0 = X[i].copy()
        attr = np.array(grad_fn(jnp.array(X[i:i+1])) * X[i:i+1])[0]
        order_attr = list(np.argsort(-np.abs(attr)))
        dc, ic = run_curves(x0, order_attr)
        dA.append(dc); iA.append(ic)
        # random baseline, averaged over permutations
        dcs, ics = [], []
        for _ in range(N_RAND_PERMS):
            order_r = list(perm_rng.permutation(d))
            dc_r, ic_r = run_curves(x0, order_r)
            dcs.append(dc_r); ics.append(ic_r)
        dR.append(np.mean(dcs, 0)); iR.append(np.mean(ics, 0))

    dA, dR, iA, iR = map(lambda a: np.mean(a, 0), (dA, dR, iA, iR))
    del_curves["attr"].append(dA); del_curves["rand"].append(dR)
    ins_curves["attr"].append(iA); ins_curves["rand"].append(iR)
    row = dict(seed=seed, beta=beta, n_anom=len(anom_idx),
               del_AUC_attr=curve_auc(dA), del_AUC_rand=curve_auc(dR),
               ins_AUC_attr=curve_auc(iA), ins_AUC_rand=curve_auc(iR))
    rows.append(row)
    print("  " + " ".join(f"{k}={v:.3f}" for k, v in row.items()
                          if isinstance(v, float)), flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "HeatGuard_faithfulness.csv"), index=False)
m = res.mean(numeric_only=True)
print("\n=== MEAN over seeds ===")
print(f"deletion  AUC: attr {m.del_AUC_attr:.3f} vs random {m.del_AUC_rand:.3f} (lower=better)")
print(f"insertion AUC: attr {m.ins_AUC_attr:.3f} vs random {m.ins_AUC_rand:.3f} (higher=better)")

# ---- figure ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
xfrac = np.linspace(0, 1, len(del_curves["attr"][0]))
for ax, curves, title, better in [
        (axes[0], del_curves, "Deletion (remove top-attributed first)", "lower = faithful"),
        (axes[1], ins_curves, "Insertion (add top-attributed first)", "higher = faithful")]:
    a = np.mean(curves["attr"], 0); r = np.mean(curves["rand"], 0)
    a_sd = np.std(curves["attr"], 0); r_sd = np.std(curves["rand"], 0)
    ax.plot(xfrac, a, color="#8E44AD", lw=2.2,
            label=f"grad x input (AUC {curve_auc(a):.3f})")
    ax.fill_between(xfrac, a-a_sd, a+a_sd, color="#8E44AD", alpha=0.15)
    ax.plot(xfrac, r, color="#95A5A6", lw=1.6, ls="--",
            label=f"random order (AUC {curve_auc(r):.3f})")
    ax.fill_between(xfrac, r-r_sd, r+r_sd, color="#95A5A6", alpha=0.15)
    ax.set_title(f"{title}\n({better})", fontsize=10)
    ax.set_xlabel("fraction of features modified")
    ax.set_ylabel("normalized anomaly score")
    ax.legend(fontsize=8)
plt.suptitle("HopKAN attribution faithfulness -- mean over 5 seeds, anomalous windows", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "HeatGuard_result_faithfulness.png"), dpi=150,
            bbox_inches="tight")
print("DONE", flush=True)
