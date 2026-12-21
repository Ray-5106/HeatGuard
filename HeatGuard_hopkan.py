"""
HeatGuard / HopKAN -- Rung B: the actual model.  (JAX, CPU-friendly, Colab-ready)

HopKAN = KAN encoder (learnable B-spline edge functions) + Modern Hopfield
associative memory (Ramsauer et al. 2020 style softmax retrieval with a
calibrated inverse-temperature beta).

One-class training: the model ONLY ever sees NORMAL windows. It learns to
encode them and store them in memory; at test time, a window whose encoding
the memory cannot retrieve cleanly (large retrieval mismatch) is anomalous.

Uses the exact same synthetic session, windows, features, PSI labels, alarm
logic, and metrics as HeatGuard_pipeline.py so results are directly
comparable to the Isolation Forest / One-Class SVM baselines.

Anti-collapse: a variance regularizer keeps the encoder from mapping
everything to one point (the classic one-class failure mode).

Requires: numpy pandas matplotlib scikit-learn jax  (all preinstalled in Colab)

Outputs (written next to this script):
  HeatGuard_hopkan_results.csv          -- HopKAN vs baselines table
  HeatGuard_result_hopkan_leadtime.png  -- headline lead-time figure
  HeatGuard_result_hopkan_interpret.png -- per-feature attribution at alarm
  HeatGuard_hopkan_model.pkl            -- trained weights (pickle)
"""
import os, math, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax, jax.numpy as jnp
from jax.example_libraries import optimizers
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)

# ======================================================================
# 1. DATA -- identical to HeatGuard_pipeline.py (same seed, same session)
# ======================================================================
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
DANGER = 7.5
event_t = int(np.where(df.PSI.values >= DANGER)[0][0])
print(f"PSI danger crossing at t={event_t}s (min {event_t/60:.1f})")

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
feat_names = list(W.columns)
print(f"{len(W)} windows, {y.sum()} danger, {len(feat_names)} features")

# train = first 30 min (all normal); last 20% of that = validation (normal)
train_mask = w_end <= 30*60
scaler = StandardScaler().fit(W[train_mask].values)
X_all = scaler.transform(W.values).astype(np.float32)
idx_tr = np.where(train_mask)[0]
n_val = max(8, int(0.2*len(idx_tr)))
idx_val, idx_fit = idx_tr[-n_val:], idx_tr[:-n_val]

# ======================================================================
# 2. KAN LAYER -- learnable univariate B-spline function on every edge
#    (efficient-KAN formulation: base SiLU path + spline path)
# ======================================================================
GRID_SIZE, SPLINE_K, GRID_RANGE = 5, 3, (-3.0, 3.0)
h = (GRID_RANGE[1]-GRID_RANGE[0]) / GRID_SIZE
KNOTS = jnp.arange(-SPLINE_K, GRID_SIZE+SPLINE_K+1, dtype=jnp.float32) * h + GRID_RANGE[0]
N_BASIS = GRID_SIZE + SPLINE_K

def kan_init(key, d_in, d_out):
    k1, k2 = jax.random.split(key)
    return {"spline_w": jax.random.normal(k1, (d_out, d_in, N_BASIS)) * 0.1,
            "base_w":   jax.random.normal(k2, (d_out, d_in)) / math.sqrt(d_in)}

def b_splines(x):
    """x: (B, d_in) -> (B, d_in, N_BASIS) via Cox-de Boor recursion."""
    g = KNOTS
    x = jnp.clip(x, g[SPLINE_K], g[-SPLINE_K-1])
    x = x[..., None]                                          # (B, d_in, 1)
    B = ((x >= g[:-1]) & (x < g[1:])).astype(jnp.float32)     # order-0
    for k in range(1, SPLINE_K+1):
        left  = (x - g[:-(k+1)]) / (g[k:-1] - g[:-(k+1)]) * B[..., :-1]
        right = (g[k+1:] - x) / (g[k+1:] - g[1:-k]) * B[..., 1:]
        B = left + right
    return B

def kan_apply(p, x):
    base = jax.nn.silu(x) @ p["base_w"].T                     # residual MLP-ish path
    spl = jnp.einsum("bin,oin->bo", b_splines(x), p["spline_w"])
    return base + spl

# ======================================================================
# 3. MODERN HOPFIELD MEMORY -- learnable patterns, softmax retrieval
#    retrieve(z) = M^T softmax(beta * M z); score = ||z - retrieve(z)||^2
# ======================================================================
D_Z, N_MEM, BETA_TRAIN = 8, 32, 4.0

def normalize(v):  return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def hopkan_apply(params, x, beta):
    z = normalize(kan_apply(params["kan2"], kan_apply(params["kan1"], x)))
    Mn = normalize(params["M"])
    attn = jax.nn.softmax(beta * z @ Mn.T, axis=1)            # (B, n_mem)
    r = attn @ Mn                                             # retrieved pattern
    score = ((z - r)**2).sum(1)                               # retrieval mismatch
    return score, z, attn

# ======================================================================
# 4. ONE-CLASS TRAINING on normal windows only
# ======================================================================
key = jax.random.PRNGKey(42)
k1, k2, k3 = jax.random.split(key, 3)
params = {"kan1": kan_init(k1, X_all.shape[1], 24),
          "kan2": kan_init(k2, 24, D_Z),
          "M":    jax.random.normal(k3, (N_MEM, D_Z)) / math.sqrt(D_Z)}

def loss_fn(params, x):
    score, z, attn = hopkan_apply(params, x, BETA_TRAIN)
    loss_fit = score.mean()                                   # retrieve normals well
    loss_var = jax.nn.relu(0.3 - z.std(0)).mean()             # anti-collapse hinge
    ent = -(attn * jnp.log(attn + 1e-9)).sum(1).mean()        # crisp memory use
    return loss_fit + 1.0*loss_var + 0.01*ent, (loss_fit, z.std(0).mean())

opt_init, opt_update, get_params = optimizers.adam(5e-3)
opt_state = opt_init(params)
Xfit = jnp.array(X_all[idx_fit])

@jax.jit
def step(i, opt_state, x):
    (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(get_params(opt_state), x)
    return opt_update(i, g, opt_state), loss, aux

for epoch in range(300):
    opt_state, loss, (lf, zs) = step(epoch, opt_state, Xfit)
    if epoch % 60 == 0:
        print(f"epoch {epoch:3d} loss {loss:.4f} fit {lf:.4f} zstd {zs:.3f}")
params = get_params(opt_state)

# ======================================================================
# 5. INFERENCE MEMORY = the encoded NORMAL training windows themselves
#    (classic Ramsauer-style associative memory: store normal patterns).
#    Anomaly score = modern Hopfield ENERGY of the query against memory:
#       E(z) = -(1/beta) * logsumexp(beta * z . Z_store)
#    High energy <=> nothing in normal memory matches <=> anomalous.
#    The learned-slot memory above only shapes the encoder during training.
# ======================================================================
def encode(params, x):
    return normalize(kan_apply(params["kan2"], kan_apply(params["kan1"], x)))

Z_store = encode(params, Xfit)                                # (N_normal, D_Z)

def hop_energy(params, x, beta):
    z = encode(params, x)
    sim = z @ Z_store.T                                       # cosine similarities
    return -(1.0/beta) * jax.scipy.special.logsumexp(beta * sim, axis=1)

# ======================================================================
# 5b. BETA CALIBRATION -- normal-only recipe: build synthetic NEGATIVES by
#     corrupting held-out normal windows (noise + feature shuffle), then
#     pick the beta that best separates val-normals from corruptions.
# ======================================================================
Xval = np.array(X_all[idx_val])
neg_rng = np.random.default_rng(7)
neg_noise = Xval + neg_rng.normal(0, 1.5, Xval.shape).astype(np.float32)
neg_shuf = Xval.copy()
for j in range(neg_shuf.shape[1]):
    neg_rng.shuffle(neg_shuf[:, j])
neg = np.vstack([neg_noise, neg_shuf * 2.0])
y_cal = np.r_[np.zeros(len(Xval)), np.ones(len(neg))]

best_beta, best_auc = None, -np.inf
for b in [0.5, 1, 2, 4, 8, 16, 32]:
    s = np.r_[np.array(hop_energy(params, jnp.array(Xval), b)),
              np.array(hop_energy(params, jnp.array(neg), b))]
    auc = roc_auc_score(y_cal, s)
    print(f"beta={b:>4}: normal-vs-corruption AUC {auc:.4f}")
    if auc > best_auc: best_auc, best_beta = auc, b
print(f"calibrated beta = {best_beta}")

score_hop = np.array(hop_energy(params, jnp.array(X_all), best_beta))

# ======================================================================
# 6. BASELINES (same as before) + shared alarm logic and metrics
# ======================================================================
Xtr_s = X_all[train_mask]
iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42).fit(Xtr_s)
ocs = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Xtr_s)
score_iso = -iso.score_samples(X_all)
score_ocs = -ocs.decision_function(X_all)

def norm01(a): return (a-a.min())/(a.max()-a.min()+1e-9)
scores = {"HopKAN": norm01(score_hop),
          "IsolationForest": norm01(score_iso),
          "OneClassSVM": norm01(score_ocs)}

def smooth(a, k=6):
    return pd.Series(a).rolling(k, min_periods=1).mean().values

def alarm_leadtime(score, thr_pct=99.0, persist=4):
    sm = smooth(score)
    thr = np.percentile(sm[train_mask], thr_pct)
    hot = sm >= thr
    fire = None
    for i in range(len(hot)-persist+1):
        if hot[i:i+persist].all(): fire = w_end[i]; break
    lead = (event_t - fire) if fire is not None else None
    return thr, fire, lead, sm

results = {}
for name, sc in scores.items():
    pr, roc = average_precision_score(y, sc), roc_auc_score(y, sc)
    thr, fire, lead, sm = alarm_leadtime(sc)
    results[name] = dict(pr=pr, roc=roc, thr=thr, fire=fire, lead=lead, sm=sm)
    lead_txt = f"{lead}s ({lead/60:.1f} min) EARLY" if lead and lead > 0 else str(lead)
    print(f"{name:16s} PR-AUC={pr:.3f} ROC-AUC={roc:.3f} alarm@{fire}s lead={lead_txt}")

# ======================================================================
# 7. HEADLINE FIGURE -- HopKAN vs baselines lead time
# ======================================================================
colors = {"HopKAN": "#8E44AD", "IsolationForest": "#16A085", "OneClassSVM": "#95A5A6"}
fig, ax = plt.subplots(figsize=(11, 4.8))
wm = w_end/60
for name in ["OneClassSVM", "IsolationForest", "HopKAN"]:
    r = results[name]
    lw = 2.2 if name == "HopKAN" else 1.2
    lbl = f"{name} (lead {r['lead']/60:.1f} min)" if r["lead"] else name
    ax.plot(wm, r["sm"], color=colors[name], lw=lw, label=lbl)
r = results["HopKAN"]
ax.axhline(r["thr"], color=colors["HopKAN"], ls=":", lw=1.2, label="HopKAN alarm threshold")
ax.axvline(event_t/60, color="k", ls="--", lw=1.5, label="PSI danger crossing")
if r["fire"]:
    ax.axvline(r["fire"]/60, color=colors["HopKAN"], ls="-", lw=1.8)
    ax.annotate("", xy=(event_t/60, 0.55), xytext=(r["fire"]/60, 0.55),
                arrowprops=dict(arrowstyle="<->", color="darkviolet", lw=2))
    ax.text((r["fire"]+event_t)/2/60, 0.60, f"HopKAN LEAD TIME\n{r['lead']/60:.1f} min early",
            ha="center", color="darkviolet", fontweight="bold", fontsize=10)
ax.fill_between(wm, 0, 1, where=w_end >= event_t, color="red", alpha=0.06)
ax.set_xlabel("time (minutes)"); ax.set_ylabel("anomaly score (0-1)")
ax.set_title("HopKAN (KAN encoder + Modern Hopfield memory) vs baselines -- early warning")
ax.legend(loc="upper left", fontsize=8, ncol=2); ax.set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "HeatGuard_result_hopkan_leadtime.png"), dpi=150); plt.close()

# ======================================================================
# 8. INTERPRETABILITY -- gradient x input attribution at the alarm window
#    ("why did HopKAN fire?") -- the differentiator claim, demonstrated
# ======================================================================
if r["fire"] is not None:
    i_alarm = int(np.where(w_end == r["fire"])[0][0])
    xa = jnp.array(X_all[i_alarm:i_alarm+1])
    g = jax.grad(lambda xx: hop_energy(params, xx, best_beta).sum())(xa)
    attribution = np.array(g * xa)[0]                          # gradient x input
    order = np.argsort(-np.abs(attribution))[:8]
    vals = attribution[order][::-1]; names = [feat_names[i] for i in order][::-1]
    ax.barh(names, vals, color=["#C0392B" if v > 0 else "#2980B9" for v in vals])
    ax.set_title(f"Why HopKAN fired at min {r['fire']/60:.0f} -- top feature attributions")
    ax.set_xlabel("gradient x input (contribution to anomaly score)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "HeatGuard_result_hopkan_interpret.png"), dpi=150); plt.close()

# ======================================================================
# 8b. ATTRIBUTION FAITHFULNESS -- deletion/insertion test.  A useful
# explanation should remove anomaly evidence faster than random when its
# highest-ranked features are reset to normal, and restore it faster when
# added back.  This is a synthetic-model audit, not a clinical validation.
# ======================================================================
def scalar_energy(x_row):
    return hop_energy(params, x_row[None, :], best_beta)[0]

def faithfulness_curve(x_row, ranked_order, mode):
    """Return normalised anomaly-evidence curve as features are changed."""
    baseline = np.zeros_like(x_row)  # StandardScaler normal reference.
    states = []
    current = x_row.copy() if mode == "deletion" else baseline.copy()
    states.append(current.copy())
    for feature_idx in ranked_order:
        current[feature_idx] = baseline[feature_idx] if mode == "deletion" else x_row[feature_idx]
        states.append(current.copy())
    # Score all 17 perturbation stages in one vectorised model call.  This
    # keeps the audit reproducible without thousands of Python/JAX dispatches.
    values = np.asarray(hop_energy(params, jnp.array(np.asarray(states)), best_beta))
    original = values[0] if mode == "deletion" else values[-1]
    base_score = values[-1] if mode == "deletion" else values[0]
    denom = original - base_score
    if abs(denom) < 1e-8:
        return np.full(len(ranked_order) + 1, np.nan)
    return (values - base_score) / denom

# Evaluate the 12 highest-scoring danger windows.  The random comparison is
# averaged over 40 independent feature orders per window.
danger_idx = np.where(y == 1)[0]
audit_idx = danger_idx[np.argsort(score_hop[danger_idx])[-min(12, len(danger_idx)):]]
fractions = np.linspace(0, 1, len(feat_names) + 1)
guided_del, random_del, guided_ins, random_ins = [], [], [], []
audit_rng = np.random.default_rng(20260711)
for idx in audit_idx:
    x_row = X_all[idx].copy()
    attribution = np.array(jax.grad(scalar_energy)(jnp.array(x_row))) * x_row
    guided_order = np.argsort(-np.abs(attribution))
    guided_del.append(faithfulness_curve(x_row, guided_order, "deletion"))
    guided_ins.append(faithfulness_curve(x_row, guided_order, "insertion"))
    for _ in range(40):
        random_order = audit_rng.permutation(len(feat_names))
        random_del.append(faithfulness_curve(x_row, random_order, "deletion"))
        random_ins.append(faithfulness_curve(x_row, random_order, "insertion"))

def mean_curve(curves):
    return np.nanmean(np.asarray(curves), axis=0)

g_del, r_del = mean_curve(guided_del), mean_curve(random_del)
g_ins, r_ins = mean_curve(guided_ins), mean_curve(random_ins)
faithfulness = pd.DataFrame({
    "method": ["gradient_x_input", "random"],
    "deletion_auc_lower_is_better": [np.trapezoid(g_del, fractions), np.trapezoid(r_del, fractions)],
    "insertion_auc_higher_is_better": [np.trapezoid(g_ins, fractions), np.trapezoid(r_ins, fractions)],
    "n_danger_windows": len(audit_idx),
    "random_orders_per_window": 40,
})
faithfulness.to_csv(os.path.join(OUT, "HeatGuard_faithfulness_results.csv"), index=False)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, guided, random_curve, title, ylabel in [
    (axes[0], g_del, r_del, "Deletion: remove top-ranked features", "normalised anomaly evidence"),
    (axes[1], g_ins, r_ins, "Insertion: restore top-ranked features", "normalised anomaly evidence"),
]:
    ax.plot(fractions, guided, color="#8E44AD", lw=2.4, label="gradient × input")
    ax.plot(fractions, random_curve, color="#7F8C8D", lw=2, ls="--", label="random order")
    ax.set_title(title); ax.set_xlabel("fraction of features changed")
    ax.set_ylabel(ylabel); ax.grid(alpha=.2); ax.legend(fontsize=8)
fig.suptitle("HopKAN attribution faithfulness audit (synthetic danger windows)", y=1.02)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "HeatGuard_faithfulness_curves.png"), dpi=160, bbox_inches="tight"); plt.close()
print("Faithfulness: gradient×input deletion AUC={:.3f} vs random {:.3f}; insertion AUC={:.3f} vs random {:.3f}".format(
    faithfulness.iloc[0, 1], faithfulness.iloc[1, 1], faithfulness.iloc[0, 2], faithfulness.iloc[1, 2]))

# ======================================================================
# 9. SAVE table + weights
# ======================================================================
pd.DataFrame([{"model": k, "PR_AUC": round(v["pr"], 3), "ROC_AUC": round(v["roc"], 3),
               "alarm_s": v["fire"], "lead_min": round(v["lead"]/60, 1) if v["lead"] else None}
              for k, v in results.items()]).to_csv(os.path.join(OUT, "HeatGuard_hopkan_results.csv"), index=False)
with open(os.path.join(OUT, "HeatGuard_hopkan_model.pkl"), "wb") as f:
    pickle.dump({"params": jax.tree_util.tree_map(np.array, params), "beta": best_beta,
                 "Z_store": np.array(Z_store),
                 "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                 "feat_names": feat_names}, f)
print("\nSaved: HeatGuard_hopkan_results.csv, HeatGuard_result_hopkan_leadtime.png,")
print("       HeatGuard_result_hopkan_interpret.png, HeatGuard_hopkan_model.pkl")
print("       HeatGuard_faithfulness_results.csv, HeatGuard_faithfulness_curves.png")
