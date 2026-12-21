"""Reproducible multi-seed ablation for the HeatGuard HopKAN prototype.

This is intentionally a synthetic-data experiment.  It quantifies which
components matter before claims are carried to a real public data set.

Variants
--------
HopKAN (stored memory) : KAN encoder + normal-window Hopfield energy
HopKAN (learned slots) : same trained encoder + learned-slot mismatch score
KAN + centroid         : same trained KAN encoder + one-class centroid score
MLP + stored memory    : MLP encoder + normal-window Hopfield energy
MLP + centroid         : MLP encoder + one-class centroid score

Run: python -u HeatGuard_hopkan_ablation.py
Outputs: HeatGuard_ablation_raw.csv, HeatGuard_ablation_summary.csv,
         HeatGuard_ablation_pr_auc.png
"""
import math
import os

import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

OUT = os.path.dirname(os.path.abspath(__file__))
SEEDS = (11, 23, 37, 53, 71)
WIN, STRIDE, D_Z, N_MEM, EPOCHS = 60, 10, 8, 32, 220
GRID_SIZE, SPLINE_K, GRID_RANGE = 5, 3, (-3.0, 3.0)
h = (GRID_RANGE[1] - GRID_RANGE[0]) / GRID_SIZE
KNOTS = jnp.arange(-SPLINE_K, GRID_SIZE + SPLINE_K + 1, dtype=jnp.float32) * h + GRID_RANGE[0]
N_BASIS = GRID_SIZE + SPLINE_K


def make_data(seed):
    """Create one independently noised simulated exposure session."""
    rng = np.random.default_rng(seed)
    t = np.arange(60 * 60)
    ramp_start = 38 * 60

    def ramp(lo, hi, dur):
        out = np.full_like(t, lo, dtype=float)
        mask = t >= ramp_start
        out[mask] = lo + (hi - lo) * np.clip((t[mask] - ramp_start) / dur, 0, 1)
        return out

    data = pd.DataFrame({
        "HR": 75 + ramp(0, 70, 18 * 60) + rng.normal(0, 2.5, len(t)),
        "skinT": 33 + ramp(0, 5.5, 20 * 60) + rng.normal(0, 0.08, len(t)),
        "EDA": 2 + ramp(0, 6, 16 * 60) + rng.normal(0, 0.15, len(t))
               + (t > ramp_start) * rng.normal(0, 0.4, len(t)),
        "ambT": 30 + ramp(0, 8, 22 * 60) + rng.normal(0, 0.2, len(t)),
        "humid": 55 + rng.normal(0, 1.5, len(t)),
    })
    t0, hr0 = data.skinT.iloc[:300].mean(), data.HR.iloc[:300].mean()
    psi = np.clip(5 * (data.skinT - t0) / (39.5 - t0) + 5 * (data.HR - hr0) / (180 - hr0), 0, 10)
    event_t = int(np.flatnonzero(psi.to_numpy() >= 7.5)[0])
    rows, ends = [], []
    for start in range(0, len(data) - WIN + 1, STRIDE):
        w = data.iloc[start:start + WIN]
        row = {}
        for col in data.columns:
            vals = w[col].to_numpy()
            row[f"{col}_mean"] = vals.mean()
            row[f"{col}_std"] = vals.std()
            row[f"{col}_slope"] = np.polyfit(np.arange(WIN), vals, 1)[0]
        row["heat_index"] = w.ambT.mean() + 0.05 * w.humid.mean()
        rows.append(row)
        ends.append(start + WIN)
    ends = np.asarray(ends)
    w = pd.DataFrame(rows).to_numpy(dtype=np.float32)
    train = ends <= 30 * 60
    scaler = StandardScaler().fit(w[train])
    x = scaler.transform(w).astype(np.float32)
    train_idx = np.flatnonzero(train)
    n_val = max(8, int(0.2 * len(train_idx)))
    return x, ends, (ends >= event_t).astype(int), event_t, train, train_idx[:-n_val], train_idx[-n_val:]


def normalize(v):
    return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def kan_init(key, d_in, d_out):
    k1, k2 = jax.random.split(key)
    return {"spline_w": jax.random.normal(k1, (d_out, d_in, N_BASIS)) * 0.1,
            "base_w": jax.random.normal(k2, (d_out, d_in)) / math.sqrt(d_in)}


def b_splines(x):
    x = jnp.clip(x, KNOTS[SPLINE_K], KNOTS[-SPLINE_K - 1])[..., None]
    basis = ((x >= KNOTS[:-1]) & (x < KNOTS[1:])).astype(jnp.float32)
    for k in range(1, SPLINE_K + 1):
        left = (x - KNOTS[:-(k + 1)]) / (KNOTS[k:-1] - KNOTS[:-(k + 1)]) * basis[..., :-1]
        right = (KNOTS[k + 1:] - x) / (KNOTS[k + 1:] - KNOTS[1:-k]) * basis[..., 1:]
        basis = left + right
    return basis


def kan_apply(p, x):
    return jax.nn.silu(x) @ p["base_w"].T + jnp.einsum("bin,oin->bo", b_splines(x), p["spline_w"])


def mlp_init(key, d_in, d_out):
    return jax.random.normal(key, (d_in, d_out)) / math.sqrt(d_in)


def encode(params, x, encoder):
    if encoder == "kan":
        z = kan_apply(params["enc2"], kan_apply(params["enc1"], x))
    else:
        z = jax.nn.silu(x @ params["enc1"]) @ params["enc2"]
    return normalize(z)


def fit_encoder(x_fit, d_in, seed, encoder):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3 = jax.random.split(key, 3)
    if encoder == "kan":
        params = {"enc1": kan_init(k1, d_in, 24), "enc2": kan_init(k2, 24, D_Z)}
    else:
        params = {"enc1": mlp_init(k1, d_in, 24), "enc2": mlp_init(k2, 24, D_Z)}
    params["M"] = jax.random.normal(k3, (N_MEM, D_Z)) / math.sqrt(D_Z)

    def loss_fn(p):
        z = encode(p, x_fit, encoder)
        memory = normalize(p["M"])
        attention = jax.nn.softmax(4.0 * z @ memory.T, axis=1)
        retrieved = attention @ memory
        fit = ((z - retrieved) ** 2).sum(1).mean()
        variance = jax.nn.relu(0.3 - z.std(0)).mean()
        entropy = -(attention * jnp.log(attention + 1e-9)).sum(1).mean()
        return fit + variance + 0.01 * entropy

    opt_init, opt_update, get_params = optimizers.adam(5e-3)
    state = opt_init(params)

    @jax.jit
    def step(i, state):
        loss, grad = jax.value_and_grad(loss_fn)(get_params(state))
        return opt_update(i, grad, state), loss

    for epoch in range(EPOCHS):
        state, _ = step(epoch, state)
    return get_params(state)


def stored_energy(params, x, store, encoder, beta):
    z = encode(params, x, encoder)
    return -(1.0 / beta) * jax.scipy.special.logsumexp(beta * z @ store.T, axis=1)


def select_beta(params, x_val, store, encoder, seed):
    rng = np.random.default_rng(seed + 1000)
    noise = x_val + rng.normal(0, 1.5, x_val.shape).astype(np.float32)
    shuffle = x_val.copy()
    for col in range(shuffle.shape[1]):
        rng.shuffle(shuffle[:, col])
    negatives = np.vstack((noise, shuffle * 2.0)).astype(np.float32)
    targets = np.r_[np.zeros(len(x_val)), np.ones(len(negatives))]
    best_beta, best_auc = 1, -np.inf
    for beta in (0.5, 1, 2, 4, 8, 16, 32):
        scores = np.r_[np.asarray(stored_energy(params, jnp.asarray(x_val), store, encoder, beta)),
                       np.asarray(stored_energy(params, jnp.asarray(negatives), store, encoder, beta))]
        auc = roc_auc_score(targets, scores)
        if auc > best_auc:
            best_beta, best_auc = beta, auc
    return best_beta


def normalise(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def lead_time(score, ends, train, event_t):
    smooth = pd.Series(score).rolling(6, min_periods=1).mean().to_numpy()
    threshold = np.percentile(smooth[train], 99.0)
    for i in range(len(smooth) - 3):
        if np.all(smooth[i:i + 4] >= threshold):
            return (event_t - ends[i]) / 60.0
    return np.nan


def evaluate(name, raw_score, y, ends, train, event_t, seed):
    score = normalise(np.asarray(raw_score))
    return {"seed": seed, "variant": name,
            "PR_AUC": average_precision_score(y, score),
            "ROC_AUC": roc_auc_score(y, score),
            "lead_min": lead_time(score, ends, train, event_t)}


def run_seed(seed):
    x, ends, y, event_t, train, fit_idx, val_idx = make_data(seed)
    x_fit, x_val, x_all = jnp.asarray(x[fit_idx]), x[val_idx], jnp.asarray(x)
    records = []
    for encoder, display in (("kan", "KAN"), ("mlp", "MLP")):
        params = fit_encoder(x_fit, x.shape[1], seed, encoder)
        store = encode(params, x_fit, encoder)
        centroid = store.mean(0, keepdims=True)
        beta = select_beta(params, x_val, store, encoder, seed)
        energy = stored_energy(params, x_all, store, encoder, beta)
        centroid_score = ((encode(params, x_all, encoder) - centroid) ** 2).sum(1)
        if encoder == "kan":
            mem = normalize(params["M"])
            z = encode(params, x_all, encoder)
            attention = jax.nn.softmax(4.0 * z @ mem.T, axis=1)
            learned_score = ((z - attention @ mem) ** 2).sum(1)
            records.append(evaluate("HopKAN (stored memory)", energy, y, ends, train, event_t, seed))
            records.append(evaluate("HopKAN (learned slots)", learned_score, y, ends, train, event_t, seed))
            records.append(evaluate("KAN + centroid", centroid_score, y, ends, train, event_t, seed))
        else:
            records.append(evaluate("MLP + stored memory", energy, y, ends, train, event_t, seed))
            records.append(evaluate("MLP + centroid", centroid_score, y, ends, train, event_t, seed))
    return records


def main():
    all_records = []
    for seed in SEEDS:
        print(f"Running seed {seed} ({len(all_records)}/{len(SEEDS) * 5} results complete)", flush=True)
        all_records.extend(run_seed(seed))
    raw = pd.DataFrame(all_records)
    order = ["HopKAN (stored memory)", "HopKAN (learned slots)", "KAN + centroid",
             "MLP + stored memory", "MLP + centroid"]
    raw["variant"] = pd.Categorical(raw.variant, categories=order, ordered=True)
    summary = raw.groupby("variant", observed=False).agg(
        PR_AUC_mean=("PR_AUC", "mean"), PR_AUC_std=("PR_AUC", "std"),
        ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_std=("ROC_AUC", "std"),
        lead_min_mean=("lead_min", "mean"), lead_min_std=("lead_min", "std"),
    ).reset_index()
    raw.to_csv(os.path.join(OUT, "HeatGuard_ablation_raw.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "HeatGuard_ablation_summary.csv"), index=False, float_format="%.4f")
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"), flush=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary.variant.astype(str), summary.PR_AUC_mean, yerr=summary.PR_AUC_std,
           color=["#8E44AD", "#C39BD3", "#5DADE2", "#F5B041", "#F8C471"], capsize=5)
    ax.set_ylabel("PR-AUC (mean across 5 seeds)")
    ax.set_title("HeatGuard HopKAN ablation on synthetic exposure sessions")
    ax.tick_params(axis="x", rotation=18)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "HeatGuard_ablation_pr_auc.png"), dpi=160)
    print("\nSaved: HeatGuard_ablation_raw.csv, HeatGuard_ablation_summary.csv, HeatGuard_ablation_pr_auc.png")


if __name__ == "__main__":
    main()
