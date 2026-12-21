#!/usr/bin/env python3
"""
fit_temperature.py — Stage 3 of PREDECLARED_EPOCH_SWEEP.md (arms P3 / P4).

Post-hoc temperature scaling. Temperature UNSATURATES (divides logits); the v1 prior shift only
RE-CENTRES (adds to logits). v1 proved the shift alone is useless on saturated outputs, so the
two are reported separately and combined.

T is fitted on HELD-OUT SOURCE-DOMAIN LABELLED data only. Source labels are legitimately
available at training time; TARGET labels are never used. Search: golden-section on
T in [0.5, 10], 50 evaluations, minimising source-validation NLL.

Pure numpy/pandas/scipy — no torch, no retraining. Runs in the CPU sandbox.

Input : a predictions CSV with columns model, seed, subject, split, prob, y
        (from `cpdm_transfer.py --save_preds` or `epoch_sweep.py --save_preds`)

Usage:
  python fit_temperature.py --source_preds source_val_predictions.csv \
      --target_preds transfer_out/transfer_predictions.csv \
      --source_prior 0.3528 --out transfer_out/temperature
"""
import argparse, json, os
import numpy as np, pandas as pd

EPS = 1e-7
T_LO, T_HI, T_EVALS = 0.5, 10.0, 50


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p, eps=EPS):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def ece_score(probs, labels, n_bins=10):
    """VERBATIM from cpdm_hopkan_v3.py — must match the engine exactly."""
    probs = np.asarray(probs); labels = np.asarray(labels)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(labels[m].mean() - probs[m].mean())
    return float(ece)


def nll(z, y, T):
    p = np.clip(sig(z / T), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_T(z, y):
    """Golden-section search on a unimodal NLL(T). Source labels only."""
    gr = (np.sqrt(5) - 1) / 2
    lo, hi = T_LO, T_HI
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    for _ in range(T_EVALS):
        if nll(z, y, c) < nll(z, y, d):
            hi, d = d, c
            c = hi - gr * (hi - lo)
        else:
            lo, c = c, d
            d = lo + gr * (hi - lo)
    return float(0.5 * (lo + hi))


def em_prior(probs, pi_s, iters=100, tol=1e-6):
    p = np.clip(np.asarray(probs, float), EPS, 1 - EPS)
    pi = pi_s
    for _ in range(iters):
        w1 = (pi / pi_s) * p
        w0 = ((1 - pi) / (1 - pi_s)) * (1 - p)
        new = float(np.mean(w1 / (w1 + w0)))
        if abs(new - pi) < tol:
            return float(np.clip(new, 1e-4, 1 - 1e-4))
        pi = new
    return float(np.clip(pi, 1e-4, 1 - 1e-4))


def diagnostics(p, y):
    return dict(ece=ece_score(p, y),
                brier=float(np.mean((p - y) ** 2)),
                saturated_frac=float(((p < 0.01) | (p > 0.99)).mean()),
                conf_wrong_frac=float((((p > 0.99) & (y == 0)) | ((p < 0.01) & (y == 1))).mean()),
                mean_prob=float(p.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_preds", required=True,
                    help="labelled SOURCE-domain held-out predictions (prob, y, model[, seed])")
    ap.add_argument("--target_preds", required=True)
    ap.add_argument("--source_prior", type=float, required=True)
    ap.add_argument("--out", default="transfer_out/temperature")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    src = pd.read_csv(a.source_preds)
    tgt = pd.read_csv(a.target_preds)
    if "split" in tgt.columns:
        tgt = tgt[tgt.split == "score"]

    Ts, recs = {}, []
    for m, gs in src.groupby("model"):
        Ts[m] = fit_T(logit(gs["prob"].values), gs["y"].values.astype(int))

    # PER-SUBJECT evaluation (fixed 2026-08-02). Previously this pooled all subjects per model
    # before computing ECE, which is NOT how the engine or transfer_calibrate.py aggregate — they
    # average per subject. That made the P-arms non-comparable with the M-arms at the third
    # decimal (e.g. "none" read 0.4338 pooled vs 0.4510 per-subject on identical predictions).
    # Now both families average per (model, seed, subject), so all arms are directly comparable.
    key = [c for c in ["model", "seed", "subject"] if c in tgt.columns]
    for keys, gt in tgt.groupby(key):
        kd = dict(zip(key, keys if isinstance(keys, tuple) else (keys,)))
        m = kd["model"]
        T = Ts.get(m)
        if T is None:
            continue
        z = logit(gt["prob"].values)
        y = gt["y"].values.astype(int)
        if len(np.unique(y)) < 2:
            continue
        base = gt["prob"].values.astype(float)   # raw probs for the uncorrected arm (engine-exact)
        pT = sig(z / T)
        pi_hat = em_prior(base, a.source_prior)
        shift = np.log(pi_hat / (1 - pi_hat)) - np.log(a.source_prior / (1 - a.source_prior))
        pTM = sig(z / T + shift)
        for arm, pp in [("P1_none", base), ("P3_temp", pT), ("P4_temp_plus_prior", pTM)]:
            recs.append(dict(arm=arm, T=T, shift=shift, **kd, **diagnostics(pp, y)))

    folds = pd.DataFrame(recs)
    folds.to_csv(os.path.join(a.out, "temperature_folds.csv"), index=False)
    df = (folds.groupby(["model", "arm"])[["ece", "brier", "saturated_frac",
                                           "conf_wrong_frac", "mean_prob"]]
          .mean().reset_index())
    df.to_csv(os.path.join(a.out, "temperature_results.csv"), index=False)
    piv = df.pivot(index="model", columns="arm", values="ece")
    print("=== fitted temperatures (source-fitted, target labels never used) ===")
    print(json.dumps({k: round(v, 4) for k, v in Ts.items()}, indent=2))
    print("\n=== ECE by arm ===")
    print(piv.round(4).to_string())
    print("\n=== saturated fraction by arm ===")
    print(df.pivot(index="model", columns="arm", values="saturated_frac").round(4).to_string())
    with open(os.path.join(a.out, "temperatures.json"), "w") as f:
        json.dump(Ts, f, indent=2)
    print(f"\nwrote -> {a.out}")


if __name__ == "__main__":
    main()
