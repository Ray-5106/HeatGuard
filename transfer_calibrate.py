#!/usr/bin/env python3
"""
transfer_calibrate.py — post-hoc label-shift calibration repair for the WESAD->Zenodo transfer.

Implements the FROZEN spec in PREDECLARED_TRANSFER_CALIBRATION.md (M0-M3, H1-H4).
Pure numpy/pandas/scipy — NO torch, NO retraining. Runs in the CPU sandbox.

Input : transfer_out/transfer_predictions.csv  (from `cpdm_transfer.py --save_preds`)
        columns: model, seed, subject, split[score|onboard], prob, logit, conf, y

Methods (all applied as a per-subject additive shift on the logit; all label-free except M1):
  M0 none            - uncorrected
  M1 oracle_prior    - shift = logit(pi_t) - logit(pi_s)   [UPPER BOUND, uses target prevalence]
  M2 em_prior        - shift from Saerens-Latinne-Decaestecker EM prior estimate on UNLABELLED
                       target scores, per subject
  M3 onboard_anchor  - shift s.t. mean corrected prob over the trusted onboarding block == q (0.15)

Usage:
  python transfer_calibrate.py --preds transfer_out/transfer_predictions.csv \
      --source_prior 0.3528 --out transfer_out/calibrated
"""
import argparse, json, os
import numpy as np, pandas as pd

Q_ONBOARD = 0.15          # frozen in spec, do not tune
EM_ITERS, EM_TOL = 100, 1e-6


# ---------- helpers ----------
def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def ece_score(probs, labels, n_bins=10):
    """VERBATIM from cpdm_hopkan_v3.py — do not "improve"; must match the engine exactly."""
    probs = np.asarray(probs); labels = np.asarray(labels)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(labels[m].mean() - probs[m].mean())
    return float(ece)


def brier(probs, y):
    return float(np.mean((np.asarray(probs, float) - np.asarray(y, int)) ** 2))


def safe_auc(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return dict(roc=np.nan, pr=np.nan)
    return dict(roc=float(roc_auc_score(y, p)), pr=float(average_precision_score(y, p)))


def risk_coverage_accuracy(probs, labels, confidence, coverage=0.8):
    """VERBATIM from cpdm_hopkan_v3.py. NOTE: this is ACCURACY AT 80% COVERAGE
    (accuracy over the most-confident 80% of windows) — NOT coverage at 80% accuracy."""
    probs = np.asarray(probs); labels = np.asarray(labels); confidence = np.asarray(confidence)
    order = np.argsort(-confidence)
    k = max(1, int(coverage * len(order)))
    sel = order[:k]
    preds = (probs[sel] >= 0.5).astype(int)
    return float((preds == labels[sel]).mean())


def em_prior(probs, prior_src, iters=EM_ITERS, tol=EM_TOL):
    """Saerens-Latinne-Decaestecker EM estimate of the target prior from unlabelled scores."""
    p = np.clip(np.asarray(probs, float), 1e-7, 1 - 1e-7)
    pi_s = float(np.clip(prior_src, 1e-6, 1 - 1e-6))
    pi = pi_s
    for _ in range(iters):
        w1 = (pi / pi_s) * p
        w0 = ((1 - pi) / (1 - pi_s)) * (1 - p)
        post = w1 / (w1 + w0)
        new = float(np.mean(post))
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    return float(np.clip(pi, 1e-4, 1 - 1e-4))


# ---------- shifts ----------
def shift_for(method, g_score, g_onb, prior_src):
    """Return the additive logit shift for one (model, seed, subject) group."""
    if method == "none":
        return 0.0
    if method == "oracle_prior":
        pi_t = float(g_score["y"].mean())
        pi_t = float(np.clip(pi_t, 1e-4, 1 - 1e-4))
        return logit(pi_t) - logit(prior_src)
    if method == "em_prior":
        pi_t = em_prior(g_score["prob"].values, prior_src)
        return logit(pi_t) - logit(prior_src)
    if method == "onboard_anchor":
        if g_onb is None or not len(g_onb):
            return 0.0
        z = g_onb["logit"].values
        lo, hi = -20.0, 20.0                       # bisection on a monotone function
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.mean(sig(z + mid)) > Q_ONBOARD:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="transfer_out/transfer_predictions.csv")
    ap.add_argument("--source_prior", type=float, required=True,
                    help="positive prevalence of the SOURCE training set (WESAD = 0.3528)")
    ap.add_argument("--out", default="transfer_out/calibrated")
    ap.add_argument("--control", default="A1_KANGRU")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.preds)
    methods = ["none", "oracle_prior", "em_prior", "onboard_anchor"]
    recs, shifts = [], []

    for (m, sd, sub), g in df.groupby(["model", "seed", "subject"]):
        gs = g[g.split == "score"]
        go = g[g.split == "onboard"]
        if len(gs) == 0 or gs["y"].nunique() < 2:
            continue
        y, z, conf = gs["y"].values.astype(int), gs["logit"].values, gs["conf"].values
        p_raw = gs["prob"].values.astype(float)
        for meth in methods:
            d = shift_for(meth, gs, go, args.source_prior)
            # M0 must reproduce the engine EXACTLY: use the stored probs, not sig(clipped logit).
            # (probs saturate to exactly 0/1; the logit round-trip clips them to 1e-7 / 1-1e-7,
            #  which shifts ECE bin membership. Real effect, but an artifact for the M0 baseline.)
            p = p_raw if meth == "none" else sig(z + d)
            a = safe_auc(y, p)
            recs.append(dict(method=meth, model=m, seed=int(sd), subject=str(sub), n_score=len(y),
                             shift=d, pr=a["pr"], roc=a["roc"], ece=ece_score(p, y),
                             brier=brier(p, y),
                             cov_acc80=risk_coverage_accuracy(p, y, conf, 0.8)))
            shifts.append(dict(method=meth, model=m, seed=int(sd), subject=str(sub), shift=d))

    folds = pd.DataFrame(recs)
    folds.to_csv(os.path.join(args.out, "transfer_calibrated_folds.csv"), index=False)

    summ = (folds.groupby(["method", "model"])[["pr", "roc", "ece", "brier", "cov_acc80"]]
            .mean().round(4).reset_index())
    summ.to_csv(os.path.join(args.out, "transfer_calibrated_summary.csv"), index=False)

    # ---- predeclared checks ----
    from scipy.stats import wilcoxon
    chk = {}
    base = summ[summ.method == "none"].set_index("model")
    for meth in methods[1:]:
        cur = summ[summ.method == meth].set_index("model")
        chk[f"mean_ece_{meth}"] = float(cur["ece"].mean())
        chk[f"dECE_vs_none_{meth}"] = float(cur["ece"].mean() - base["ece"].mean())
        chk[f"max_abs_dROC_{meth}"] = float((cur["roc"] - base["roc"]).abs().max())
    chk["mean_ece_none"] = float(base["ece"].mean())
    chk["H1_M2_ece_drop_ge_0.20"] = bool(-chk["dECE_vs_none_em_prior"] >= 0.20)
    orc = -chk["dECE_vs_none_oracle_prior"]
    chk["H2_M2_recovers_ge_60pct_oracle"] = bool(orc > 0 and (-chk["dECE_vs_none_em_prior"]) / orc >= 0.60)
    chk["ROC_INVARIANCE_OK(<1e-6)"] = bool(max(chk[f"max_abs_dROC_{m}"] for m in methods[1:]) < 1e-6)

    # H4: paired Wilcoxon B6_full vs control on cov_acc80, under M2
    pr = {}
    for meth in methods:
        f = folds[folds.method == meth]
        piv = f.pivot_table(index=["seed", "subject"], columns="model", values="cov_acc80")
        if "B6_full" in piv and args.control in piv:
            d = piv[["B6_full", args.control]].dropna()
            if len(d) > 5:
                pr[meth] = dict(n=int(len(d)),
                                mean_delta=float((d["B6_full"] - d[args.control]).mean()),
                                p=float(wilcoxon(d["B6_full"], d[args.control]).pvalue))
    chk["H4_B6_vs_control_cov_acc80"] = pr

    with open(os.path.join(args.out, "predeclared_checks.json"), "w") as f:
        json.dump(chk, f, indent=2)

    pd.DataFrame(shifts).groupby(["method", "model"])["shift"].describe().round(4) \
        .to_csv(os.path.join(args.out, "transfer_shifts.csv"))

    print(summ.to_string(index=False))
    print("\n--- predeclared checks ---")
    print(json.dumps(chk, indent=2))
    print(f"\nwrote -> {args.out}")


if __name__ == "__main__":
    main()
