#!/usr/bin/env python3
"""
gate_v3.py — validation gate for the spec-v3 runner patch (Phase 0.3).

WHY THIS EXISTS
The project rule that has already caught three real bugs: new analysis/runner code must
reproduce the engine EXACTLY before any of its output is trusted.

WHAT IT CHECKS
  GATE A (the real one): a verbatim copy of the ORIGINAL epoch_sweep.run() fold loop is
    run head-to-head against the patched runner with --ensemble 1, in the SAME process,
    under the legacy seed scheme. All five metrics must agree to < 1e-9.
  GATE B: the new arm flags actually change what they claim to change, and do NOT change
    models that have no personal memory (A1 must be inert to --shuffle_personal/--zero_personal).
  GATE C: the derangement is a true derangement (sigma(i) != i) and is reproducible.

WHY "LEGACY SEED SCHEME" IS NEEDED
The original runner seeded each fold with `abs(hash(row + str(budget))) % 97`. Python salts
str hashes per process, so that value differs on every run unless PYTHONHASHSEED is pinned.
Gate A therefore runs both implementations inside one process (identical salt) so the
comparison isolates the CODE CHANGE rather than the seed draw.

USAGE (CPU, ~1 min):
  PYTHONHASHSEED=0 python gate_v3.py --npz zenodo_v2_causal_sequences_len6.npz \
      --rows A1_KANGRU B6_full --subjects 2 --epochs 1
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

import cpdm_hopkan_v3 as E
from cpdm_hopkan_v3 import (set_seed, make_model, build_personal_keys, score_stream,
                            safe_auc, ece_score, risk_coverage_accuracy,
                            USES_UPDATE, FEATURE_GROUPS_DEFAULT, brier_score_loss)
import epoch_sweep as S

METRICS = ["pr", "roc", "ece", "brier", "cov_acc80"]
TOL = 1e-9


# ----------------------------------------------------------------------------
# VERBATIM copy of the ORIGINAL (pre-patch) fold loop + score_subject.
# Do not "improve" this function — its only job is to be the old behaviour.
# ----------------------------------------------------------------------------
def reference_score_subject(model, Xte, yte, pk, row, feature_groups):
    probs, conf = score_stream(model, Xte, pk, use_update=(row in USES_UPDATE))
    a = safe_auc(yte, probs)
    rec = dict(pr=a["pr"], roc=a["roc"], ece=ece_score(probs, yte),
               brier=float(brier_score_loss(yte, np.clip(probs, 0, 1))),
               cov_acc80=risk_coverage_accuracy(probs, yte, conf, 0.8),
               saturated_frac=float(((probs < 0.01) | (probs > 0.99)).mean()),
               conf_wrong_frac=float((((probs > 0.99) & (yte == 0)) |
                                      ((probs < 0.01) & (yte == 1))).mean()))
    for g, (a0, b0) in feature_groups.items():
        Xd = Xte.copy(); Xd[:, :, a0:b0] = 0.0
        pdp, _ = score_stream(model, Xd, pk, use_update=(row in USES_UPDATE))
        ad = safe_auc(yte, pdp)
        rec[f"pr_drop_{g}"] = (rec["pr"] - ad["pr"]) if not np.isnan(ad["pr"]) else np.nan
    return rec, probs, conf


def reference_run(X, y, subj, rows, seeds, epoch_list, onboard=30, embargo=5,
                  limit_subjects=None):
    fg = FEATURE_GROUPS_DEFAULT
    subjects = sorted(np.unique(subj))
    if limit_subjects:
        subjects = subjects[:limit_subjects]
    folds = []
    for seed in seeds:
        for row in rows:
            for E_budget in epoch_list:
                for s in subjects:
                    te = subj == s
                    Xte_all, yte_all = X[te], y[te]
                    n_on = min(onboard, max(0, len(Xte_all) - embargo - 5))
                    X_on = Xte_all[:n_on]
                    Xte, yte = Xte_all[n_on + embargo:], yte_all[n_on + embargo:]
                    if len(np.unique(yte)) < 2:
                        continue
                    Xtr, ytr, str_ = X[~te], y[~te], subj[~te]
                    tr_m, va_m = S.inner_split(str_, seed)

                    # the ORIGINAL seeding expression, verbatim
                    set_seed(seed * 100 + (abs(hash(row + str(E_budget))) % 97))
                    model = make_model(row, X.shape[2], X.shape[1])
                    model, probes, stopped = S.train_with_probes(
                        model, Xtr[tr_m], ytr[tr_m], Xtr[va_m], ytr[va_m],
                        probe_epochs={E_budget}, early_stop=False)
                    pk = build_personal_keys(model, X_on) if model.cfg["use_personal_mem"] else None
                    rec, _, _ = reference_score_subject(model, Xte, yte, pk, row, fg)
                    folds.append(dict(model=row, seed=int(seed), subject=str(s),
                                      budget=E_budget, **rec))
    return pd.DataFrame(folds)


# ----------------------------------------------------------------------------
def compare(ref, new, label):
    ref = ref.sort_values(["model", "seed", "subject"]).reset_index(drop=True)
    new = new.sort_values(["model", "seed", "subject"]).reset_index(drop=True)
    assert len(ref) == len(new), f"{label}: row count {len(ref)} vs {len(new)}"
    worst, worst_m = 0.0, None
    for m in METRICS:
        d = np.abs(ref[m].values - new[m].values)
        d = d[~np.isnan(d)]
        mx = float(d.max()) if len(d) else 0.0
        print(f"   {m:>10s}  max|diff| = {mx:.3e}")
        if mx > worst:
            worst, worst_m = mx, m
    ok = worst < TOL
    print(f"   -> {'PASS' if ok else 'FAIL'} (worst {worst:.3e} on {worst_m}, tol {TOL:g})")
    return ok, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--rows", nargs="+", default=["A1_KANGRU", "B6_full"])
    ap.add_argument("--subjects", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gate_v3_report.json")
    a = ap.parse_args()

    if os.environ.get("PYTHONHASHSEED") is None:
        print("WARNING: PYTHONHASHSEED not pinned. Gate A runs both sides in ONE process so "
              "the salt is shared and the comparison is still valid, but pin it for the record.")

    X, y, subj = S.load_npz(a.npz)
    print(f"[device={E.DEVICE}] X={X.shape} rows={a.rows} subjects={a.subjects} "
          f"epochs={a.epochs}\n")
    seeds, eps = [a.seed], [a.epochs]
    report = {}

    print("GATE A — patched(--ensemble 1, legacy seeds) vs verbatim original fold loop")
    ref = reference_run(X, y, subj, a.rows, seeds, eps, limit_subjects=a.subjects)
    new, _ = S.run(X, y, subj, a.rows, seeds, eps, out="./_gate_tmp",
                   ensemble=1, seed_scheme="legacy", limit_subjects=a.subjects)
    okA, worstA = compare(ref, new, "GATE A")
    report["gate_A"] = dict(passed=bool(okA), worst_abs_diff=worstA, tol=TOL, n_folds=len(ref))

    print("\nGATE B — the new flags change what they claim to change")
    # Compare PER-WINDOW PROBABILITIES, not cov_acc80. cov_acc80 is a thresholded
    # accuracy over the top-80% most-confident windows and is far too coarse to
    # detect a real but small change in the memory pathway — an early version of
    # this gate compared cov_acc80, saw 0.000e+00 for both placebo arms, and looked
    # like a wiring bug when the probabilities were in fact moving by up to 2.8e-2.
    def probs_for(**kw):
        d = "./_gate_tmp_" + ("base" if not kw else "_".join(sorted(kw)))
        S.run(X, y, subj, a.rows, seeds, eps, out=d, save_preds=True,
              seed_scheme="legacy", limit_subjects=a.subjects, **kw)
        p = pd.read_csv(os.path.join(d, "sweep_predictions.csv"))
        p["base_row"] = p["model"].str.split("__").str[0]
        return p

    base_p = probs_for()
    pz_p = probs_for(zero_personal=True)
    ps_p = probs_for(shuffle_personal=True)
    gb = {}
    for row in a.rows:
        b = base_p[base_p.base_row == row]["prob"].values
        z = pz_p[pz_p.base_row == row]["prob"].values
        h = ps_p[ps_p.base_row == row]["prob"].values
        has_mem = make_model(row, X.shape[2], X.shape[1]).cfg["use_personal_mem"]
        dz = float(np.abs(b - z).max()) if len(z) == len(b) else np.nan
        dh = float(np.abs(b - h).max()) if len(h) == len(b) else np.nan
        if has_mem:
            ok = (dz > 0) and (dh > 0)
            verdict = ("has personal memory - both arms MUST perturb the probabilities"
                       + ("" if ok else "  <-- FLAGS NOT WIRED"))
        else:
            ok = (dz < TOL) and (dh < TOL)
            verdict = ("no personal memory - both arms MUST be inert"
                       + ("" if ok else "  <-- LEAKAGE"))
        print(f"   {row:12s} max|dprob| P-zero={dz:.3e}  P-shuf={dh:.3e}   {verdict}")
        gb[row] = dict(has_personal_mem=bool(has_mem), d_pzero=dz, d_pshuf=dh, passed=bool(ok))
    okB = all(v["passed"] for v in gb.values())
    report["gate_B"] = dict(passed=bool(okB), per_row=gb,
                            note="compares per-window probabilities, not cov_acc80")

    print("\nGATE C — derangement validity and reproducibility")
    subs = sorted(np.unique(subj))
    s1 = S.make_derangement(subs)
    s2 = S.make_derangement(subs)
    no_fixed = all(k != v for k, v in s1.items())
    reproducible = (s1 == s2)
    bijective = (sorted(s1.values()) == sorted(subs))
    okC = no_fixed and reproducible and bijective
    print(f"   no fixed point: {no_fixed} | reproducible: {reproducible} | bijective: {bijective}")
    print(f"   -> {'PASS' if okC else 'FAIL'}")
    report["gate_C"] = dict(passed=bool(okC), no_fixed_point=bool(no_fixed),
                            reproducible=bool(reproducible), bijective=bool(bijective))

    allok = okA and okB and okC
    report["all_passed"] = bool(allok)
    report["config"] = dict(rows=a.rows, subjects=a.subjects, epochs=a.epochs, seed=a.seed,
                            pythonhashseed=os.environ.get("PYTHONHASHSEED"))
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n{'='*64}\nALL GATES: {'PASS' if allok else 'FAIL'}   -> {a.out}\n{'='*64}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
