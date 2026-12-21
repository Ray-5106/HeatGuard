#!/usr/bin/env python3
"""
cpdm_transfer.py — WESAD -> Zenodo(exercise) TRANSFER test (the distribution-shift experiment).

Trains each model on the WHOLE source dataset (WESAD) and evaluates it on the target dataset
(Zenodo exercise), using each target wearer's OWN trusted baseline to onboard the personal memory.
This is where the Hopfield memory should earn its keep: under domain shift, personalization +
calibrated abstention + dropout-robustness should degrade less than a purely discriminative net.

It reuses the EXACT engine functions from cpdm_hopkan_v3.py (make_model / train_model /
build_personal_keys / score_stream / metrics / summarize / paired_vs_control), so transfer numbers
are directly comparable to the in-dataset LOSO numbers. No target labels are used for training,
onboarding, or normalization -> no leakage.

Usage (Colab / GPU):
    python cpdm_transfer.py --source_npz wesad_causal_sequences_len6.npz \
        --target_npz zenodo_v2_causal_sequences_len6.npz \
        --out ./transfer_out --seeds 0 1 2 3 4 --epochs 60

Outputs in --out:
    transfer_folds.csv        per (model, seed, target-subject): C1-C6 metrics on the target
    transfer_summary.csv      per model: mean +/- 95% bootstrap CI across target subjects*seeds
    transfer_paired.csv       paired delta + Wilcoxon vs the A1 KAN-GRU control (per target subject)
    transfer_faithfulness.csv deletion/insertion AUC for the full model vs random (on the target)
    transfer_manifest.json    config / provenance
"""
import argparse, json, os
import numpy as np
import pandas as pd

# Reuse the engine verbatim (importing pulls torch — run on Colab/GPU, not the CPU sandbox).
import cpdm_hopkan_v3 as E
from cpdm_hopkan_v3 import (
    set_seed, make_model, train_model, build_personal_keys, score_stream,
    safe_auc, ece_score, risk_coverage_accuracy, faithfulness_audit,
    summarize, paired_vs_control, USES_UPDATE, ALL_ROWS, FEATURE_GROUPS_DEFAULT,
    brier_score_loss,
)


def load_norm(path, mu=None, sd=None):
    """Load a len-6 causal npz. Standardize per-feature. If mu/sd given (source stats), use them
    (source-normalization); else self-normalize. Returns X, y(0/1), subj(str), mu, sd."""
    d = np.load(path, allow_pickle=True)
    X = d["X_seq"].astype(np.float32)
    y = d["y"].astype(int)
    if set(np.unique(y).tolist()) == {1, 2}:
        y = (y == 2).astype(int)
    subj = np.asarray(d["subject"] if "subject" in d.files else d["subjects"]).astype(str)
    if mu is None or sd is None:
        mu = X.reshape(-1, X.shape[2]).mean(0)
        sd = X.reshape(-1, X.shape[2]).std(0) + 1e-8
    X = (X - mu) / sd
    return X, y, subj, mu, sd


def transfer_run(Xs, ys, Xt, yt, subj_t, rows, seeds, epochs,
                 onboard=30, embargo=5, feature_groups=None, do_faithfulness=True,
                 save_preds=False):
    feature_groups = feature_groups or FEATURE_GROUPS_DEFAULT
    tgt_subjects = sorted(np.unique(subj_t))
    fold_records, faith_records, pred_records = [], [], []
    for seed in seeds:
        for row in rows:
            # one training per (model, seed) on the FULL source set
            set_seed(seed * 100 + (abs(hash(row)) % 97))
            model = make_model(row, Xs.shape[2], Xs.shape[1])
            model = train_model(model, Xs, ys, epochs=epochs)
            did_faith = False
            for s in tgt_subjects:
                te_mask = subj_t == s
                Xte_all, yte_all = Xt[te_mask], yt[te_mask]
                n_on = min(onboard, max(0, len(Xte_all) - embargo - 5))
                X_on = Xte_all[:n_on]
                Xte, yte = Xte_all[n_on + embargo:], yte_all[n_on + embargo:]
                if len(np.unique(yte)) < 2:
                    continue
                pk = build_personal_keys(model, X_on) if model.cfg["use_personal_mem"] else None
                probs, conf = score_stream(model, Xte, pk, use_update=(row in USES_UPDATE))
                if save_preds:
                    _lg = lambda a: np.log(np.clip(a, 1e-7, 1 - 1e-7) / (1 - np.clip(a, 1e-7, 1 - 1e-7)))
                    for _p, _c, _y in zip(probs, conf, yte):
                        pred_records.append(dict(model=row, seed=int(seed), subject=str(s),
                                                 split="score", prob=float(_p),
                                                 logit=float(_lg(_p)), conf=float(_c), y=int(_y)))
                    if len(X_on):
                        p_on, c_on = score_stream(model, X_on, pk, use_update=False)
                        for _p, _c in zip(p_on, c_on):
                            pred_records.append(dict(model=row, seed=int(seed), subject=str(s),
                                                     split="onboard", prob=float(_p),
                                                     logit=float(_lg(_p)), conf=float(_c), y=-1))
                auc = safe_auc(yte, probs)
                rec = dict(model=row, seed=int(seed), subject=str(s), n_score=len(yte),
                           pr=auc["pr"], roc=auc["roc"],
                           ece=ece_score(probs, yte),
                           brier=float(brier_score_loss(yte, np.clip(probs, 0, 1))),
                           cov_acc80=risk_coverage_accuracy(probs, yte, conf, 0.8))
                for gname, (a, b) in feature_groups.items():
                    Xdrop = Xte.copy(); Xdrop[:, :, a:b] = 0.0
                    pd_, _ = score_stream(model, Xdrop, pk, use_update=(row in USES_UPDATE))
                    ad = safe_auc(yte, pd_)
                    rec[f"pr_drop_{gname}"] = (auc["pr"] - ad["pr"]) if not np.isnan(ad["pr"]) else np.nan
                fold_records.append(rec)
                if (do_faithfulness and row == "B6_full" and seed == seeds[0] and not did_faith):
                    faith_records += faithfulness_audit(model, Xte, yte, pk)
                    did_faith = True
    return pd.DataFrame(fold_records), pd.DataFrame(faith_records), pd.DataFrame(pred_records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_npz", required=True, help="training domain (WESAD) len-6 npz")
    ap.add_argument("--target_npz", required=True, help="test domain (Zenodo exercise) len-6 npz")
    ap.add_argument("--out", default="./transfer_out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--rows", nargs="+", default=ALL_ROWS)
    ap.add_argument("--target_norm", choices=["self", "source"], default="self",
                    help="standardize target by its own stats (self, default) or by source stats")
    ap.add_argument("--save_preds", action="store_true",
                    help="dump per-window probs/logits (needed for post-hoc calibration repair)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    epochs = 2 if args.smoke else args.epochs

    Xs, ys, subj_s, mu, sd = load_norm(args.source_npz)
    if args.target_norm == "source":
        Xt, yt, subj_t, _, _ = load_norm(args.target_npz, mu=mu, sd=sd)
    else:
        Xt, yt, subj_t, _, _ = load_norm(args.target_npz)
    assert Xs.shape[1:] == Xt.shape[1:], f"shape mismatch {Xs.shape} vs {Xt.shape} — feature schema must match"
    print(f"[device={E.DEVICE}] source={Xs.shape} ({len(np.unique(subj_s))} subj)  "
          f"target={Xt.shape} ({len(np.unique(subj_t))} subj)  target_norm={args.target_norm}")

    folds, faith, preds = transfer_run(Xs, ys, Xt, yt, subj_t, args.rows, args.seeds, epochs,
                                       save_preds=args.save_preds)
    folds.to_csv(os.path.join(args.out, "transfer_folds.csv"), index=False)
    summarize(folds).to_csv(os.path.join(args.out, "transfer_summary.csv"), index=False)
    paired_vs_control(folds).to_csv(os.path.join(args.out, "transfer_paired.csv"), index=False)
    if len(preds):
        preds.to_csv(os.path.join(args.out, "transfer_predictions.csv"), index=False)
        print(f"wrote transfer_predictions.csv ({len(preds)} rows)")
    if len(faith):
        faith.to_csv(os.path.join(args.out, "transfer_faithfulness.csv"), index=False)
    with open(os.path.join(args.out, "transfer_manifest.json"), "w") as f:
        json.dump(dict(source=args.source_npz, target=args.target_npz, rows=args.rows,
                       seeds=list(args.seeds), epochs=epochs, target_norm=args.target_norm,
                       device=str(E.DEVICE), src_shape=list(Xs.shape), tgt_shape=list(Xt.shape)), f, indent=2)

    print("\n=== TRANSFER SUMMARY (WESAD -> target) ===")
    cols = ["model", "pr_mean", "roc_mean", "ece_mean", "brier_mean", "cov_acc80_mean"]
    s = summarize(folds)
    print(s[[c for c in cols if c in s.columns]].to_string(index=False))
    print("\nWrote:", args.out)


if __name__ == "__main__":
    main()
