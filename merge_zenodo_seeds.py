#!/usr/bin/env python3
"""
merge_zenodo_seeds.py  — torch-free merge of seed-by-seed Zenodo v3 runs.

Each seed was run into its own folder (zenodo_v3_out_s0 ... _s4), and
cpdm_hopkan_v3.py writes cpdm_v3_folds.csv + friends only at the very end of a
run. This script concatenates the per-seed folds.csv, re-aggregates the summary
(bootstrap CI over subjects*seeds), recomputes the paired Wilcoxon vs the A1
KAN-GRU control, and stacks the per-seed faithfulness rows.

Reuses the SAME statistics as cpdm_hopkan_v3.summarize / paired_vs_control but
reimplements them with numpy/scipy only, so it runs in the CPU sandbox (no torch).

Usage:
    python merge_zenodo_seeds.py --dirs zenodo_v3_out_s0 zenodo_v3_out_s1 \
        zenodo_v3_out_s2 zenodo_v3_out_s3 zenodo_v3_out_s4 --out zenodo_v3_merged
    # or just point at a parent and let it glob:
    python merge_zenodo_seeds.py --glob "zenodo_v3_out_s*" --out zenodo_v3_merged
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

try:
    from scipy import stats
except Exception:
    stats = None


def bootstrap_ci(vals, n=2000, seed=0):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n, len(vals)))].mean(axis=1)
    return (float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def summarize(folds):
    metric_cols = [c for c in folds.columns if c not in ("model", "seed", "subject", "n_score")]
    rows = []
    for m, g in folds.groupby("model"):
        r = {"model": m}
        for c in metric_cols:
            mean, lo, hi = bootstrap_ci(g[c].values)
            r[f"{c}_mean"] = round(mean, 4) if not np.isnan(mean) else np.nan
            r[f"{c}_ci"] = f"[{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else "NA"
        rows.append(r)
    return pd.DataFrame(rows)


def paired_vs_control(folds, control="A1_KANGRU", metrics=("pr", "roc", "ece", "brier", "cov_acc80")):
    agg = folds.groupby(["model", "subject"]).mean(numeric_only=True).reset_index()
    if control not in set(agg.model):
        return pd.DataFrame()
    ctrl = agg[agg.model == control].set_index("subject")
    out = []
    for m, g in agg.groupby("model"):
        if m == control:
            continue
        g = g.set_index("subject")
        common = ctrl.index.intersection(g.index)
        for met in metrics:
            if met not in g.columns:
                continue
            d = (g.loc[common, met] - ctrl.loc[common, met]).values
            d = d[~np.isnan(d)]
            if len(d) < 3:
                continue
            try:
                pval = float(stats.wilcoxon(d).pvalue) if stats is not None else np.nan
            except Exception:
                pval = np.nan
            out.append(dict(model=m, metric=met, n=len(d),
                            mean_delta=float(np.mean(d)), median_delta=float(np.median(d)),
                            wilcoxon_p=pval))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=None, help="explicit list of per-seed output dirs")
    ap.add_argument("--glob", default="zenodo_v3_out_s*", help="glob for per-seed dirs (used if --dirs omitted)")
    ap.add_argument("--out", default="zenodo_v3_merged")
    args = ap.parse_args()

    dirs = args.dirs if args.dirs else sorted(glob.glob(args.glob))
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        raise SystemExit(f"No per-seed dirs found (dirs={args.dirs}, glob={args.glob}).")
    os.makedirs(args.out, exist_ok=True)
    print("Merging seed dirs:", dirs)

    fold_frames, faith_frames, seeds_seen = [], [], []
    for d in dirs:
        fp = os.path.join(d, "cpdm_v3_folds.csv")
        if not os.path.exists(fp):
            print(f"  ! WARN: {fp} missing — skipping {d}")
            continue
        f = pd.read_csv(fp)
        fold_frames.append(f)
        seeds_seen += sorted(f["seed"].unique().tolist())
        fpp = os.path.join(d, "cpdm_v3_faithfulness.csv")
        if os.path.exists(fpp):
            faith_frames.append(pd.read_csv(fpp))
        print(f"  + {d}: {len(f)} fold rows, seeds {sorted(f['seed'].unique().tolist())}")

    if not fold_frames:
        raise SystemExit("No folds.csv found in any dir.")

    folds = pd.concat(fold_frames, ignore_index=True)
    dup = folds.duplicated(subset=["model", "seed", "subject"]).sum()
    if dup:
        print(f"  ! WARN: {dup} duplicate (model,seed,subject) rows — a seed dir was reused. De-duping (keep last).")
        folds = folds.drop_duplicates(subset=["model", "seed", "subject"], keep="last")

    folds.to_csv(os.path.join(args.out, "cpdm_v3_folds.csv"), index=False)
    summarize(folds).to_csv(os.path.join(args.out, "cpdm_v3_summary.csv"), index=False)
    paired_vs_control(folds).to_csv(os.path.join(args.out, "cpdm_v3_paired.csv"), index=False)
    if faith_frames:
        pd.concat(faith_frames, ignore_index=True).to_csv(
            os.path.join(args.out, "cpdm_v3_faithfulness.csv"), index=False)

    manifest = dict(
        merged_from=dirs,
        seeds=sorted(set(int(s) for s in seeds_seen)),
        n_models=int(folds["model"].nunique()),
        n_subjects=int(folds["subject"].nunique()),
        n_fold_rows=int(len(folds)),
    )
    with open(os.path.join(args.out, "cpdm_v3_manifest_merged.json"), "w") as fjson:
        json.dump(manifest, fjson, indent=2)

    print("\n=== MERGED SUMMARY ===")
    print(summarize(folds).to_string(index=False))
    print("\nWrote:", args.out, "\nManifest:", manifest)


if __name__ == "__main__":
    main()
