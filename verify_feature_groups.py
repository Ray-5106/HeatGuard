"""
verify_feature_groups.py -- confirm the sensor-group column slices used by the C4
sensor-dropout test in cpdm_hopkan_v3.py match the actual V2 feature order.

Run BEFORE trusting the pr_drop_* columns:
    python verify_feature_groups.py --manifest wesad_v2_feature_manifest.csv
    # or infer from the feature CSV header:
    python verify_feature_groups.py --features wesad_v2_wrist_features.csv

It prints, for each of PPG_HRV / EDA / TEMP / MOVE, the (start,end) column indices to
put in FEATURE_GROUPS_DEFAULT. If your columns are not contiguous by group, it tells you
so you can either reorder the feature matrix or pass explicit indices.
"""
import argparse, sys, pandas as pd

KEYS = {
    "PPG_HRV": ["bvp", "ppg", "hr", "hrv", "rmssd", "sdnn", "ibi", "pulse", "peak", "beat", "spectral"],
    "EDA":     ["eda", "scr", "scl", "tonic", "phasic", "conductance"],
    "TEMP":    ["temp", "skint", "skin_t", "thermo"],
    "MOVE":    ["acc", "accel", "move", "motion", "jerk", "activity", "magnitude"],
}
DROP = {"subject", "start", "label", "start_s", "id"}


def classify(col):
    c = col.lower()
    for g, ks in KEYS.items():
        if any(k in c for k in ks):
            return g
    return "UNKNOWN"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--features", default=None)
    a = ap.parse_args()
    if a.manifest:
        m = pd.read_csv(a.manifest)
        # manifest may have a 'feature'/'name' column; else use its columns
        col = next((c for c in m.columns if c.lower() in ("feature", "name", "feature_name")), None)
        feats = list(m[col]) if col else list(m.columns)
    elif a.features:
        feats = [c for c in pd.read_csv(a.features, nrows=1).columns if c not in DROP]
    else:
        print("give --manifest or --features"); sys.exit(1)

    groups = [classify(f) for f in feats]
    print(f"{len(feats)} feature columns (in order):")
    for i, (f, g) in enumerate(zip(feats, groups)):
        print(f"  [{i:2d}] {g:8s}  {f}")
    print("\nContiguity check / suggested FEATURE_GROUPS_DEFAULT:")
    ok = True
    for g in ["PPG_HRV", "EDA", "TEMP", "MOVE", "UNKNOWN"]:
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if not idx:
            continue
        contiguous = idx == list(range(idx[0], idx[-1] + 1))
        flag = "" if contiguous else "  <-- NOT CONTIGUOUS: reorder columns or pass explicit indices"
        if not contiguous and g != "UNKNOWN":
            ok = False
        print(f'  "{g}": ({idx[0]}, {idx[-1] + 1}),{flag}')
    if any(g == "UNKNOWN" for g in groups):
        print("\nWARNING: some columns are UNKNOWN — add keywords to KEYS or assign them manually.")
    print("\n=> " + ("Contiguous groups: the defaults in cpdm_hopkan_v3.py are safe."
                     if ok else "Non-contiguous: fix before trusting sensor-dropout labels."))


if __name__ == "__main__":
    main()
