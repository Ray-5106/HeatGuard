"""
build_zenodo_features.py
Tags-based feature + causal-sequence builder for the Zenodo 13993658 exercise/stress dataset
(Empatica E4). Produces the SAME 25 V2 features + len-6 causal sequences as the WESAD pipeline,
so within-Zenodo LOSO and WESAD->Zenodo transfer are directly comparable.

Design (verified from the dataset + tags.csv inspection):
  - Empatica E4 raw CSVs per subject folder: BVP(64) EDA(4) TEMP(4) ACC(32,xyz) HR IBI tags.
    Each CSV: row0 = start (UTC), row1 = sample rate, then samples.
  - tags.csv = button-press UTC timestamps delimiting protocol blocks.
  - EXERCISE sessions (AEROBIC/ANAEROBIC) begin with a ~3-min baseline warm-up, then graded exercise.
    => label 1 (baseline) = [session_start, tag[0]);  label 2 (elevated) = [tag[0], tag[-1]).
       Post-last-tag recovery is dropped (ambiguous). Requires >=2 tags.
  - Subject id for LOSO = the person code with any _a/_b split suffix removed, so a person's aerobic
    AND anaerobic sessions are grouped (no cross-session leakage of the same person).
  - Excluded (per data_contraints.txt): f07 (PPG+TEMP invalid); any split folder (_a/_b, partial).
    Incomplete-but-valid subjects (S03/S07 aerobic, S06 anaerobic) are KEPT (shorter exercise, valid signal).
  - STRESS category is OFF by default (within-session labels ambiguous; not the heat-relevant part).

Reuses build_features_and_sequences.py extractors so features are byte-comparable to WESAD.

Usage:
  python build_zenodo_features.py --root /content/zenodo/Wearable_Dataset --out . [--name zenodo] [--include-stress]
Outputs:
  <name>_v2_features.csv                      windows x (subject,start,label + 25 features)
  <name>_v2_causal_sequences_len6.npz         X_seq (N,6,25), y, subject
"""
import os, re, sys, glob, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

import build_features_and_sequences as B   # FEAT_ORDER, FS, windows_from_streams, build_sequences

EXCLUDE_PERSON = {"f07"}          # PPG + TEMP invalid -> our features unusable
DUR_MIN_SEC = 300                  # need at least 5 min of signal


def read_e4(path):
    df = pd.read_csv(path, header=None)
    start = pd.to_datetime(df.iloc[0, 0])
    fs = float(df.iloc[1, 0])
    data = df.iloc[2:].values.astype(float)
    return start, fs, data


def read_tags(path, start):
    if not os.path.exists(path):
        return []
    out = []
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append((pd.to_datetime(ln) - start).total_seconds())
        except Exception:
            pass
    return sorted(t for t in out if t >= 0)


def load_session(folder, subject):
    need = ["BVP.csv", "EDA.csv", "TEMP.csv", "ACC.csv"]
    if not all(os.path.exists(os.path.join(folder, f)) for f in need):
        return [], "missing-signal"
    bstart, _, bvp = read_e4(os.path.join(folder, "BVP.csv")); bvp = bvp.ravel()
    _, _, eda = read_e4(os.path.join(folder, "EDA.csv")); eda = eda.ravel()
    _, _, temp = read_e4(os.path.join(folder, "TEMP.csv")); temp = temp.ravel()
    _, _, acc = read_e4(os.path.join(folder, "ACC.csv"))            # N x 3
    dur = len(bvp) / B.FS["BVP"]
    if dur < DUR_MIN_SEC:
        return [], "too-short"
    tags = read_tags(os.path.join(folder, "tags.csv"), bstart)
    if len(tags) < 2:
        return [], "few-tags"
    t_base_end, t_ex_end = tags[0], tags[-1]
    if not (30 <= t_base_end < t_ex_end <= dur + 5):
        return [], "bad-tags"

    def label_fn(tc):
        if tc < t_base_end:
            return 1
        if tc < t_ex_end:
            return 2
        return None
    rows = B.windows_from_streams(bvp, eda, temp, acc, label_fn, subject, dur)
    return rows, "ok"


def person_of(folder_name):
    return re.sub(r"_[abAB]$", "", folder_name)


def build_sequences_by_session(df):
    """Contiguous len-6 causal sequences built WITHIN each session (so session-relative
    `start` times never collide across a person's aerobic/anaerobic sessions). The LOSO
    group id emitted is the PERSON (df['subject']); grouping key is df['session']."""
    feats = B.FEAT_ORDER
    Xs, ys, ss = [], [], []
    for _, g in df.groupby("session"):
        g = g.sort_values("start")
        arr = g[feats].values.astype(np.float32)
        starts = g["start"].values
        labs = g["label"].values
        person = g["subject"].values
        for i in range(B.SEQ_LEN - 1, len(g)):
            seg = starts[i - B.SEQ_LEN + 1:i + 1]
            if np.all(np.diff(seg) == B.STRIDE_SEC):
                Xs.append(arr[i - B.SEQ_LEN + 1:i + 1]); ys.append(labs[i]); ss.append(person[i])
    return np.asarray(Xs), np.asarray(ys), np.asarray(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir containing AEROBIC/ ANAEROBIC/ (STRESS/)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--name", default="zenodo")
    ap.add_argument("--include-stress", action="store_true")
    a = ap.parse_args()

    cats = ["AEROBIC", "ANAEROBIC"] + (["STRESS"] if a.include_stress else [])
    frames, kept, skipped = [], [], []
    for cat in cats:
        for folder in sorted(glob.glob(os.path.join(a.root, cat, "*"))):
            if not os.path.isdir(folder):
                continue
            fname = os.path.basename(folder)
            person = person_of(fname)
            if fname != person:                      # split folder (_a/_b) -> skip partial
                skipped.append((cat, fname, "split")); continue
            if person in EXCLUDE_PERSON:
                skipped.append((cat, fname, "excluded")); continue
            r, why = load_session(folder, person)
            if r:
                g = pd.DataFrame(r, columns=["subject", "start", "label"] + B.FEAT_ORDER)
                g["session"] = f"{person}#{cat}"     # per-session key for sequence building
                frames.append(g); kept.append((cat, person, len(r)))
            else:
                skipped.append((cat, fname, why))

    if not frames:
        print("NO windows built. Check --root path and structure."); sys.exit(1)
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    fcsv = os.path.join(a.out, f"{a.name}_v2_features.csv")
    df[["subject", "start", "label"] + B.FEAT_ORDER].to_csv(fcsv, index=False)
    X, y, s = build_sequences_by_session(df)
    npz = os.path.join(a.out, f"{a.name}_v2_causal_sequences_len6.npz")
    np.savez(npz, X_seq=X, y=y, subject=s)

    print("=== KEPT sessions (category, person, #windows) ===")
    for c, p, n in kept:
        print(f"  {c:9s} {p:6s} {n}")
    print(f"\nkept sessions: {len(kept)} | skipped: {len(skipped)}")
    print("skipped:", skipped)
    print(f"\nunique persons (LOSO groups): {df['subject'].nunique()} -> {sorted(df['subject'].unique())}")
    print("windows:", len(df),
          "| labels:", dict(zip(*np.unique(df['label'], return_counts=True))),
          "| missing:", int(df[B.FEAT_ORDER].isna().sum().sum()))
    print("sequences:", X.shape, "| seq labels:", dict(zip(*np.unique(y, return_counts=True))))
    print("per-person sequence counts:")
    print(pd.Series(s).value_counts().sort_index().to_string())
    print(f"\nwrote {fcsv}\nwrote {npz}")


if __name__ == "__main__":
    main()
