"""Rebuild the WESAD len-6 causal sequence npz from wesad_v2_features.csv.
Pure numpy/pandas — reuses build_features_and_sequences.build_sequences logic verbatim.
Needed to unblock cpdm_transfer.py (WESAD source -> Zenodo target)."""
import numpy as np, pandas as pd, sys
SEQ_LEN, STRIDE_SEC = 6, 10
FEAT_ORDER = ["hr_mean","hr_std","hrv_rmssd","hrv_sdnn","peak_count","ibi_mean","ibi_std",
 "pulse_amp_mean","pulse_amp_std","ppg_spec_energy","eda_tonic_mean","eda_phasic_mean",
 "scr_count","scr_amp_mean","eda_std","eda_slope","eda_phasic_auc","temp_mean","temp_std",
 "temp_slope","temp_delta_baseline","acc_mag_mean","acc_mag_std","acc_energy","acc_jerk"]

def build_sequences(df):
    Xs, ys, ss = [], [], []
    for subj, g in df.groupby("subject"):
        g = g.sort_values("start")
        arr = g[FEAT_ORDER].values.astype(np.float32)
        starts = g["start"].values; labs = g["label"].values
        for i in range(SEQ_LEN - 1, len(g)):
            seg = starts[i - SEQ_LEN + 1:i + 1]
            if np.all(np.diff(seg) == STRIDE_SEC):
                Xs.append(arr[i - SEQ_LEN + 1:i + 1]); ys.append(labs[i]); ss.append(subj)
    return np.asarray(Xs), np.asarray(ys), np.asarray(ss)

src = sys.argv[1] if len(sys.argv) > 1 else "wesad_v2_features.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "wesad_v2_causal_sequences_len6.npz"
df = pd.read_csv(src)
assert list(df.columns) == ["subject","start","label"]+FEAT_ORDER, "column mismatch"
X, y, s = build_sequences(df)
np.savez(out, X_seq=X.astype(np.float32), y=y.astype(np.int64), subject=s.astype("U4"))
print("wrote", out, "X_seq=", X.shape, "labels=", dict(zip(*np.unique(y, return_counts=True))),
      "subjects=", len(np.unique(s)), "NaNs=", int(np.isnan(X).sum()))
