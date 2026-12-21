"""
build_features_and_sequences.py
Unified V2 feature + causal-sequence builder for Empatica-E4-style wrist data.

Turns raw BVP/EDA/TEMP/ACC into the SAME 25 V2 features and the SAME length-6 causal
sequence tensor the CPDM-HopKAN v3 engine expects. Use it to (a) regenerate the WESAD
npz, and (b) build the identical pipeline for the public heat/exercise dataset
(Zenodo 13993658, Empatica E4) so results are directly comparable.

25 features (order == FEATURE_GROUPS_DEFAULT in cpdm_hopkan_v3.py):
  PPG/HRV [0:10]  hr_mean,hr_std,hrv_rmssd,hrv_sdnn,peak_count,ibi_mean,ibi_std,
                  pulse_amp_mean,pulse_amp_std,ppg_spec_energy
  EDA     [10:17] eda_tonic_mean,eda_phasic_mean,scr_count,scr_amp_mean,eda_std,
                  eda_slope,eda_phasic_auc
  TEMP    [17:21] temp_mean,temp_std,temp_slope,temp_delta_baseline
  MOVE    [21:25] acc_mag_mean,acc_mag_std,acc_energy,acc_jerk

Two input modes:
  --wesad  PATH  : a WESAD S*.pkl (wrist dict: BVP 64Hz, EDA/TEMP 4Hz, ACC 32Hz; label 700Hz)
  --e4dir  DIR   : an Empatica E4 session folder with BVP.csv/EDA.csv/TEMP.csv/ACC.csv
                   (first row = start UTC, second row = sample rate) + a label rule (--label)

Outputs (to --out):
  <name>_v2_features.csv           windows x (subject,start,label + 25 features)
  <name>_v2_causal_sequences_len6.npz   X_seq (N,6,25), y, subject   <-- feed to cpdm_hopkan_v3.py

Requires: numpy pandas neurokit2 (falls back to simple DSP if neurokit2 missing).

NOTE: label mapping for the E4 heat dataset MUST match its real folder/condition layout.
The --label flag and the `session_label()` hook are where you wire that in; inspect the
dataset first (this script prints what it finds).
"""
import os, sys, glob, argparse, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

WIN_SEC, STRIDE_SEC, SEQ_LEN = 60, 10, 6
FS = dict(BVP=64, EDA=4, TEMP=4, ACC=32)

try:
    import neurokit2 as nk
    HAVE_NK = True
except Exception:
    HAVE_NK = False


# ---------------- feature extractors (per window) ----------------
def _slope(a):
    a = np.asarray(a, float)
    if len(a) < 2 or np.all(a == a[0]):
        return 0.0
    return float(np.polyfit(np.arange(len(a)), a, 1)[0])


def ppg_feats(bvp, fs=64):
    bvp = np.asarray(bvp, float)
    out = dict(hr_mean=0, hr_std=0, hrv_rmssd=0, hrv_sdnn=0, peak_count=0,
               ibi_mean=0, ibi_std=0, pulse_amp_mean=0, pulse_amp_std=0, ppg_spec_energy=0)
    if len(bvp) < fs * 5:
        return out
    try:
        if HAVE_NK:
            sig, info = nk.ppg_process(bvp, sampling_rate=fs)
            peaks = np.where(sig["PPG_Peaks"].values == 1)[0]
        else:
            b = (bvp - np.mean(bvp))
            thr = np.std(b)
            peaks = np.where((b[1:-1] > b[:-2]) & (b[1:-1] > b[2:]) & (b[1:-1] > thr))[0] + 1
        out["peak_count"] = float(len(peaks))
        if len(peaks) >= 3:
            ibi = np.diff(peaks) / fs * 1000.0        # ms
            out["ibi_mean"], out["ibi_std"] = float(ibi.mean()), float(ibi.std())
            out["hr_mean"] = float(60000.0 / ibi.mean()) if ibi.mean() > 0 else 0
            hr_series = 60000.0 / ibi
            out["hr_std"] = float(hr_series.std())
            out["hrv_rmssd"] = float(np.sqrt(np.mean(np.diff(ibi) ** 2)))
            out["hrv_sdnn"] = float(ibi.std())
            amp = bvp[peaks]
            out["pulse_amp_mean"], out["pulse_amp_std"] = float(amp.mean()), float(amp.std())
        sp = np.abs(np.fft.rfft(bvp - bvp.mean())) ** 2
        out["ppg_spec_energy"] = float(sp.sum() / len(bvp))
    except Exception:
        pass
    return out


def eda_feats(eda, fs=4):
    eda = np.asarray(eda, float)
    out = dict(eda_tonic_mean=0, eda_phasic_mean=0, scr_count=0, scr_amp_mean=0,
               eda_std=0, eda_slope=0, eda_phasic_auc=0)
    if len(eda) < 4:
        return out
    out["eda_std"], out["eda_slope"] = float(np.std(eda)), _slope(eda)
    try:
        if HAVE_NK:
            dec = nk.eda_phasic(nk.signal_sanitize(eda), sampling_rate=fs)
            tonic, phasic = dec["EDA_Tonic"].values, dec["EDA_Phasic"].values
            out["eda_tonic_mean"] = float(np.nanmean(tonic))
            out["eda_phasic_mean"] = float(np.nanmean(phasic))
            out["eda_phasic_auc"] = float(np.nansum(np.clip(phasic, 0, None)) / fs)
            pk = np.where((phasic[1:-1] > phasic[:-2]) & (phasic[1:-1] > phasic[2:]) &
                          (phasic[1:-1] > 0.01))[0] + 1
            out["scr_count"] = float(len(pk))
            out["scr_amp_mean"] = float(phasic[pk].mean()) if len(pk) else 0.0
        else:
            tonic = pd.Series(eda).rolling(max(2, fs * 4), min_periods=1, center=True).mean().values
            phasic = eda - tonic
            out["eda_tonic_mean"], out["eda_phasic_mean"] = float(tonic.mean()), float(phasic.mean())
            out["eda_phasic_auc"] = float(np.clip(phasic, 0, None).sum() / fs)
            pk = np.where((phasic[1:-1] > phasic[:-2]) & (phasic[1:-1] > phasic[2:]) & (phasic[1:-1] > 0.01))[0] + 1
            out["scr_count"] = float(len(pk)); out["scr_amp_mean"] = float(phasic[pk].mean()) if len(pk) else 0.0
    except Exception:
        pass
    return out


def temp_feats(temp, baseline=None):
    temp = np.asarray(temp, float)
    if len(temp) == 0:
        return dict(temp_mean=0, temp_std=0, temp_slope=0, temp_delta_baseline=0)
    b = baseline if baseline is not None else temp[0]
    return dict(temp_mean=float(temp.mean()), temp_std=float(temp.std()),
                temp_slope=_slope(temp), temp_delta_baseline=float(temp.mean() - b))


def acc_feats(acc):
    acc = np.asarray(acc, float)
    if acc.ndim == 2 and acc.shape[1] == 3:
        mag = np.sqrt((acc ** 2).sum(1))
    else:
        mag = np.abs(acc.ravel())
    if len(mag) == 0:
        return dict(acc_mag_mean=0, acc_mag_std=0, acc_energy=0, acc_jerk=0)
    jerk = np.diff(mag)
    return dict(acc_mag_mean=float(mag.mean()), acc_mag_std=float(mag.std()),
                acc_energy=float(np.mean(mag ** 2)),
                acc_jerk=float(np.mean(np.abs(jerk))) if len(jerk) else 0.0)


FEAT_ORDER = ["hr_mean","hr_std","hrv_rmssd","hrv_sdnn","peak_count","ibi_mean","ibi_std",
              "pulse_amp_mean","pulse_amp_std","ppg_spec_energy",
              "eda_tonic_mean","eda_phasic_mean","scr_count","scr_amp_mean","eda_std","eda_slope","eda_phasic_auc",
              "temp_mean","temp_std","temp_slope","temp_delta_baseline",
              "acc_mag_mean","acc_mag_std","acc_energy","acc_jerk"]


def window_features(bvp, eda, temp, acc, temp_baseline):
    f = {}
    f.update(ppg_feats(bvp, FS["BVP"])); f.update(eda_feats(eda, FS["EDA"]))
    f.update(temp_feats(temp, temp_baseline)); f.update(acc_feats(acc))
    return [f[k] for k in FEAT_ORDER]


def windows_from_streams(bvp, eda, temp, acc, label_fn, subject, dur_sec):
    """Slide 60s/10s windows over the session; label each via label_fn(t_center_sec)."""
    rows = []
    temp_baseline = np.asarray(temp, float)[:FS["TEMP"] * 60].mean() if len(temp) else None
    for start in range(0, int(dur_sec) - WIN_SEC + 1, STRIDE_SEC):
        e = start + WIN_SEC
        bw = bvp[start * FS["BVP"]:e * FS["BVP"]]
        ew = eda[start * FS["EDA"]:e * FS["EDA"]]
        tw = temp[start * FS["TEMP"]:e * FS["TEMP"]]
        aw = acc[start * FS["ACC"]:e * FS["ACC"]]
        lab = label_fn((start + e) / 2)
        if lab is None:
            continue
        rows.append([subject, start, int(lab)] + window_features(bw, ew, tw, aw, temp_baseline))
    return rows


def build_sequences(df):
    """Contiguous len-6 causal sequences per subject; reset across time gaps; label = last window."""
    feats = FEAT_ORDER
    Xs, ys, ss = [], [], []
    for subj, g in df.groupby("subject"):
        g = g.sort_values("start")
        arr = g[feats].values.astype(np.float32)
        starts = g["start"].values; labs = g["label"].values
        for i in range(SEQ_LEN - 1, len(g)):
            # require contiguity (stride steps) across the window
            seg = starts[i - SEQ_LEN + 1:i + 1]
            if np.all(np.diff(seg) == STRIDE_SEC):
                Xs.append(arr[i - SEQ_LEN + 1:i + 1]); ys.append(labs[i]); ss.append(subj)
    return np.asarray(Xs), np.asarray(ys), np.asarray(ss)


# ---------------- loaders ----------------
def load_wesad_pkl(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    w = d["signal"]["wrist"]
    bvp = np.asarray(w["BVP"]).ravel(); eda = np.asarray(w["EDA"]).ravel()
    temp = np.asarray(w["TEMP"]).ravel(); acc = np.asarray(w["ACC"], float)
    lab700 = np.asarray(d["label"]).ravel()   # 700 Hz chest labels
    dur = len(bvp) / FS["BVP"]
    subject = str(d.get("subject", os.path.basename(path).split(".")[0]))

    def label_fn(tc):
        idx = int(tc * 700)
        if idx >= len(lab700):
            return None
        l = lab700[idx]
        if l == 1:  # baseline
            return 1
        if l == 2:  # stress
            return 2
        return None
    return windows_from_streams(bvp, eda, temp, acc, label_fn, subject, dur)


def read_e4_csv(path):
    """Empatica E4 CSV: row0=start UTC, row1=sample rate, then samples."""
    raw = pd.read_csv(path, header=None).values.ravel() if path.endswith("EDA.csv") or path.endswith("TEMP.csv") or path.endswith("BVP.csv") else None
    arr = pd.read_csv(path, header=None)
    fs = float(arr.iloc[1, 0])
    data = arr.iloc[2:].values.astype(float)
    return data, fs


def load_e4_session(folder, subject, label_value):
    """Load one E4 session folder -> windows, all labeled `label_value` (edit as needed)."""
    def rd(name):
        p = os.path.join(folder, name)
        return read_e4_csv(p)[0] if os.path.exists(p) else np.array([])
    bvp = rd("BVP.csv").ravel(); eda = rd("EDA.csv").ravel(); temp = rd("TEMP.csv").ravel()
    acc = rd("ACC.csv")
    if acc.size and acc.ndim == 1:
        acc = acc.reshape(-1, 3) if acc.size % 3 == 0 else acc.reshape(-1, 1)
    dur = len(bvp) / FS["BVP"] if len(bvp) else 0
    return windows_from_streams(bvp, eda, temp, acc, lambda tc: label_value, subject, dur)


def session_label(folder_name):
    """EDIT THIS for the real Zenodo layout. Map condition -> {1 baseline/rest, 2 elevated}."""
    n = folder_name.lower()
    if "stress" in n or "aerobic" in n or "anaerobic" in n or "exercise" in n:
        return 2
    if "base" in n or "rest" in n or "relax" in n:
        return 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wesad", nargs="*", help="one or more WESAD S*.pkl files")
    ap.add_argument("--e4root", help="root dir containing E4 session subfolders")
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    if a.wesad:
        for p in a.wesad:
            print("WESAD:", p); rows += load_wesad_pkl(p)
    if a.e4root:
        subs = [d for d in glob.glob(os.path.join(a.e4root, "*")) if os.path.isdir(d)]
        print(f"E4 sessions found: {len(subs)} (inspect and fix session_label if labels look wrong)")
        for d in subs:
            lab = session_label(os.path.basename(d))
            subject = os.path.basename(os.path.dirname(d)) or os.path.basename(d)
            print("  ", d, "-> label", lab)
            if lab is not None:
                rows += load_e4_session(d, subject, lab)
    if not rows:
        print("No data. Provide --wesad S*.pkl and/or --e4root DIR."); sys.exit(1)
    cols = ["subject", "start", "label"] + FEAT_ORDER
    df = pd.DataFrame(rows, columns=cols)
    fpath = os.path.join(a.out, f"{a.name}_v2_features.csv"); df.to_csv(fpath, index=False)
    X, y, s = build_sequences(df)
    npz = os.path.join(a.out, f"{a.name}_v2_causal_sequences_len6.npz")
    np.savez(npz, X_seq=X, y=y, subject=s)
    print(f"\nwrote {fpath}  ({len(df)} windows)")
    print(f"wrote {npz}  X_seq={X.shape}  labels={dict(zip(*np.unique(y, return_counts=True)))}")
    print("missingness:", int(df[FEAT_ORDER].isna().sum().sum()))


if __name__ == "__main__":
    main()
