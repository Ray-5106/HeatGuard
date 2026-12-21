"""
HeatGuard / HopKAN -- Review 1 starter pipeline.
Demonstrates the Week-1 plan end-to-end on SYNTHETIC physiological data
(so it runs anywhere with no downloads). Swap the data-loading cell for the
real PhysioNet / AutoTherm dataset later.

Pipeline:
  synthetic signals -> sliding windows -> features -> PSI danger labels
  -> baseline anomaly detectors trained on NORMAL only (Isolation Forest,
  One-Class SVM) -> anomaly scores -> alarm logic (threshold + persistence)
  -> early-warning LEAD TIME + PR-AUC / ROC-AUC.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

rng = np.random.default_rng(42)

# ----------------------------------------------------------------------
# 1. SIMULATE a wearable session at 1 Hz for 60 minutes.
#    First ~38 min = coping normally. Then a heat-strain ramp begins.
# ----------------------------------------------------------------------
fs = 1                      # 1 sample / second
T  = 60 * 60               # 60 minutes
t  = np.arange(T)
ramp_start = 38 * 60       # heat strain begins at minute 38

def ramp(x, start, lo, hi, dur):
    y = np.full_like(x, lo, dtype=float)
    m = x >= start
    y[m] = lo + (hi - lo) * np.clip((x[m] - start) / dur, 0, 1)
    return y

HR     = 75 + ramp(t, ramp_start, 0, 70, 18*60) + rng.normal(0, 2.5, T)   # bpm
skinT  = 33 + ramp(t, ramp_start, 0, 5.5, 20*60) + rng.normal(0, 0.08, T) # deg C (proxy)
EDA    = 2.0 + ramp(t, ramp_start, 0, 6, 16*60)                            # microS
EDA   += rng.normal(0, 0.15, T) + (t>ramp_start)*rng.normal(0,0.4,T)       # erratic late
ambT   = 30 + ramp(t, ramp_start, 0, 8, 22*60) + rng.normal(0, 0.2, T)     # deg C
humid  = 55 + rng.normal(0, 1.5, T)                                        # %RH
df = pd.DataFrame(dict(t=t, HR=HR, skinT=skinT, EDA=EDA, ambT=ambT, humid=humid))

# ----------------------------------------------------------------------
# 2. PSI danger label (Moran 1998), using skin temp as a proxy for core.
#    PSI = 5*(Tt-T0)/(39.5-T0) + 5*(HRt-HR0)/(180-HR0), clipped 0..10.
#    Danger event = first time PSI crosses 7.5 (high strain).
# ----------------------------------------------------------------------
T0, HR0 = df.skinT[:300].mean(), df.HR[:300].mean()
df["PSI"] = np.clip(5*(df.skinT-T0)/(39.5-T0) + 5*(df.HR-HR0)/(180-HR0), 0, 10)
DANGER = 7.5
cross = np.where(df.PSI.values >= DANGER)[0]
event_t = int(cross[0]) if len(cross) else None
print(f"PSI danger crossing (event) at t = {event_t}s  (min {event_t/60:.1f})")

# ----------------------------------------------------------------------
# 3. SLIDING WINDOWS -> features (mean, std, slope) per signal.
# ----------------------------------------------------------------------
WIN, STRIDE = 60, 10
sig_cols = ["HR","skinT","EDA","ambT","humid"]
def slope(a):
    x = np.arange(len(a)); return np.polyfit(x, a, 1)[0]
rows, w_end = [], []
for s in range(0, T-WIN+1, STRIDE):
    w = df.iloc[s:s+WIN]; feat = {}
    for c in sig_cols:
        feat[f"{c}_mean"]=w[c].mean(); feat[f"{c}_std"]=w[c].std(); feat[f"{c}_slope"]=slope(w[c].values)
    feat["heat_index"]=w.ambT.mean()+0.05*w.humid.mean()   # crude feels-like proxy
    rows.append(feat); w_end.append(s+WIN)
W = pd.DataFrame(rows); w_end = np.array(w_end)
# window is "danger" if it ends at/after the PSI crossing
y = (w_end >= event_t).astype(int)
print(f"{len(W)} windows, {y.sum()} danger windows")

# ----------------------------------------------------------------------
# 4. TRAIN ON NORMAL ONLY. Use the first 30 min of windows (all normal).
# ----------------------------------------------------------------------
train_mask = w_end <= 30*60
Xtr = W[train_mask].values
scaler = StandardScaler().fit(Xtr)
Xtr_s, X_s = scaler.transform(Xtr), scaler.transform(W.values)

iso = IsolationForest(n_estimators=300, contamination="auto", random_state=42).fit(Xtr_s)
ocs = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Xtr_s)
# higher score = more anomalous
score_iso = -iso.score_samples(X_s)
score_ocs = -ocs.decision_function(X_s)

def norm01(a): return (a-a.min())/(a.max()-a.min()+1e-9)
score_iso, score_ocs = norm01(score_iso), norm01(score_ocs)

# ----------------------------------------------------------------------
# 5. METRICS + ALARM LOGIC + LEAD TIME.
# ----------------------------------------------------------------------
def smooth(a, k=6):
    return pd.Series(a).rolling(k, min_periods=1).mean().values

def alarm_leadtime(score, thr_pct=99.0, persist=4):
    sm = smooth(score)                                  # rolling mean kills single-window spikes
    thr = np.percentile(sm[train_mask], thr_pct)        # threshold learned from NORMAL only
    hot = sm >= thr
    fire = None
    for i in range(len(hot)-persist+1):
        if hot[i:i+persist].all(): fire = w_end[i]; break
    lead = (event_t - fire) if fire is not None else None
    return thr, fire, lead, sm

results = {}
for name, sc in [("IsolationForest", score_iso), ("OneClassSVM", score_ocs)]:
    pr, roc = average_precision_score(y, sc), roc_auc_score(y, sc)
    thr, fire, lead, sm = alarm_leadtime(sc)
    results[name] = dict(pr=pr, roc=roc, thr=thr, fire=fire, lead=lead, score=sc, sm=sm)
    lead_txt = f"{lead}s ({lead/60:.1f} min) EARLY" if lead and lead>0 else str(lead)
    print(f"{name:16s} PR-AUC={pr:.3f} ROC-AUC={roc:.3f}  alarm@{fire}s  lead={lead_txt}")

# ----------------------------------------------------------------------
# 6. FIGURE A -- the raw signals + PSI with the danger event.
# ----------------------------------------------------------------------
fig, ax = plt.subplots(2,1, figsize=(11,6.2), sharex=True)
tm = df.t/60
ax[0].plot(tm, df.HR, label="Heart rate (bpm)", color="#C0392B")
ax[0].plot(tm, df.skinT*4-90, label="Skin temp (scaled)", color="#E67E22")
ax[0].plot(tm, df.EDA*5+40, label="Sweat/EDA (scaled)", color="#2980B9")
ax[0].axvline(event_t/60, color="k", ls="--", lw=1.4, label="PSI danger crossing")
ax[0].set_ylabel("signals"); ax[0].legend(loc="upper left", fontsize=8, ncol=2)
ax[0].set_title("HeatGuard synthetic session — body signals slide into heat strain")
ax[1].plot(tm, df.PSI, color="#8E44AD", lw=1.8, label="PSI (strain index)")
ax[1].axhline(DANGER, color="r", ls=":", label="danger threshold 7.5")
ax[1].axvline(event_t/60, color="k", ls="--", lw=1.4)
ax[1].fill_between(tm, 0, 10, where=df.t>=event_t, color="red", alpha=0.06)
ax[1].set_ylabel("PSI 0–10"); ax[1].set_xlabel("time (minutes)")
ax[1].legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig("fig1_signals_psi.png", dpi=150); plt.close()

# ----------------------------------------------------------------------
# 7. FIGURE B -- anomaly score + alarm + LEAD TIME (the headline result).
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11,4.6))
wm = w_end/60
best = "IsolationForest"
r = results[best]
ax.plot(wm, r["sm"], color="#16A085", lw=1.9, label=f"{best} anomaly score (smoothed)")
ax.plot(wm, results["OneClassSVM"]["sm"], color="#95A5A6", lw=1.1, alpha=0.8, label="One-Class SVM (smoothed)")
ax.axhline(r["thr"], color="#16A085", ls=":", lw=1.2, label="alarm threshold (from normal)")
ax.axvline(event_t/60, color="k", ls="--", lw=1.5, label="PSI danger crossing (event)")
if r["fire"]:
    ax.axvline(r["fire"]/60, color="#16A085", ls="-", lw=1.8, label="HopKAN-baseline alarm")
    ax.annotate("", xy=(event_t/60, 0.5), xytext=(r["fire"]/60, 0.5),
                arrowprops=dict(arrowstyle="<->", color="darkgreen", lw=2))
    ax.text((r["fire"]+event_t)/2/60, 0.55,
            f"LEAD TIME\n{r['lead']/60:.1f} min early", ha="center", color="darkgreen",
            fontweight="bold", fontsize=10)
ax.fill_between(wm, 0, 1, where=w_end>=event_t, color="red", alpha=0.06)
ax.set_xlabel("time (minutes)"); ax.set_ylabel("anomaly score (0–1)")
ax.set_title("Baseline early warning: anomaly score rises BEFORE the danger threshold")
ax.legend(loc="upper left", fontsize=8, ncol=2); ax.set_ylim(0,1.05)
plt.tight_layout(); plt.savefig("fig2_anomaly_leadtime.png", dpi=150); plt.close()

# save a small results table
pd.DataFrame([{"model":k,"PR_AUC":round(v["pr"],3),"ROC_AUC":round(v["roc"],3),
               "alarm_s":v["fire"],"lead_min":round(v["lead"]/60,1) if v["lead"] else None}
              for k,v in results.items()]).to_csv("baseline_results.csv", index=False)
print("\nSaved: fig1_signals_psi.png, fig2_anomaly_leadtime.png, baseline_results.csv")
