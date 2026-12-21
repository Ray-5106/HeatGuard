import numpy as np, pandas as pd, glob, warnings
from scipy.stats import wilcoxon
warnings.filterwarnings("ignore")
BASE="/sessions/nice-wizardly-faraday/mnt/ML PBL"

# ---- engine function copied VERBATIM ----
def risk_coverage_accuracy(probs, labels, confidence, coverage=0.8):
    probs=np.asarray(probs); labels=np.asarray(labels); confidence=np.asarray(confidence)
    order=np.argsort(-confidence); k=max(1,int(coverage*len(order))); sel=order[:k]
    preds=(probs[sel]>=0.5).astype(int)
    return float((preds==labels[sel]).mean())

folds=pd.read_csv(f"{BASE}/sweep_s2_merged/sweep_folds.csv")
preds=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{BASE}/sweep_s2_seed*/sweep_predictions.csv"))])
print("folds",folds.shape,"preds",preds.shape)

# ---- GATE: recompute cov_acc80 from predictions, must match engine ----
rec=[]
for (m,s,su),g in preds.groupby(["model","seed","subject"]):
    rec.append(dict(model=m,seed=s,subject=su,
        **{f"cov{int(c*100)}": risk_coverage_accuracy(g["prob"].values,g["y"].values,g["conf"].values,c)
           for c in [0.5,0.6,0.7,0.8,0.9,1.0]}))
cov=pd.DataFrame(rec)
mg=folds.merge(cov,on=["model","seed","subject"])
gate=np.abs(mg["cov_acc80"]-mg["cov80"]).max()
print(f"\n*** VALIDATION GATE: max|engine cov_acc80 - recomputed| = {gate:.3e} ***")
assert gate<1e-9, "GATE FAILED"

def paired(df,a,b,col):
    p=df.pivot_table(index=["seed","subject"],columns="model",values=col)
    p=p[[a,b]].dropna(); d=p[a]-p[b]
    if (d==0).all(): return len(d),0.0,1.0
    return len(d), float(d.mean()), float(wilcoxon(p[a],p[b])[1])

print("\n===== 1. COVERAGE SWEEP: B6_full vs A1_KANGRU control =====")
print(f"{'coverage':>9} {'B6':>8} {'A1':>8} {'delta':>9} {'p':>10}")
for c in [50,60,70,80,90,100]:
    n,d,p=paired(mg,"B6_full","A1_KANGRU",f"cov{c}")
    b=mg[mg.model=="B6_full"][f"cov{c}"].mean(); a=mg[mg.model=="A1_KANGRU"][f"cov{c}"].mean()
    star="***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "ns"
    print(f"{c:>8}% {b:>8.4f} {a:>8.4f} {d:>+9.4f} {p:>10.4f} {star}")

print("\n===== 2. AURC-style: mean over coverages 50-100 =====")
mg["covAUC"]=mg[[f"cov{c}" for c in [50,60,70,80,90,100]]].mean(axis=1)
n,d,p=paired(mg,"B6_full","A1_KANGRU","covAUC")
print(f"n={n} delta={d:+.4f} p={p:.4f}")

print("\n===== 3. MULTIPLICITY: all 8 models vs control on cov_acc80 =====")
res=[]
for m in sorted(folds.model.unique()):
    if m=="A1_KANGRU": continue
    n,d,p=paired(folds,m,"A1_KANGRU","cov_acc80"); res.append((m,d,p))
res.sort(key=lambda x:x[2])
k=len(res)
print(f"{'model':>18} {'delta':>9} {'raw p':>9} {'Holm':>9} {'BH-FDR':>9}")
bh_prev=1.0
bh={}
for i,(m,d,p) in enumerate(sorted(res,key=lambda x:-x[2])):
    bh_prev=min(bh_prev,p*k/(k-i)); bh[m]=bh_prev
holm=1e-9
for i,(m,d,p) in enumerate(res):
    holm=max(holm,min(1.0,p*(k-i)))
    print(f"{m:>18} {d:>+9.4f} {p:>9.4f} {holm:>9.4f} {bh[m]:>9.4f}")

print("\n===== 4. IS THE COMPLETE MEMORY REQUIRED? B6 vs each ablation (direct) =====")
for m in ["B5_dual_update","B4_dual_gated","B3_dual_fixedgate","B2_personalonly","B1_globalonly"]:
    n,d,p=paired(folds,"B6_full",m,"cov_acc80")
    print(f"  B6 - {m:<20} delta={d:+.4f}  p={p:.4f}  {'SIG' if p<0.05 else 'ns'}")

print("\n===== 5. PER-SUBJECT ROBUSTNESS (B6 - A1, cov_acc80) =====")
pv=folds.pivot_table(index=["seed","subject"],columns="model",values="cov_acc80")
d=(pv["B6_full"]-pv["A1_KANGRU"])
print(f"  folds where B6 > A1 : {(d>0).sum()}/{len(d)}   tie {(d==0).sum()}   worse {(d<0).sum()}")
bysub=d.groupby(level="subject").mean()
print(f"  subjects with mean delta > 0 : {(bysub>0).sum()}/{len(bysub)}")
print(f"  largest single-subject gain {bysub.max():+.4f} ({bysub.idxmax()}), worst {bysub.min():+.4f} ({bysub.idxmin()})")
top=bysub.sort_values(ascending=False)
print(f"  delta if top-2 subjects dropped: {bysub.drop(top.index[:2]).mean():+.4f} (full {bysub.mean():+.4f})")

print("\n===== 6. SENSOR DROPOUT — is there a SECOND axis of significance? =====")
for col in ["pr_drop_PPG_HRV","pr_drop_EDA","pr_drop_TEMP","pr_drop_MOVE"]:
    n,dd,p=paired(folds,"B6_full","A1_KANGRU",col)
    print(f"  {col:<16} B6 {folds[folds.model=='B6_full'][col].mean():+.4f} | A1 {folds[folds.model=='A1_KANGRU'][col].mean():+.4f} | delta {dd:+.4f} p={p:.4f} {'SIG' if p<0.05 else 'ns'}")

print("\n===== 7. FREE DEEP-ENSEMBLE PROBE (avg probs across 4 seeds) =====")
ok=True
for m in ["A1_KANGRU","B6_full"]:
    g=preds[preds.model==m]
    cnt=g.groupby(["subject","seed"]).size().unstack()
    if cnt.nunique(axis=1).max()!=1: ok=False
print("  row counts aligned across seeds:", ok)
if ok:
    out=[]
    for m in ["A1_KANGRU","B6_full"]:
        g=preds[preds.model==m].copy()
        g["idx"]=g.groupby(["subject","seed"]).cumcount()
        ens=g.groupby(["subject","idx"]).agg(prob=("prob","mean"),conf=("conf","mean"),y=("y","first")).reset_index()
        for su,h in ens.groupby("subject"):
            out.append(dict(model=m,subject=su,
                cov80=risk_coverage_accuracy(h["prob"].values,h["y"].values,h["conf"].values,0.8)))
    e=pd.DataFrame(out).pivot(index="subject",columns="model",values="cov80")
    print(f"  4-seed ENSEMBLE cov80 : A1 {e['A1_KANGRU'].mean():.4f}  B6 {e['B6_full'].mean():.4f}  delta {(e['B6_full']-e['A1_KANGRU']).mean():+.4f}  p={wilcoxon(e['B6_full'],e['A1_KANGRU'])[1]:.4f}")
    print(f"  single-model  cov80  : A1 {folds[folds.model=='A1_KANGRU'].cov_acc80.mean():.4f}  B6 {folds[folds.model=='B6_full'].cov_acc80.mean():.4f}")
    print(f"  >>> ensembled A1 ({e['A1_KANGRU'].mean():.4f}) vs single B6 ({folds[folds.model=='B6_full'].cov_acc80.mean():.4f})")
