# Zenodo v3 — Colab TRAINING RUN (seed-by-seed) — paste-ready

_Last updated: 2026-07-15. Features are already built; this doc is ONLY the training run._
_Resume anytime: features `zenodo_v2_causal_sequences_len6.npz` + patched `cpdm_hopkan_v3.py` are on disk._

## Why seed-by-seed (not one 5-seed job)
`cpdm_hopkan_v3.py` writes ALL outputs (`cpdm_v3_folds.csv` etc.) only at the very end of `main()`
(no checkpoints, no early stopping). A Colab disconnect mid-run = total loss. Seed 0 took ~70 min
(60 epochs, T4). Five seeds in one job ≈ 6 hrs unattended → high disconnect risk. So: run each seed
into its OWN folder (~70 min each, each survives independently), then merge the 5 `folds.csv` locally
with `merge_zenodo_seeds.py` (torch-free, runs in the sandbox — no GPU needed for the merge).

---

## STEP 0 — Runtime + uploads (do once)
1. Colab menu → **Runtime → Change runtime type → T4 GPU**.
2. Upload BOTH of these to `/content` (drag into the file pane, or use the cell below):
   - `cpdm_hopkan_v3.py`  ← **the patched version** (logit-space faithfulness fix; ~line 427).
   - `zenodo_v2_causal_sequences_len6.npz`  (5.8 MB — the inputs).

### Cell U0 — upload + verify you have the PATCHED script
```python
from google.colab import files
up = files.upload()   # pick cpdm_hopkan_v3.py AND zenodo_v2_causal_sequences_len6.npz
```
```python
# Verify the faithfulness patch is present (must print the LOGIT-space comment) and GPU is live.
!grep -n "measured in LOGIT space" cpdm_hopkan_v3.py || echo "!!! OLD SCRIPT — re-upload the patched cpdm_hopkan_v3.py"
!python -c "import numpy as np; d=np.load('zenodo_v2_causal_sequences_len6.npz',allow_pickle=True); print('X',d['X_seq'].shape,'y',d['y'].shape,'subj',len(np.unique(d['subject'])))"
!nvidia-smi -L
```
Expect: a line quoting `LOGIT space`, `X (9295, 6, 25) y (9295,) subj 33`, and a Tesla T4.

---

## STEP 1 — run seed 0 first (patched), confirm faithfulness is NON-NaN
Seed 0 doubles as the patch check: the old bug made faithfulness all-NaN.

### Cell R0 — seed 0
```python
!python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./zenodo_v3_out_s0 --seeds 0 --epochs 60
!echo "=== faithfulness (must NOT be all NaN) ==="; cat ./zenodo_v3_out_s0/cpdm_v3_faithfulness.csv
```
👉 If faithfulness rows show real numbers (grad deletion-AUC low, insertion-AUC high vs random) → patch good, continue.
   If all-NaN → you uploaded the old script; re-upload and rerun R0.

---

## STEP 2 — seeds 1..4 (one cell each; each ~70 min, each self-contained)
Run these one at a time. If Colab drops, just rerun the one that didn't finish — the others are safe.
```python
!python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz --out ./zenodo_v3_out_s1 --seeds 1 --epochs 60
```
```python
!python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz --out ./zenodo_v3_out_s2 --seeds 2 --epochs 60
```
```python
!python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz --out ./zenodo_v3_out_s3 --seeds 3 --epochs 60
```
```python
!python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz --out ./zenodo_v3_out_s4 --seeds 4 --epochs 60
```

Tip: to defend against idle-disconnects, keep the tab focused, or run the next cell in a fresh
Colab and re-upload the two files — output dirs are independent, so order/parallelism doesn't matter.

---

## STEP 3 — download the 5 seed folders and hand them back
### Cell D0 — zip + download
```python
!zip -qr zenodo_v3_seeds.zip zenodo_v3_out_s0 zenodo_v3_out_s1 zenodo_v3_out_s2 zenodo_v3_out_s3 zenodo_v3_out_s4
from google.colab import files
files.download('zenodo_v3_seeds.zip')
```
Then drop `zenodo_v3_seeds.zip` into this project folder (`ML PBL`). Each folder only needs its
`cpdm_v3_folds.csv` (+ `cpdm_v3_faithfulness.csv`) for the merge; the rest is nice-to-have.

---

## STEP 4 — merge locally (I run this in the sandbox — no GPU)
```
unzip zenodo_v3_seeds.zip          # into ML PBL/
python merge_zenodo_seeds.py --glob "zenodo_v3_out_s*" --out zenodo_v3_merged
```
Produces `zenodo_v3_merged/`: `cpdm_v3_folds.csv` (all 5 seeds), `cpdm_v3_summary.csv`
(5-seed bootstrap CIs), `cpdm_v3_paired.csv` (Wilcoxon vs A1 KAN-GRU), stacked
`cpdm_v3_faithfulness.csv`, `cpdm_v3_manifest_merged.json`. `merge_zenodo_seeds.py` is
already written, torch-free, and validated. (Sandbox needs `pip install scipy --break-system-packages`
once, for the Wilcoxon p-values.)

---

## Reading the results (what the memory must prove — NOT raw AUC)
Positive prevalence ~80% → PR-AUC saturates; ROC dropped 0.90→0.83 at 60 epochs on seed 0
(possible LOSO overfit/overconfidence). Judge the Hopfield memory on its TARGET axes:
personalization, **calibration (ECE/Brier)**, **abstention (cov_acc80)**, **sensor-dropout robustness
(pr_drop_*)**, and **faithfulness** — vs the A1 KAN-GRU control, with the paired Wilcoxon.
Then the real test: **WESAD→exercise transfer** (train on WESAD npz, test on this dataset).

## Optional ablation to note (do NOT change the main run)
Seed 0 showed 60 epochs generalized WORSE than 2-epoch smoke. Consider a fewer-epochs /
early-stopping ablation as a protocol note after the main 5-seed run lands.
