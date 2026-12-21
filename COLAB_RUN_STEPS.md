# CPDM-HopKAN V3 — Colab run, from scratch (copy-paste cells)

Last updated: 2026-07-12. Goal: regenerate the 25-feature V2 table + causal `.npz` from raw WESAD,
smoke-test the engine on GPU, run the full 9-model x 5-seed grid, and export
`cpdm_v3_summary.csv` + `cpdm_v3_paired.csv`. Two STOP-AND-PASTE checkpoints so we catch problems
before the long run.

Why we're doing this: the `.npz`/feature CSV were lost with an old Colab runtime; they are NOT on
disk. Cell 5 downloads them so this never blocks us again.

Before Cell 1: **Runtime -> Change runtime type -> T4 GPU -> Save.**

---

## Cell 1 — deps  (~1 min)
```python
!pip -q install neurokit2==0.2.13 kagglehub
import torch; print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```
Expect `CUDA: True Tesla T4` (or similar). If False, fix the runtime to GPU before continuing.

## Cell 2 — download WESAD  (~1-2 min, ~2.4 GB)
```python
import kagglehub, glob, os
path = kagglehub.dataset_download("orvile/wesad-wearable-stress-affect-detection-dataset")
print("dataset root:", path)
pkls = sorted(glob.glob(os.path.join(path, "**", "S*.pkl"), recursive=True))
print("subject pickles found:", len(pkls))
for p in pkls: print("  ", p)
```
Expect **15** pickles (S2–S17, no S1/S12).

## Cell 3 — upload the 3 scripts
Run this, then pick `build_features_and_sequences.py`, `cpdm_hopkan_v3.py`,
`verify_feature_groups.py` from your `ML PBL` folder.
```python
from google.colab import files
up = files.upload()
print("uploaded:", list(up.keys()))
```

## Cell 4 — build features + causal sequences  (~16 min)  ⛔ CHECKPOINT
```python
import build_features_and_sequences as B, pandas as pd, numpy as np
rows = []
for p in pkls:
    print("WESAD", p); rows += B.load_wesad_pkl(p)
df = pd.DataFrame(rows, columns=["subject", "start", "label"] + B.FEAT_ORDER)
df.to_csv("wesad_v2_features.csv", index=False)
X, y, s = B.build_sequences(df)
np.savez("wesad_v2_causal_sequences_len6.npz", X_seq=X, y=y, subject=s)
print("\nwindows:", len(df), "| sequences:", X.shape,
      "| labels:", dict(zip(*np.unique(y, return_counts=True))))
print("missing feature values:", int(df[B.FEAT_ORDER].isna().sum().sum()))
print(df.groupby(["subject", "label"]).size())
```
**Expect ~2,755 windows, X_seq ≈ (2605, 6, 25), labels {1: ~1686, 2: ~919}, missing = 0.**
👉 **Paste this cell's output to me before continuing** — it confirms the data matches the frozen V2
numbers. If windows/sequences/missing look off, stop.

## Cell 5 — FREEZE data to disk (do this now, not later)
```python
from google.colab import files
files.download("wesad_v2_causal_sequences_len6.npz")
files.download("wesad_v2_features.csv")
```
Move both downloaded files into `C:\Users\rayha\OneDrive\Documents\Claude\Projects\ML PBL\`.
That permanently fixes the missing-data blocker (you'll be able to run on your RTX 4050 too).

## Cell 6 — engine smoke test  (~1 min)  ⛔ CHECKPOINT
```python
!python cpdm_hopkan_v3.py --smoke --out ./smoke_out
```
First log line should read `[device=cuda]`. It runs the whole pipeline on tiny synthetic tensors.
👉 If it errors, paste the full traceback. If it says `cpu`, your runtime lost the GPU.

## Cell 7 (optional but smart) — quick 3-seed look  (~15-25 min)
Validates the real run end-to-end and gives an early read before the full grid.
```python
!python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out ./cpdm_v3_quick \
  --seeds 0 1 2 --epochs 40 --rows A1_KANGRU B1_globalonly B2_personalonly B4_dual_gated B6_full
```

## Cell 8 — FULL grid  (9 models x 5 seeds x 15 subjects; ~1-3 h on T4)
```python
!python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out ./cpdm_v3_out \
  --seeds 0 1 2 3 4 --epochs 60
```
Writes into `./cpdm_v3_out/`: `cpdm_v3_folds.csv`, `cpdm_v3_summary.csv`, `cpdm_v3_paired.csv`,
`cpdm_v3_faithfulness.csv`, `cpdm_v3_predictions.csv`.
Tip: keep the tab active; free Colab can disconnect on idle. If it disconnects mid-run, rerun Cell 8
(data is already frozen from Cell 5, so just re-upload scripts + npz if the runtime reset).

## Cell 9 — verify feature groups + export everything
```python
!python verify_feature_groups.py --features wesad_v2_features.csv
from google.colab import files
for f in ["cpdm_v3_summary.csv","cpdm_v3_paired.csv","cpdm_v3_folds.csv",
          "cpdm_v3_faithfulness.csv","cpdm_v3_predictions.csv"]:
    files.download(f"cpdm_v3_out/{f}")
```
Expect the verifier to end with "Contiguous groups: the defaults in cpdm_hopkan_v3.py are safe."

---

## Paste back to me
1. Cell 4 output (data checkpoint).
2. Cell 6 output (smoke — just that it printed `[device=cuda]` and finished).
3. Contents of `cpdm_v3_summary.csv` and `cpdm_v3_paired.csv`.
4. `verify_feature_groups.py` output.
5. Your chosen new system name (method stays CPDM-HopKAN).

Then I fill the paper's Results tables, run the C1–C6 claim check, and we decide whether the Hopfield
memory earned its place.
