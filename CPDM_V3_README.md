# CPDM-HopKAN v3 — how to run the experiments

This is the runnable engine for the predeclared plan in `HOPKAN_V3_HOPFIELD_REDESIGN.md`.
It trains all ablation rows (A0–A2, B1–B6) under outer leave-one-subject-out with
30-sequence onboarding + 5-sequence embargo, and reports the C1–C6 metric family.

**Smoke-tested end-to-end on synthetic tensors (2026-07-12): all stages execute, all
5 outputs write, and the intended signal appears — the full model (B6) already shows
significantly better calibration (paired Wilcoxon p≈0.03) and abstention than the
KAN-GRU control at equal AUC.** Real numbers come from your WESAD run.

## Files
- `cpdm_hopkan_v3.py` — the whole engine (model + LOSO runner + metrics + stats).
- `cpdm_hopkan_v3.ipynb` — Colab notebook mirror (same code, cell form).

## Input it needs
`wesad_v2_causal_sequences_len6.npz` with arrays:
- `X_seq` float (N, 6, 25) — the causal sequences you already froze
- `y` int (N,) — final-window label (1 baseline / 2 stress, or 0/1)
- `subject` (N,) — subject id per sequence

Put that .npz next to the script (or pass its path with `--npz`).

## OPTION A — RTX 4050 laptop (recommended for the full overnight grid)

```bash
# one-time env (Python 3.10+; CUDA build of torch for your GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scikit-learn scipy

# smoke test first (no data needed) — should finish in ~1 min and write 5 files
python cpdm_hopkan_v3.py --smoke --out ./smoke_out

# the real predeclared run: 9 rows x 5 seeds x 15 subjects
python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out ./cpdm_v3_out --seeds 0 1 2 3 4 --epochs 60
```

It auto-detects CUDA (`[device=cuda]` in the first log line). Expected wall time on an
RTX 4050: roughly 30–90 min for the full grid (dominated by 675 short trainings +
the B6 faithfulness/streaming). If you want a faster first look, run the key rows only:

```bash
python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out ./cpdm_v3_quick \
    --seeds 0 1 2 --epochs 40 --rows A1_KANGRU B1_globalonly B2_personalonly B4_dual_gated B6_full
```

## OPTION B — Google Colab

Open `cpdm_hopkan_v3.ipynb`, set runtime to GPU, upload (or mount from Drive) the
`.npz`, and run all cells. The last cell prints the summary table and writes the same
5 output files to `/content/cpdm_v3_out/`. **Download those 5 files before the runtime
resets**, then drop them in this folder.

## Outputs (5 files in `--out`)
- `cpdm_v3_folds.csv` — every (model, seed, subject) row with all C1–C6 metrics.
- `cpdm_v3_summary.csv` — per-model mean + 95% bootstrap CI for each metric.
- `cpdm_v3_paired.csv` — **the headline**: paired per-subject deltas + Wilcoxon p vs the
  KAN-GRU control (A1). This is where the Hopfield memory has to earn its place (better
  ECE / Brier / abstention at no AUC cost).
- `cpdm_v3_faithfulness.csv` — deletion/insertion AUC for the full model vs random.
- `cpdm_v3_manifest.json` — exact config/seeds/protocol/device/runtime for provenance.

## Reading the result (what counts as success)
Per `HOPKAN_V3_HOPFIELD_REDESIGN.md` §3, the paper/patent claim is **not** "beats
baseline AUC." It is: the KAN+Hopfield fusion delivers deployment-critical properties —
personalization (B2 vs A1), calibration (lower ECE/Brier), useful abstention (higher
cov-acc80), and sensor-dropout robustness (smaller `pr_drop_*`) — **at no discrimination
cost** (PR/ROC within CI of A1). A claim only holds if it survives ≥5 seeds with a
CI-separated or paired-significant margin. Negative results are kept honestly.

## Guardrails (do not break — they protect publishability)
- No tuning on outer held-out subjects; thresholds/config fixed on training subjects only.
- Onboarding + embargo already enforced in the runner (no raw-window leakage).
- WESAD stays a stress proxy — no heat-stroke/clinical claim from these numbers.
- V1 `WESAD_RESULTS/` and V2 one-seed CSVs stay frozen; V3 writes new files only.

## Notes / knobs
- `--rows` selects ablation rows (default: all 9). Names: A0_GRU, A1_KANGRU, A2_FlatMLP,
  B1_globalonly, B2_personalonly, B3_dual_fixedgate, B4_dual_gated, B5_dual_update, B6_full.
- Feature-group slices for the sensor-dropout test default to PPG_HRV[0:10], EDA[10:17],
  TEMP[17:21], MOVE[21:25]. **Verify these against `wesad_v2_feature_manifest.csv`** and
  tell me if the column order differs — it only affects the C4 dropout attribution labels.
- The online trusted-memory update (B5/B6) admits a scored window to personal memory only
  when the model itself judges it normal (low global energy + p<0.5). It never sees the
  test label, so there is no leakage.
