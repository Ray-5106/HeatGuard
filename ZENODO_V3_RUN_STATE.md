# Zenodo v3 Run — Live State

_Last updated: 2026-08-01. Paste this file into a new chat to resume._

## >>> TRANSFER TEST UNBLOCKED (2026-08-01) <<<
- Rebuilt the missing WESAD len-6 npz **locally** — no Colab/lab needed. `wesad_v2_features.csv`
  was already on disk with the exact 25-feature column order, and `build_sequences()` is pure
  numpy/pandas. New script: **`rebuild_wesad_npz.py`**.
- Produced **`wesad_v2_causal_sequences_len6.npz`**: `X_seq (2605,6,25) f32`, `y` `{1:1686, 2:919}`,
  15 LOSO subjects, 0 NaNs. Keys/dtypes verified to match the Zenodo npz → transfer loader OK.
- **ACTION FOR RAY (needs GPU):** upload `cpdm_hopkan_v3.py`, `cpdm_transfer.py`,
  `wesad_v2_causal_sequences_len6.npz`, `zenodo_v2_causal_sequences_len6.npz` to Colab/lab and run:
  `python cpdm_transfer.py --source_npz wesad_v2_causal_sequences_len6.npz --target_npz zenodo_v2_causal_sequences_len6.npz --out ./transfer_out --seeds 0 1 2 3 4 --epochs 60`
  Then drop `transfer_out/` back into `ML PBL/` → merge + analyze here.
- Parallel task with no GPU dependency: write the Zenodo B6 headline into the paper draft.

## >>> ZENODO RUN CLOSED — ANALYSIS COMPLETE (2026-07-18) <<<
- Ray re-uploaded `zenodo_v3_out_s1..s4.zip`; verified against disk — **already merged + analyzed on 2026-07-15, nothing to redo.**
- On-disk confirmed: `zenodo_v3_merged/` (864 fold rows = 4 seeds × 24 LOSO subj × 9 models),
  summary/paired/faithfulness CSVs, and `zenodo_v3_figs/` (6 figs + RESULTS_NARRATIVE.md). All consistent.
- **Headline holds: B6_full = only significant win vs A1 control (cov@80 Δ=+0.0082, p=0.0115).**
  B1_globalonly significantly worse across the board. No AUC regret. Faithfulness fixes held on all 4 seeds.
- **Zenodo experiment phase = DONE.** Two open items remain, neither started:
  1. Write B6 headline + paired table + figs into PAPER_DRAFT.md / CPDM_HopKAN_Paper_Draft_v0.2.docx.
  2. WESAD→Zenodo transfer test — BLOCKED: WESAD len-6 npz not on disk (needs Colab/lab rebuild).


## >>> SEEDS 1–4 MERGED — RESULTS FINAL (2026-07-15, latest) <<<
- **4 seeds in and merged.** Ray handed back `zenodo_v3_out_s1..s4.zip` (each = full 9-model roster,
  60 epochs, device=cuda, ~68–72 min each, X=(9295,6,25), onboard=30, embargo=5). Seed 0 NOT on disk
  (it was the earlier exploratory run, never saved back) → **final basis = 4 seeds × 24 valid LOSO subjects = 864 fold rows.**
- Merged with `merge_zenodo_seeds.py --glob "zenodo_v3_out_s*" --out zenodo_v3_merged` →
  `zenodo_v3_merged/` (summary, folds, paired Wilcoxon, faithfulness). Figures + narrative in
  `zenodo_v3_figs/` (analyze_v3_results.py). scipy+matplotlib installed in sandbox.
- **HEADLINE (paired Wilcoxon vs A1 KAN-GRU control, n=24 subj):**
  - **B6_full is the ONLY significant win: coverage@80%-acc Δ=+0.0082, p=0.0115 ✓** (best cov 0.9344 vs A1 0.9262).
    Full associative memory → best selective-prediction / abstention. C3 abstention claim SUPPORTED.
  - Calibration parity, not win: B6 ECE 0.1154 ties A1/A2 for best; ECE/Brier deltas ns (C2 "not yet").
  - **No AUC regret (C6 OK):** all models PR≈0.965–0.970, ROC≈0.81–0.85 (Zenodo NOT saturated → fair test).
- **IMPORTANT REVERSAL of the seed-0 hunch:** the LEAN variants do NOT hold up on 4 seeds.
  - **B1_globalonly is SIGNIFICANTLY WORSE than control on everything:** ROC −0.017 (p=0.0065),
    PR −0.003 (p=0.037), ECE +0.009 worse (p=0.025), Brier +0.009 worse (p=0.0065), cov −0.009 (p=0.039).
  - B3/B5 significantly worse on Brier (p=0.043 / 0.049). B4_dual_gated = neutral (nothing significant).
  - → Seed-0's "B4/B1 beat B6 on calibration" was noise. **New headline model = B6_full (memory helps abstention).**
- **Faithfulness (both bug-fixes held across all 4 seeds, non-NaN):** grad×input deletion-AUC 0.294 vs
  random 0.592 (lower=better ✓), insertion-AUC 0.848 vs random 0.584 (higher=better ✓). Attributions faithful.
- **Sensor-dropout:** EDA removal hurts PR most (~0.04–0.05 drop) across all models; TEMP≈0 (redundant). Consistent.
- **NEXT:** (1) write these into PAPER_DRAFT / results section with B6 as headline; (2) still-pending
  WESAD→Zenodo transfer test (`cpdm_transfer.py`) needs the WESAD len-6 npz (rebuild via
  build_features_and_sequences.py) — that's the remaining experiment.

## >>> TRANSFER TEST CODE READY (2026-07-15) <<<
- `cpdm_transfer.py` written + validated (syntax OK; data-split checked on real Zenodo npz →
  24/33 target subjects give valid 2-class test sets). Reuses engine train/onboard/score verbatim.
- Trains each model on FULL WESAD (source), tests on Zenodo (target) with per-wearer onboarding.
  Outputs transfer_summary.csv + transfer_paired.csv (Wilcoxon vs A1). No target labels used → no leakage.
- **DEPENDENCY: needs the WESAD len-6 npz** (`--source_npz`) — that file was on Colab, NOT in this
  folder (only the Zenodo npz is here). Keep/re-download it (rebuild via build_features_and_sequences.py).
- RUN (Colab, upload cpdm_hopkan_v3.py + cpdm_transfer.py + both npz):
  `python cpdm_transfer.py --source_npz WESAD.npz --target_npz zenodo_v2_causal_sequences_len6.npz --out ./transfer_out --seeds 0 1 2 3 4 --epochs 60`

## >>> SEED-0 ZENODO RESULT IN (2026-07-15) — ENCOURAGING <<<
- Patched script ran clean on GPU (device=cuda, 4110s ≈ 68 min). **Faithfulness NON-NaN** (both bugs fixed confirmed).
- **Zenodo is NOT saturated (ROC ~0.80–0.85) → headroom exists (unlike WESAD).** Models separate.
- **Memory wins its target axes vs A1 KAN-GRU control (seed 0):**
  A1: ROC 0.812 / ECE 0.124 / cov@80 0.919.
  B1 global-only: ECE **0.107** (−0.017), cov 0.929. B4 dual-gated: cov **0.931** (+0.011), ECE 0.116.
  B5: ECE 0.114, cov 0.925. → calibration + abstention improve over control.
- **Leaner variants (B4/B1/B5) beat B6 full** on calibration (B6 ECE 0.128, worst-ish) — matches the WESAD watch-flag.
  Likely HEADLINE MODEL = B4 dual-gated or B1 global-only, NOT B6.
- PR ~0.965–0.972 (saturated, ~80% prevalence — not the headline). A2 flat-MLP has top ROC 0.846 (watch).
- **CAVEAT: seed 0 only → directional, not significant. Need 5 seeds + paired Wilcoxon to confirm.**
- **NEXT: run seeds 1–4 (Step 2 cells, ~68 min each) → hand back 5 folders → merge + paired tests.**

## >>> RESUME HERE (2026-07-15, latest) <<<
- **PLAN CHANGE: run on the LAB machine (Windows + RTX) tomorrow, not laptop/Colab.**
  Guide written: `LAB_MACHINE_RUN_GUIDE.docx` — remote access (Chrome Remote Desktop OR SSH+Tailscale),
  env setup (venv + torch cu126), smoke, detached 5-seed run (run_all.ps1), monitor, merge, wipe.
- **2nd bug found + FIXED (canonical `cpdm_hopkan_v3.py`): `np.trapz` removed in numpy 2.x** —
  line ~470 now `np.trapezoid if hasattr(np,"trapezoid") else np.trapz`. Would crash ANY fresh-numpy run.
- Local laptop test result: RTX 4050 did 2-epoch smoke in **801 s vs T4 375 s → laptop ~2× SLOWER**
  (tiny model, per-fold overhead dominates). CUDA path + logit-space faithfulness fix both VERIFIED working
  (faithfulness non-NaN: grad del-AUC ~0.03–0.3, ins ~0.95 vs random ~0.5–0.7).
- Local venv on laptop was DELETED (freed 4.33 GB) — nothing left on laptop.
- **ACTION FOR RAY:** follow `LAB_MACHINE_RUN_GUIDE.docx` on the lab PC → get `zenodo_v3_results.zip`
  back into `ML PBL/` → I unzip + merge (or merge on lab PC) + analyze.

## >>> (earlier 2026-07-15) <<<
- Patched `cpdm_hopkan_v3.py` (logit-space faithfulness fix) is confirmed on local disk.
- Features `zenodo_v2_causal_sequences_len6.npz` (9295,6,25 / 33 LOSO subj) + `zenodo_v2_features.csv` on disk.
- **Paste-ready run doc written:** `COLAB_ZENODO_RUN.md` — upload 2 files, run seeds 0..4 into
  separate dirs (`zenodo_v3_out_s0.._s4`), zip+download, hand back.
- **Merge tool written + validated (torch-free):** `merge_zenodo_seeds.py`
  `python merge_zenodo_seeds.py --glob "zenodo_v3_out_s*" --out zenodo_v3_merged`
  (sandbox needs `pip install scipy --break-system-packages` once for Wilcoxon p-values).
- **ACTION FOR RAY:** run the Colab cells in `COLAB_ZENODO_RUN.md`, then drop `zenodo_v3_seeds.zip`
  into `ML PBL/` — I'll unzip + merge + analyze.
- NOTE: root `cpdm_v3_folds.csv`/`cpdm_v3_summary.csv` are the COMPLETED **WESAD** results (15 subj,
  ROC~0.99), not Zenodo. Don't confuse them with the pending Zenodo merge output.

## Goal
Give the Modern Hopfield associative memory a FAIR test on a heterogeneous strain-gradient
dataset (Zenodo 13993658 — Empatica E4, AEROBIC/ANAEROBIC). Same 25-feature / len-6 causal
pipeline as WESAD so results are comparable and WESAD→exercise transfer is possible later.

## Where we are NOW
1. **DONE — features + sequences built** (Colab). Outputs on disk:
   - `zenodo_v2_features.csv`
   - `zenodo_v2_causal_sequences_len6.npz`  ← inputs for the run
2. **DONE — npz verified** (sandbox, numpy only):
   - `X_seq (9295,6,25) float32`, `y (9295,) int64`, `subject (9295,) U4`
   - labels `{2:7450, 1:1845}` (~4:1 imbalance → favor PR-AUC / balanced metrics)
   - 33 LOSO subjects. Keys match `cpdm_hopkan_v3.py` exactly. No loader mismatch.
   - Kept 56 sessions, skipped 7 (splits/excluded/bad-tags: S11a/b, f07, S16a/b, f04-anaerobic, f07-anaerobic).
3. **DONE — smoke test (seed 0, 2 epochs, 374.9s on T4):** pipeline runs clean.
   - Faithfulness real: grad_x_input deletion-AUC ~0.06–0.4, insertion-AUC ~0.97 vs random ~0.6–0.7.
   - Abstention (cov_acc80): B6_full 0.917 leads (edges A1 0.910). ROC best A1 0.915 / B3 0.914 @2ep.
   - **PR-AUC ~0.98 is NOT the headline metric** (positive prevalence 80% → PR-AUC saturates).
     Report ROC-AUC, ECE/Brier, abstention, sensor-dropout, faithfulness.

### KNOWN RISK before full run
- Script writes ALL outputs only at the very end (cpdm_hopkan_v3.py ~line 585). No checkpoints.
  A Colab disconnect mid-run = total loss. No early stopping (batch=128, lr=2e-3, plain 60 epochs).
- Full runtime NOT reliably extrapolatable from 2-epoch smoke (somewhere ~0.5h–16h).
- PLAN: run ONE full seed to its own dir to get true wall time + a saved result:
  `--out ./zenodo_v3_out_s0 --seeds 0 --epochs 60`. Then decide monolithic vs seed-by-seed.
  Seed-by-seed → merge per-seed folds.csv with a pandas concat + re-aggregate (no torch; can run in sandbox).

4. **DONE — seed 0 full run (60 epochs, 4208.8s ≈ 70 min, T4) → ./zenodo_v3_out_s0**
   - Main metrics VALID and saved. B6_full leads abstention cov_acc80=0.9352, PR tied-best 0.9713,
     ROC 0.8482 (2nd behind A0_GRU 0.8545), ECE 0.1193 (mid).
   - ⚠️ ROC dropped vs 2-epoch smoke (~0.90 → ~0.83): more epochs → worse LOSO generalization +
     overconfidence/saturation. Possible overfit to source subjects. Consider early stopping / fewer
     epochs as an ablation (protocol note — NOT changed yet).
   - **BUG FOUND + FIXED: faithfulness all-NaN.** Cause: sigmoid saturation — at 60 epochs confident
     cases sit at p=1.0 even at the mean baseline → d=orig-baseline≈0 → NaN guard fired for every seq.
     FIX (applied to cpdm_hopkan_v3.py score_states, ~line 427): measure deletion/insertion curves in
     LOGIT space (removed sigmoid). Logits unbounded → d well-defined → grad-vs-random separation back.
     Same normalized [0,1] metric; more standard. Local file patched — RE-UPLOAD to Colab before rerun.

### RUN PLAN (seed-by-seed, ~70 min each, survives disconnects)
- Re-upload patched cpdm_hopkan_v3.py.
- Re-run seed 0 (patched) → ./zenodo_v3_out_s0 : verifies faithfulness now non-NaN + gives seed-0 faith.
- Then seeds 1..4 each into own dir: ./zenodo_v3_out_s1 ... _s4  (`--seeds N --epochs 60`).
- MERGE: concat the 5 per-seed cpdm_v3_folds.csv, then re-run summarize()/paired for true 5-seed CIs.
  (pandas only, no torch — can run in Anthropic sandbox once the 5 folds.csv are handed over.)

5. **NEXT — training (Colab T4 GPU):**
   ```
   !python cpdm_hopkan_v3.py --npz zenodo_v2_causal_sequences_len6.npz \
       --out ./zenodo_v3_out --seeds 0 1 2 3 4 --epochs 60
   ```
   Grid: 9 models (A0–A2, B1–B6) × 5 seeds × 33 LOSO folds × 60 epochs. GPU auto-detected.

## Expected outputs (in ./zenodo_v3_out)
- `cpdm_v3_folds.csv`      — per (model, seed, subject): C1–C6 metrics
- `cpdm_v3_summary.csv`    — per model: mean±SD + 95% bootstrap CI
- `cpdm_v3_paired.csv`     — paired per-subject deltas + tests vs KAN-GRU control (A1)
- `cpdm_v3_faithfulness.csv` — deletion/insertion AUC vs random
- `cpdm_v3_manifest.json`  — exact config/seeds/provenance

## NEXT (when the run finishes)
1. Paste back `cpdm_v3_summary.csv` + `cpdm_v3_paired.csv` (and faithfulness).
2. Analyze: does the Hopfield memory win on its target axes (personalization,
   calibration, abstention, sensor-dropout robustness, faithfulness) — NOT raw AUC.
3. Then run WESAD→exercise TRANSFER (train on WESAD npz, test on this dataset) =
   the distribution-shift test where the memory should earn its keep.
4. Use `analyze_v3_results.py` for figures.

## Notes / constraints
- This Anthropic sandbox has NO torch and NO GPU (2-core CPU, 45s cmd limit) — training
  runs on Colab, not here. Sandbox is only for numpy-level verification + file/plot work.
- Imbalance is real; keep reporting PR-AUC and balanced metrics.
