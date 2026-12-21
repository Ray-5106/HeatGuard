# HeatGuard / HopKAN — PHASED EXECUTION PLAN & LIVE PROGRESS

> Single source of truth for this push. Paste into a new chat to continue losslessly.
> Started 2026-07-11. Newest status at top of each phase.

> **V2 upgrade started 2026-07-11:** V1 evidence remains frozen and verified. The active roadmap is `HOPKAN_V2_MASTER_PLAN.md`; first task is raw-signal wrist feature engineering before any model retuning.

## Sandbox constraint (important)
The working sandbox can only reach **pypi + github**. PhysioNet / Zenodo / HuggingFace / WESAD hosts are **firewalled**. So real-data **download+run** cannot happen in-session — it is delivered as a **Colab-ready runner** the user executes. Everything else runs live here.

## The plan (user asked: all phases in order, ASAP)

| Phase | Goal | Executable here? | Status |
|---|---|---|---|
| 0 | Env setup + this tracker | yes | ✅ done |
| 2 | Multi-seed runs + ablation table | yes (synthetic) | ✅ done |
| 3 | Faithfulness (deletion/insertion curves) | yes (synthetic) | ✅ done |
| 1 | Real data (WESAD) Colab-ready runner | yes (executed in Colab) | ✅ done |
| 4 | Update IEEE abstract results sentence | yes | ✅ assessed — no superiority claim added |
| V | Verification pass | yes | ✅ done |

*(Order: 2 → 3 → 1 → 4 because 2/3 are executable and feed the abstract; 1 is code-delivery.)*

---

## PHASE 0 — Setup ✅
- Installed jax 0.6.2 + sklearn in sandbox.
- Confirmed network allowlist = pypi + github only.
- Created this file.

## PHASE 2 — Ablation table ✅
Plan: ablation harness derived from `HeatGuard_hopkan.py`. Variants:
full HopKAN · KAN-only (no Hopfield) · Hopfield-only (MLP→no spline) · MLP-encoder · learned-slot memory · stored-pattern memory (current). Multi-seed (≥5) → mean±std PR-AUC / ROC-AUC / lead-time.
**Completed 2026-07-11:** `HeatGuard_hopkan_ablation.py` was run over five independently noised synthetic exposure sessions (seeds 11, 23, 37, 53, 71). Outputs are `HeatGuard_ablation_raw.csv`, `HeatGuard_ablation_summary.csv`, and `HeatGuard_ablation_pr_auc.png`.

| Variant | PR-AUC (mean ± SD) | ROC-AUC (mean ± SD) | Lead time (mean min) |
|---|---:|---:|---:|
| HopKAN, stored normal patterns | 0.360 ± 0.259 | 0.891 ± 0.132 | 18.15 |
| HopKAN, learned slots | 0.452 ± 0.328 | 0.936 ± 0.055 | 20.81 |
| KAN + normal centroid | 0.107 ± 0.054 | 0.687 ± 0.176 | 17.33 |
| MLP + stored normal patterns | 0.179 ± 0.193 | 0.561 ± 0.401 | 22.63 |
| MLP + normal centroid | 0.049 ± 0.015 | 0.360 ± 0.215 | no persistent alarm |

Interpretation: associative memory appears materially useful compared with centroid scoring, and the KAN-based variants are more stable than the MLP controls. This remains a synthetic feasibility result, has high variability in PR-AUC, and must not be presented as clinical evidence. The learned-slot variant outperformed stored-pattern memory in this run, so the prior single-seed claim that learned slots fail is no longer supportable.

## PHASE 3 — Faithfulness ✅
Plan: deletion & insertion curves on the grad×input attribution vs random-order baseline; report deletion-AUC (lower better) and insertion-AUC (higher better).
**Completed 2026-07-11:** Added a deletion/insertion faithfulness audit to `HeatGuard_hopkan.py`. It evaluates the 12 highest-scoring synthetic danger windows, compares gradient×input ordering against 40 random orderings per window, and writes `HeatGuard_faithfulness_results.csv` plus `HeatGuard_faithfulness_curves.png`.

| Ordering | Deletion AUC (lower better) | Insertion AUC (higher better) |
|---|---:|---:|
| Gradient × input | 0.533 | 0.974 |
| Random feature order | 0.883 | 0.878 |

Interpretation: under this controlled synthetic perturbation test, the explanation ranking is meaningfully more faithful than random. It only validates explanation behaviour for this trained prototype and simulated features; it is not clinical validation.

## PHASE 1 — Real data (Colab) 🔄
Plan: `HeatGuard_real_wesad.ipynb` — downloads WESAD, maps chest/wrist signals to HR/EDA/skinT/ambT windows, PSI-style stress labels, runs HopKAN + baselines, same metrics.
**2026-07-11 active pass:** Preparing a runnable WESAD Colab notebook/runner. The user will run it in Colab because this workspace cannot download the dataset hosts.

**User-provided download route (2026-07-11):** use `kagglehub.dataset_download("orvile/wesad-wearable-stress-affect-detection-dataset")` inside Google Colab. First verify the returned directory contents; the loader will be matched to the actual Kaggle file structure rather than assumed.

**Dataset verified in Colab (2026-07-11):** the 2.43 GB Kaggle archive extracted successfully at `/root/.cache/kagglehub/datasets/orvile/wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/`, with `S2` through `S17` subject directories and raw `S*.pkl` recordings. Next: inspect the pickle keys/shapes on S2, then run the feature pipeline.

**S2 structure verified (2026-07-11):** signal and label pickle fields load correctly. Wrist BVP is 64 Hz, EDA/TEMP are 4 Hz, and ACC is 32 Hz; chest labels are 700 Hz. The next cell resamples these to 60-second, 10-second-stride wrist-only feature windows and retains only baseline (label 1) and stress (label 2). This is explicitly a physiological stress/anomaly proxy, not heat-stroke ground truth.

**S2 feature extraction verified (2026-07-11):** 176 clean wrist-only windows were created (115 baseline, 61 stress), with BVP/EDA/TEMP/ACC mean, standard deviation, and slope features. Next: repeat this feature extraction one subject at a time for every available `S*.pkl` file, persist the combined CSV, and then create a leakage-aware evaluation split.

**All-subject feature extraction verified (2026-07-11):** 2,755 windows from all 15 subjects were written to `/content/wesad_wrist_windows.csv`: 1,761 baseline and 994 stress. Every subject has both classes. Next: leave-one-subject-out, one-class evaluation—fit on baseline windows from 14 people only and test on the unseen person; no random window splitting.

**LOSO baseline evaluation complete (2026-07-11):** trained only on label-1 baseline windows from 14 subjects and tested on the remaining subject. Isolation Forest: PR-AUC 0.752 ± 0.181, ROC-AUC 0.835 ± 0.133. One-Class SVM: PR-AUC 0.707 ± 0.211, ROC-AUC 0.724 ± 0.224. Performance varies materially by subject (e.g., S2 Isolation Forest PR-AUC 0.378), which is expected and should be reported rather than hidden.

**LOSO HopKAN evaluation complete (2026-07-11):** under the identical no-leakage, cross-subject cold-start split, HopKAN (KAN + stored memory) achieved PR-AUC **0.551 ± 0.246** and ROC-AUC **0.663 ± 0.234**, below Isolation Forest and One-Class SVM. This is an important negative result: the present HopKAN implementation does not generalise across unseen people as well as the conventional baselines. Most folds selected β=32 under corruption calibration, suggesting calibration should be re-examined. Do **not** claim real-data superiority. Next: evaluate a clearly labelled personalized-baseline protocol, which is a realistic wearable deployment setting but must be reported separately from cold-start LOSO.

**Personalized-baseline evaluation complete (2026-07-11):** train on the first 70% of each wearer’s baseline period and test on later baseline windows plus stress windows. HopKAN: PR-AUC **0.851 ± 0.147**, ROC-AUC **0.814 ± 0.190**; Isolation Forest: **0.939 ± 0.070**, **0.911 ± 0.111**; One-Class SVM: **0.993 ± 0.020**, **0.990 ± 0.032**. Personalization helps, but HopKAN remains below both baselines. WESAD’s conditions occur in time-separated blocks, so these figures are feasibility/proxy results, not prospective early-warning or clinical performance.

## PHASE 4 — Abstract update ✅
No numerical superiority sentence will be added to the IEEE abstract. The defensible wording remains: synthetic feasibility results are preliminary; real WESAD proxy evaluation has been completed but does not establish HopKAN superiority or heat-stroke performance.

## PHASE V — Verification ✅
- The four Colab outputs were downloaded, imported into `WESAD_RESULTS/`, and checked against the recorded result tables:
  - `wesad_wrist_windows.csv` — 2,755 extracted windows
  - `wesad_loso_baselines.csv` — 30 LOSO baseline fold results
  - `wesad_loso_hopkan.csv` — 15 LOSO HopKAN fold results
  - `wesad_personalized_results.csv` — 45 personalized fold results
- The raw values reproduce all reported mean ± SD summaries in `WESAD_RESULTS_INTERPRETATION.md`.
- Claim audit completed: no public-facing document should claim real-data HopKAN superiority, heat-stroke detection, medical accuracy, or prospective lead time from WESAD.
