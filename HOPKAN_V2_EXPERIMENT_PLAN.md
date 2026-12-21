# HopKAN v2 — Predeclared Improvement Experiment

Last updated: 2026-07-11

## Purpose

Improve the real-data *method* without rewriting the verified v1 benchmark. Version 1 remains frozen in `WESAD_RESULTS/`; all v2 results will be a new, separately reported experiment.

## Diagnosis from v1

1. Cross-subject cold-start generalisation is weak: pooled one-class normal data contains major person-to-person physiological variation.
2. The original wrist feature set is shallow (mean, standard deviation, slope only) and does not capture pulse timing/variability or EDA phasic activity.
3. Corruption-based beta selection saturated at beta=32 in 14/15 HopKAN LOSO folds, making it an unreliable calibration mechanism.

## Locked v2 feature set

All features are calculated from raw wearable streams in 60-second windows with 10-second stride; no label-derived feature is allowed.

- **BVP / PPG:** mean, standard deviation, slope, range, detected pulse count, estimated heart rate, mean inter-beat interval, SDNN, RMSSD, pulse-amplitude statistics, and a pulse-quality indicator.
- **EDA:** raw statistics, slow tonic component statistics, phasic component statistics, response count, response amplitude, and phasic area.
- **Skin temperature:** mean, standard deviation, slope, and net 60-second change.
- **Acceleration magnitude:** mean, standard deviation, slope, range, and high-motion proportion.

## Predeclared v2 comparison

Run all variants on identical v2 features, preprocessing, subject splits, and model-selection rules.

| ID | Variant | Question answered |
|---|---|---|
| V2-A | Isolation Forest | Strong conventional baseline on the upgraded features |
| V2-B | One-Class SVM | Strong conventional baseline on the upgraded features |
| V2-C | HopKAN stored-pattern memory | Does better physiology representation help the current method? |
| V2-D | HopKAN learned-slot memory | Does an alternative Hopfield memory help? |
| V2-E | MLP + stored-pattern memory | Does KAN itself add value over a matched encoder? |

## Protocols (must never be mixed)

1. **Cold-start LOSO:** train only on baseline windows from 14 subjects; test on the unseen subject. No held-out subject labels, windows, or tuning decisions may influence training.
2. **Personalized baseline:** train/calibrate only on an initial baseline period of the same user; test on later baseline and stress windows. This is deployment-style feasibility, not cold-start performance.

## Calibration rule to test

Do not silently tune beta to the held-out test subject. Compare only train-derived choices:

- fixed beta values {0.5, 1, 2, 4, 8}; choose one using nested *training-subject* validation, or
- normal-score threshold calibration without beta search.

Record the selected value per fold and report its distribution.

## Success criteria

- First goal: outperform v1 HopKAN's cold-start PR-AUC 0.551 ± 0.246 **without reducing protocol strictness**.
- Stronger goal: match or exceed the best conventional baseline on the same v2 features.
- If no variant exceeds the baselines, report the negative finding and retain the best v2 method only as an interpretable prototype.

## Reporting guardrails

- WESAD is a stress/anomaly proxy, not heat-stroke data.
- Do not select a winning architecture on held-out subject labels.
- Report cold-start and personalized results separately.
- Do not make clinical, diagnostic, or prospective lead-time claims from these data.
