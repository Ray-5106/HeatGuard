# HeatGuard / HopKAN — WESAD Results and Reporting Rules

Last updated: 2026-07-11

## Dataset and task

WESAD was processed in Google Colab from raw wrist BVP (64 Hz), EDA and temperature (4 Hz), and accelerometer (32 Hz). Each 60-second window, advanced by 10 seconds, has mean, standard deviation, and slope features for BVP, EDA, temperature, and acceleration magnitude. Only WESAD baseline (label 1) and stress (label 2) windows were retained.

This is a **physiological stress/anomaly proxy**, not a heat-stroke dataset and not clinical validation.

The resulting data contains 2,755 windows from 15 people: 1,761 baseline and 994 stress.

## Protocol A — cross-subject cold start (primary generalisation test)

For each of 15 folds, models trained only on baseline windows from 14 participants. Both baseline and stress windows from the held-out participant were used only for testing. This avoids random-window leakage.

| Model | PR-AUC, mean ± SD | ROC-AUC, mean ± SD |
|---|---:|---:|
| Isolation Forest | 0.752 ± 0.181 | 0.835 ± 0.133 |
| One-Class SVM | 0.707 ± 0.211 | 0.724 ± 0.224 |
| HopKAN (KAN + stored normal-pattern Hopfield memory) | 0.551 ± 0.246 | 0.663 ± 0.234 |

**Interpretation:** HopKAN does not outperform the conventional baselines on this strict unseen-person test. Cross-person physiological shift is a present limitation. The beta calibration selected beta=32 in 14 of 15 folds, so that calibration method needs further study.

## Protocol B — personalized baseline (deployment-style feasibility test)

For each participant, models trained on the first 70% of that person’s baseline windows. Testing used the remaining baseline windows and all stress windows.

| Model | PR-AUC, mean ± SD | ROC-AUC, mean ± SD |
|---|---:|---:|
| One-Class SVM | 0.993 ± 0.020 | 0.990 ± 0.032 |
| Isolation Forest | 0.939 ± 0.070 | 0.911 ± 0.111 |
| HopKAN | 0.851 ± 0.147 | 0.814 ± 0.190 |

**Interpretation:** personal calibration improves all methods, including HopKAN, but HopKAN still trails the baselines. WESAD’s experimental conditions are time-separated blocks, so these values can include time/context effects. They are feasibility results only, not prospective medical-device accuracy or early-warning lead time.

## Claims that are allowed

- "We implemented and evaluated HopKAN on a real wearable-physiology stress proxy dataset using a subject-held-out one-class protocol."
- "The current HopKAN prototype showed lower cross-subject performance than Isolation Forest and One-Class SVM, identifying cross-person generalisation as the key limitation."
- "Personalized normal-baseline calibration improved performance, but the baselines remained stronger in this implementation."
- "HeatGuard remains an early-warning screening research prototype, not a diagnosis or medical device."

## Claims that are not allowed

- "HopKAN beats the baselines on real data."
- "WESAD validates heat-stroke detection or early-warning lead time."
- Any clinical accuracy, safety, or diagnostic claim.

## Required artefacts to preserve from Colab

- `/content/wesad_wrist_windows.csv`
- `/content/wesad_loso_baselines.csv`
- `/content/wesad_loso_hopkan.csv`
- `/content/wesad_personalized_results.csv`

Download these files before the Colab runtime resets, then add them to this project folder.
