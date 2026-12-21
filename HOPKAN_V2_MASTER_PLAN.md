# HopKAN V2 — Research Upgrade Plan

Last updated: 2026-07-11

## Non-negotiable research rules

1. Preserve `WESAD_RESULTS/` as the frozen V1 benchmark. Never overwrite it.
2. Predeclare each V2 experiment before looking at a held-out subject's stress labels.
3. Apply every feature and preprocessing change to HopKAN **and** all baselines.
4. Report cold-start and personalized results separately. Neither WESAD protocol is a heat-stroke validation.
5. A model improvement only counts if it is repeated across seeds and evaluated on unseen people.

## Why V1 underperformed

- V1 used only mean, standard deviation, and slope of raw wrist BVP, EDA, temperature, and acceleration magnitude. It discarded much of the physiological signal structure.
- V1's stored-pattern memory pooled normal physiology from 14 people, so an unseen person's normal state can itself be out of distribution.
- The beta calibration selected 32 in 14/15 cold-start folds, a warning that corruption-based calibration is not informative enough for this setting.
- V1 turns 60-second windows into a flat vector and therefore does not explicitly model within-window or cross-window dynamics.

## Workstream A — Data and feature engine (first)

Build `wesad_v2_features` from the original wrist signals, with quality controls and a versioned feature manifest.

| Signal | V2 features |
|---|---|
| BVP / PPG | band-pass filtered waveform, peak count, HR, inter-beat intervals, HRV (RMSSD, SDNN), pulse-amplitude statistics, spectral energy, signal-quality flags |
| EDA | tonic/phasic decomposition, skin-conductance response count, amplitude, rise time, area-under-response, frequency-band energy |
| Skin temperature | level, rate of change, baseline-relative delta, rolling variance |
| Accelerometer | magnitude, activity energy, jerk, movement state; use it to flag motion-corrupted PPG/EDA windows |
| Context | time since personal calibration, ambient temperature/humidity when hardware data is available |

The primary V2 benchmark stays wrist-only to match the intended wearable. A separate chest-sensor analysis may be run only as an upper-bound ablation, never presented as deployable hardware performance.

**Active implementation status (2026-07-11):** NeuroKit2 0.2.13 is installed in the persistent Colab runtime. The S2 pilot produced 176 windows × 25 V2 features with zero feature missingness. The all-subject conversion produced 2,755 windows × 25 features, 15 subjects, and zero missingness; it is frozen as `/content/wesad_v2_wrist_features.csv` with `/content/wesad_v2_feature_manifest.csv`. NeuroKit's EDA warning is expected at 4 Hz (and a rare no-SCR window); it is not lost data. Next: nested LOSO baseline benchmark on this frozen table.

## Workstream B — HopKAN V2 architecture

1. **Personal baseline adapter:** subtract/divide by a train-only initial normal baseline before the encoder. This is allowed only in the personalized protocol.
2. **Prototype memory:** compare stored normal windows, k-means normal prototypes, learned slots, and hybrid subject-agnostic + personal memory.
3. **Temporal encoder:** feed a short sequence of adjacent 60-second feature windows into the encoder (causal, no future windows), instead of treating each window independently.
4. **Domain-robust representation:** train an identity-invariant normal encoder using subject IDs from training subjects only; assess with nested LOSO.
5. **Threshold/calibration:** replace synthetic-corruption beta tuning with a predeclared grid selected on inner held-out *training subjects*; use a normal-only conformal/quantile alarm threshold.
6. **Explanations:** retain gradient×input only after a V2 faithfulness test; add feature-group attribution and stability across adjacent windows.

**Current predeclared V2 run (2026-07-11):** V2 nested-LOSO baselines are complete: Isolation Forest PR-AUC 0.805 ± 0.210 / ROC-AUC 0.873 ± 0.140; One-Class SVM 0.788 ± 0.218 / 0.843 ± 0.159. The first HopKAN V2 comparison will use 25→32→16 KAN encoding, 64 learned training slots, beta fixed at 4.0 (not corruption tuned), and a 32-centroid prototype inference memory fitted only on training normal embeddings. It will report both stored-pattern and prototype-memory energy; neither outer held-out subject is used in any training/calibration decision.

**First V2 HopKAN ablation completed (2026-07-11):** stored memory improved versus V1 (PR-AUC 0.598 ± 0.209, ROC-AUC 0.759 ± 0.165) but still trails V2 baselines. Prototype memory was worse (0.518 ± 0.229 / 0.635 ± 0.225), so it is rejected. The next V3 work will not do further prototype tuning; it must address the actual limitation with causal temporal context and a clearly separated personal-calibration protocol.

### V3 decision gate

The flat cross-subject, one-class HopKAN design is now falsified as the leading WESAD method. Continue only with one of these explicit targets:

- **Pure one-class / deployment research:** causal temporal HopKAN plus onboarding normal calibration; compare fairly with one-class baselines. This protects the original anomaly-detection claim but may not outrank a tuned OCSVM on WESAD.
- **Best WESAD discrimination:** a supervised or semi-supervised temporal HopKAN with a label-trained discriminative auxiliary head. This can be a strong stress classifier, but it is no longer a pure one-class anomaly detector and must be described that way.

Do not mix the claims or select the target based on outer-test scores.

## Workstream C — Evaluation that reviewers will trust

### C1. Cold start (primary)
- Outer leave-one-subject-out split.
- Inner group split over the remaining training subjects for every hyperparameter decision.
- Train only on normal/baseline data for the one-class objective.
- Report PR-AUC, ROC-AUC, false alarms per normal hour, time-to-detection after stress onset, mean ± SD, 95% bootstrap CI, and per-subject values.

### C2. Personalized (secondary deployment study)
- Calibrate from a predeclared first normal period only.
- Test later normal periods and the stress period.
- Label this as a sequential lab-block feasibility protocol, not prospective clinical performance.

### C3. Ablation and robustness
- At least 5 random seeds for the chosen V2 architecture.
- Sensor dropout/noise ablations: remove EDA, BVP, temperature, and acceleration in turn.
- Memory ablations: no memory, learned memory, stored memory, prototypes, hybrid memory.
- Compare every final variant to tuned Isolation Forest, One-Class SVM, autoencoder, and a simple rule-based physiology score.

## Workstream D — Heat relevance and hardware

WESAD validates wearable physiological anomaly machinery only. It cannot establish heat-strain detection.

1. Identify and run a public heat-exposure dataset containing temperature, heart rate, and a defensible heat-strain target.
2. Build an ESP32 wearable logger for HR/PPG, EDA, skin temperature, ambient temperature/humidity, and motion.
3. Collect a small, ethics-approved non-clinical pilot with a safe protocol; use it only for feasibility/logging unless an approved heat-exposure protocol and appropriate oversight exist.
4. Demonstrate streaming inference latency, battery behaviour, sensor-dropout handling, and alert UX. Keep the device framed as a screening research prototype.

## Invention direction

`INVENTION_AND_PAPER_STRATEGY.md` defines the proposed CPDM-HopKAN direction: a causal temporal KAN encoder, global and personal Modern Hopfield memories, context-conditioned fusion, trusted-memory updates, uncertainty-aware abstention, and a separately declared risk forecast head. It is a research/invention hypothesis subject to formal prior-art and patent review—not a patentability conclusion.

**Temporal data completed (2026-07-11):** the causal V2 sequence set has 2,605 sequences of shape 6×25, with 1,686 baseline and 919 stress final-window labels, preserving all 15 subjects and resetting across data gaps. Next: implement CPDM-HopKAN under outer subject-held-out evaluation; onboard the personal memory only from a predeclared initial unlabeled segment and exclude that calibration segment from scoring.

**CPDM temporal benchmark (one seed):** CPDM-HopKAN achieved PR-AUC 0.995 ± 0.012 / ROC-AUC 0.994 ± 0.017 under outer LOSO, fixed 30-sequence onboarding, and 5-sequence overlap embargo. The matched temporal GRU achieved 0.982 ± 0.036 / 0.984 ± 0.030. Treat this as a promising one-seed stress-proxy result only. Required next checks: ablate KAN, global memory, personal memory, and gate; repeat five seeds; add a strong temporal tabular baseline; report CIs/paired tests; then evaluate on heat-relevant data.

**Ablation completed 2026-07-12:** KAN-GRU (no Hopfield) is the best current one-seed variant at PR-AUC 0.993 ± 0.016 / ROC-AUC 0.992 ± 0.023. Full CPDM-HopKAN is 0.991 ± 0.015 / 0.988 ± 0.021; global-memory-only HopKAN is 0.975 ± 0.052 / 0.986 ± 0.024; GRU is 0.985 ± 0.032 / 0.985 ± 0.033. This validates temporal KAN but not the present Hopfield-memory performance contribution. Next work: freeze/download outputs; five-seed statistics; stronger control; predeclared Hopfield redesign focused on adaptation, uncertainty, or robustness.

## Execution order

1. Implement and validate the V2 wrist feature engine on WESAD raw files.
2. Freeze a V2 feature CSV and rerun all baselines under nested LOSO.
3. Implement prototype/hybrid memory and correct calibration; run predeclared V2 ablations.
4. Add causal temporal HopKAN if the tabular V2 model still does not justify its complexity.
5. Run faithfulness, robustness, and statistical comparisons only on the selected final model.
6. Add a heat-relevant dataset and hardware feasibility evidence.

## Success criteria

- **Method success:** HopKAN V2 exceeds or matches the strongest tuned baseline on outer LOSO with confidence intervals, while retaining a real faithfulness advantage.
- **Research success:** even if it does not win, the project has a reproducible benchmark, honest negative evidence, strong ablations, and a defensible wearable/heat-validation roadmap.
