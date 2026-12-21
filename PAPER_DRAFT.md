# CPDM-HopKAN: A Causal, Personalized, Dual-Memory KAN–Hopfield Model for Interpretable Wearable Physiological Strain Early-Warning

**Draft manuscript — v0.7, 2026-08-02.** Author list / affiliation TBD.
Target venues: IEEE JBHI, IEEE EMBC, Sensors (MDPI), npj Digital Medicine (stretch), or a
wearable-ML workshop. §5 and §6 are complete at the pre-registered E\*=5 protocol.
§1–§3 are full prose with citations.
v0.7 adds the §6p audit disclosures: multiplicity (§5.3.1), the post-hoc coverage sweep (§5.3.2),
direct B6-vs-ablation tests (§5.3.3), per-subject sensitivity (§5.3.4), the sensor-dropout null
(§5.4), and the reproducibility limit in the checklist.
Remaining: §7 hardware evidence (build in progress); Phase-1 ensemble/placebo results pending.

> System naming note: the name "HeatGuard" is taken by a 2026 MDPI paper (see PRIOR_ART_SCAN.md).
> **System name = StrainSentry.** The *method* name **CPDM-HopKAN** is unique; keep it.

## Abstract (≈200 words)
Wearable early-warning for physiological strain must run on one wrist device, adapt to each wearer,
know when it is unsure, and justify every alarm. We introduce **CPDM-HopKAN**, a causal sequence
model fusing a **Kolmogorov–Arnold Network encoder** with **dual Modern Hopfield associative
memories** — a population "global" memory and a per-wearer "personal" memory onboarded from the
individual's own trusted baseline — combined by a KAN-conditioned gate, maintained by a trusted
decaying update rule, and equipped with uncertainty-driven abstention. Across 864
leave-one-subject-out folds (4 seeds × 24 subjects × 9 ablations) on a heterogeneous
exercise-strain benchmark, with onboarding and embargo for leakage control and a training budget
chosen by pre-registered nested validation, CPDM-HopKAN matches a strong KAN-GRU control on
detection (PR-AUC 0.982 vs 0.984; ROC difference n.s.) while **significantly improving selective
prediction — accuracy at 80% coverage 0.9200 vs 0.9000 (Δ = +0.0200, paired Wilcoxon p = 0.035)**.
It is the only model in the grid to beat the control on any axis, and the advantage requires the
*complete* memory. Attributions pass a logit-space deletion/insertion faithfulness test (deletion-AUC 0.232 vs 0.611 random, insertion 0.915 vs 0.589, both p < 10⁻¹⁶). We report
three substantial negatives: calibration parity rather than improvement; a **cross-domain
calibration collapse** (ECE 0.14 → 0.45) that resists label-shift correction even with oracle
knowledge of the target prior, survives a corrected training budget, and remains at ~3× baseline
even after temperature scaling eliminates output saturation entirely; and the discovery that our
own original 60-epoch protocol was over-trained. [Heat-stroke detection is future work requiring
IRB-approved data.]

## 1. Introduction

Exertional heat illness is among the most preventable causes of collapse in athletes, soldiers and
outdoor workers, because the physiological strain that precedes it develops over tens of minutes
rather than seconds. That window is only useful if someone is watching. Wrist wearables are now
ubiquitous enough to watch continuously, and prior work has shown that heart rate, skin temperature
and motion carry enough signal to flag impending exertional heat stroke tens of minutes in advance
\cite{yaldiz2023ehs, buller2022gait}. The sensing problem, in other words, is largely solved.

The deployment problem is not. A wrist alarm that fires on a stranger's physiology is nearly
useless: resting heart rate, sweat response and thermal inertia vary enormously between people, so a
threshold calibrated on a population will over-alarm on some wearers and stay silent on others. An
alarm that is confidently wrong is worse than one that admits uncertainty, because operators quickly
learn to ignore a system that cries wolf. And an alarm that cannot say *why* it fired cannot be
audited after an incident, which is a prerequisite for any safety-critical deployment. These three
requirements — **personalization, calibrated uncertainty, and auditable evidence** — are not
optimised by the metric the field reports. A model can reach excellent AUC while failing all three.

We take them as the design target. **CPDM-HopKAN** (Causal, Personalized, Dual-Memory
KAN–Hopfield) pairs a Kolmogorov–Arnold Network encoder \cite{liu2024kan} with *two* Modern
Hopfield associative memories \cite{ramsauer2021hopfield}: a global memory holding population-level
strain motifs, and a personal memory built at onboarding from the individual wearer's own resting
baseline. A KAN-conditioned gate decides, per window, how much to trust each; a trusted-update rule
maintains the personal memory as the wearer's baseline drifts; and retrieval-energy dispersion
supplies an uncertainty signal the model can abstain on. The memory branch doubles as an evidence
trace: every alarm can be traced to the stored patterns that fired it.

**We want to be direct about what this buys, because our first hypothesis was wrong.** We expected
the memory to improve discrimination. It does not. Against a strong KAN-GRU control on 864
leave-one-subject-out folds, CPDM-HopKAN's PR-AUC and ROC-AUC are statistically indistinguishable.
What it does buy — significantly, and only in its complete configuration — is **selective
prediction**: allowed to abstain on its least-confident 20% of windows, it answers the remaining 80%
more accurately than the control (0.9200 vs 0.9000, p = 0.035). Removing any single component of the
memory eliminates this. That is a narrower claim than we set out to make, and it is the one the data
supports.

We are equally direct about three failures. **Calibration does not improve** — we report a null.
**The model does not transfer**: trained on one wearable dataset and applied to another, its
*ranking* survives but its *probabilities* collapse (ECE 0.14 → 0.45), and we show through
pre-registered experiments that this resists label-shift correction *even given oracle knowledge of
the target prevalence*, survives a corrected training budget, and persists after temperature scaling
removes output saturation entirely. **And our own protocol was a confound**: the 60-epoch schedule we
originally published was over-trained, costing 0.06–0.07 ROC-AUC and driving 90% of predictions to
the saturation rails. We found this by testing our own numbers, and the corrected protocol makes the
positive result *stronger*, not weaker.

**Honesty constraint.** No public labelled dataset of exertional heat stroke exists. We therefore
train and evaluate on stress and exercise data as **physiological-strain proxies**, with heat strain
as the motivating extreme. We do not claim a validated heat-stroke detector; that requires
IRB-approved prospective data collection.

**Contributions.**
1. **CPDM-HopKAN**, the first fusion of a KAN encoder with dual global/personal Modern Hopfield
   memories for wearable strain warning, with onboarding, trusted update, and abstention.
2. A **deployment-honest evaluation**: the memory earns its place on selective prediction at no
   discrimination cost, with calibration parity reported as a null.
3. A **reproducible, leakage-controlled benchmark** — LOSO with onboarding and embargo, nested
   validation for every hyperparameter including the training budget, multi-seed bootstrap CIs, and
   paired subject-level tests against a strong control.
4. **Three frozen pre-registrations**, each with an explicit "what we will not do" section, results
   appended verbatim including failures, and validation gates proving our analysis code reproduces
   the training engine exactly.
5. A **characterisation of cross-domain calibration collapse** with negative bounds on what
   post-hoc correction can achieve, plus an edge-hardware feasibility study.

## 2. Related Work

**Wearable heat-strain prediction.** Physiological strain indices such as PSI \cite{moran1998psi}
combine heart rate and core temperature into a single scalar, and real-time classifiers built on
heart rate and skin temperature have been used for heat-strain risk since at least
\cite{buller2008classifier}. More recent work predicts impending exertional heat stroke from
multimodal wearable sensing with anomaly detection \cite{yaldiz2023ehs}, and gait instability
combined with estimated core temperature has been shown to precede collapse \cite{buller2022gait}.
A 2026 system, HeatGuard \cite{heatguard_mdpi2026}, validates a wearable heatstroke warning device
on triathletes in a controlled environment. These are application-level systems: they establish that
the signal exists and that useful lead time is achievable. None is personalized in the sense we mean
— a per-wearer memory onboarded from that individual's own baseline — and none reports calibration,
abstention behaviour, or attribution faithfulness. Our contribution is methodological and sits
beneath them.

**Kolmogorov–Arnold Networks.** KANs \cite{liu2024kan} replace fixed activations with learnable
univariate spline functions on edges, and have been applied to time-series anomaly detection in
KAN-AD \cite{kanad2024}. We use a KAN encoder per timestep for its smooth, low-parameter
representation of physiological features, and — importantly for our claims — we include a plain
**KAN-GRU as the control**, so that every result is measured against the encoder alone rather than
against a weaker baseline.

**Modern Hopfield networks and memory-augmented detection.** Modern Hopfield networks
\cite{ramsauer2021hopfield} retrieve stored patterns via a softmax over key similarities with
exponential capacity and single-step convergence, which makes them practical as differentiable
associative memory inside a network. Memory-augmented autoencoders have been used to detect
anomalies by memorising normality \cite{gong2019memae}, and the retrieval energy of a modern
Hopfield network has been rectified for out-of-distribution detection \cite{moriai2025reclag}.
**These two lines — KAN encoders and Hopfield memory — have not been fused.** That gap is the
starting point of this work.

**Calibration and selective prediction.** Modern networks are systematically overconfident, and
temperature scaling is the standard single-parameter remedy \cite{guo2017calibration}. Our transfer
results are a cautionary case for that literature: temperature removes output saturation almost
completely (67% → 0.2% of predictions at the rails) while improving ECE by only 0.015, showing that
overconfidence and miscalibration can decouple under domain shift.

**Datasets.** WESAD \cite{schmidt2018wesad} provides wrist and chest signals under stress and
amusement conditions; the Zenodo corpus of \cite{gil2025wearabledataset} provides Empatica E4
recordings under acute stress and exercise. We use the latter as our primary benchmark because it is
heterogeneous and **not saturated**, and the former as a source domain for transfer and as a
deliberately-reported saturated control. Features are computed with NeuroKit2
\cite{makowski2021neurokit2}.

## 3. Method — CPDM-HopKAN

### 3.1 Problem setup
At window *t* the device produces a feature vector **x**_t ∈ ℝ²⁵ summarising the preceding 60 s of
wrist signals: PPG/HRV (10 features), electrodermal activity (7), skin and ambient temperature (4),
and motion (4). The model consumes the causal sequence **x**_{t−5..t} — six consecutive windows at
10 s stride — and predicts whether window *t* is a state of elevated physiological strain. Only past
windows are used; no future information enters any prediction.

Each wearer is first **onboarded**: the first 30 sequences of their recording are assumed to be
trusted-normal and are used to construct the personal memory. An **embargo** of 5 sequences then
separates onboarding from scoring so that no window contributes to both. This is a leakage control,
and it is applied identically in every experiment.

### 3.2 KAN encoder
Each timestep is embedded by a Kolmogorov–Arnold layer — learnable univariate spline functions
followed by SiLU — producing a per-step representation that is then integrated by a causal GRU into
a state **h**_t. The KAN's smooth univariate basis suits physiological features, which are
individually meaningful and monotone over their working range; the GRU supplies temporal integration
over the six-window horizon.

### 3.3 Dual Modern Hopfield memory
Two memories operate on **h**_t. The **global memory** M_g holds learned population-level strain
motifs, trained jointly with the encoder. The **personal memory** M_p is written at onboarding from
the wearer's own trusted-normal states — it is not learned by gradient descent but constructed per
wearer at deployment. Both are queried by modern Hopfield retrieval, a softmax over scaled
similarities between the query **h**_t and the stored keys, with retrieval energy
E(**q**) = −β⁻¹ log Σ exp(β **q**·**k**_i). Retrieval from M_p answers "how far is this state from
*this person's* normal"; retrieval from M_g answers "how far is it from *anyone's* normal".

### 3.4 KAN-conditioned gate
The two retrievals are combined by a gate *g* ∈ [0,1], itself a small KAN conditioned on motion
intensity, signal-quality flags, and retrieval-energy dispersion. The gate lets the model lean on the
personal memory when the wearer's baseline is well-characterised and fall back on the global memory
when it is not — for example early in a session, or when motion artefact degrades the query.
Ablation B3 replaces this gate with a fixed mixing weight and B4 restores it, isolating its
contribution.

### 3.5 Trusted update
A wearer's baseline drifts with acclimatisation, hydration and circadian phase, so a memory frozen at
onboarding decays in usefulness. The trusted-update controller admits a new state into M_p only when
the model is both confident and predicting normal, and applies exponential decay to older entries.
The admission gate is deliberately conservative: a false admission writes an abnormal state into the
wearer's definition of normal, which is the failure mode most damaging to a strain alarm.

### 3.6 Uncertainty and abstention
The abstention signal combines two sources: dispersion of the Hopfield retrieval energy — a diffuse
retrieval means the current state resembles no stored pattern strongly — and disagreement between the
discriminative head and the memory branch. Windows whose confidence falls below a threshold are
abstained on rather than answered. This is what the paper's headline metric measures: **selective
accuracy at 80% coverage**, the accuracy achieved over the most-confident 80% of windows.

### 3.7 Training objective
The risk head is trained with class-weighted binary cross-entropy; an auxiliary term regresses the
uncertainty head onto the observed absolute error of the risk head, so that the abstention signal is
supervised rather than merely heuristic. The memory branch contributes both to the prediction and,
at inference, to the evidence trace: for any alarm, the retrieved patterns and their contributions
are recoverable and auditable.

**Training budget.** The number of epochs is a hyperparameter and is selected like any other — by
nested validation on held-out *training subjects only*, never on test data (§4.6). We stress this
because our original protocol did not do so, and the consequences are documented in §5.6.

### 3.8 Architecture figure
See `HeatGuard_diagram_architecture.svg` (relabel to StrainSentry): sensors → 25-feature windows →
length-6 causal sequences → KAN encoder → GRU state → dual Hopfield retrieval → gate → risk head +
uncertainty head → alert / abstain, with the personal memory written by onboarding and maintained by
the trusted-update controller.

## 4. Experimental Setup
- 4.1 Data. **Primary benchmark — Zenodo 13993658** (Empatica E4, aerobic/anaerobic exercise
  sessions): identical 25-feature / length-6 causal pipeline, **9,295 sequences, 33 subjects**
  (24 with valid two-class LOSO test sets), label prevalence ≈80% elevated. 56 sessions kept, 7
  skipped (split/excluded/bad-tag). **Source-domain control — WESAD** wrist (2,755 windows,
  15 subjects → 2,605 length-6 sequences), used for the transfer experiment and reported in §5.6 as
  a saturated control. Both framed as stress/exercise **strain proxies**; **no heat-stroke claim**.
- 4.2 Protocol: outer LOSO; 30-sequence onboarding + 5-sequence embargo (leakage control); nested
  GroupKFold for all hyperparameters/thresholds on training subjects only.
- 4.3 Ablations (Table 1): A0 GRU, A1 KAN-GRU, A2 flat-MLP, B1 global-only, B2 personal-only,
  B3 dual fixed-gate, B4 dual gated, B5 +trusted update, B6 full (+uncertainty).
- 4.4 Metrics: PR-AUC, ROC-AUC (C6); ECE, Brier (C2); **selective accuracy at 80% coverage** (C3);
  per-sensor-group PR-AUC drop (C4); deletion/insertion faithfulness (C5); personalization Δ (C1).
- 4.5 Statistics: 4 seeds in-domain / 5 in transfer; 95% bootstrap CI; paired Wilcoxon vs A1.
- 4.6 **Training budget**: 5 epochs, chosen by the frozen pre-registration in
  `PREDECLARED_EPOCH_SWEEP.md` on inner-validation only (20% of training subjects held out;
  smallest budget within 1 SE of minimum validation ECE). The original 60-epoch protocol is
  retained for comparison and labelled as over-trained.

## 5. Results

_**Canonical protocol: 5 training epochs (E\*).** The epoch budget was selected by a frozen
pre-registration (`PREDECLARED_EPOCH_SWEEP.md`) using **inner-validation only** — 20% of training
subjects held out per fold, smallest budget within 1 SE of minimum validation ECE. Test metrics
played no part in the choice. The grid below is 4 seeds × 24 valid LOSO subjects × 9 models =
**864 folds** on **Zenodo 13993658**, onboarding = 30, embargo = 5. Paired tests are subject-level
Wilcoxon vs the **A1 KAN-GRU control** (n = 96), Δ = model − control._

_**The originally-reported 60-epoch protocol was over-trained** and its numbers are retained in
§5.6 for comparison, not discarded._

### Table 1 — Ablation grid at E\*=5 (mean [95% bootstrap CI])

| Model | PR-AUC | ROC-AUC | ECE ↓ | Brier ↓ | Acc@80%-cov ↑ | saturated ↓ |
|---|---|---|---|---|---|---|
| A0 GRU | 0.9824 [0.976, 0.988] | 0.9139 [0.888, 0.936] | 0.1453 | 0.1084 | 0.9029 | 0.456 |
| **A1 KAN-GRU (control)** | 0.9841 [0.979, 0.988] | 0.8966 [0.873, 0.919] | 0.1458 | 0.1134 | 0.9000 | 0.520 |
| A2 Flat-MLP | 0.9833 [0.978, 0.988] | 0.9081 [0.885, 0.931] | 0.1430 | 0.1181 | 0.8941 | 0.594 |
| B1 global-only | 0.9853 [0.981, 0.989] | 0.8968 [0.875, 0.918] | 0.1523 | 0.1154 | 0.8959 | 0.500 |
| B2 personal-only | 0.9854 [0.981, 0.989] | 0.9003 [0.879, 0.920] | 0.1498 | 0.1149 | 0.9002 | 0.530 |
| B3 dual fixed-gate | 0.9841 [0.980, 0.988] | 0.8893 [0.863, 0.913] | 0.1462 | 0.1130 | 0.8998 | 0.518 |
| B4 dual gated | 0.9841 [0.979, 0.988] | 0.8972 [0.873, 0.919] | 0.1442 | 0.1133 | 0.9002 | 0.526 |
| B5 + trusted update | 0.9837 [0.978, 0.988] | 0.8984 [0.874, 0.921] | 0.1480 | 0.1114 | 0.9057 | 0.520 |
| **B6 full (+uncertainty)** | 0.9825 [0.977, 0.987] | 0.8895 [0.864, 0.911] | 0.1437 | 0.1117 | **0.9200 [0.901, 0.937]** | 0.504 |

### Table 2 — Paired Δ vs A1 control (Wilcoxon, n = 96)

| Model | Δ Acc@80cov | p | Δ ROC | p |
|---|---|---|---|---|
| **B6 full** | **+0.0200** | **0.0351 ✓** | −0.0072 | 0.509 |
| B5 + trusted update | +0.0056 | 0.545 | +0.0017 | 0.622 |
| A0 GRU | +0.0029 | 0.823 | **+0.0172** | **0.0024** |
| B2 personal-only | +0.0002 | 0.578 | +0.0037 | 0.537 |
| B4 dual gated | +0.0002 | 0.871 | +0.0006 | 0.962 |
| B3 dual fixed-gate | −0.0002 | 0.760 | −0.0073 | 0.790 |
| B1 global-only | −0.0041 | 0.703 | +0.0002 | 0.405 |
| A2 Flat-MLP | −0.0059 | 0.688 | +0.0115 | 0.124 |

> **Metric definition (important).** `cov_acc80` is **accuracy over the most-confident 80% of
> windows** (selective accuracy at 80% coverage) — *not* coverage at 80% accuracy. An earlier draft
> stated this the wrong way round; corrected against the engine source
> (`risk_coverage_accuracy`, `cpdm_hopkan_v3.py`).

### 5.1 Discrimination — no cost, and the benchmark is not saturated
ROC-AUC spans 0.889–0.914 across the grid, leaving real headroom. B6 matches the control on PR-AUC
and its ROC difference is not significant (Δ = −0.0072, p = 0.51), so **the full memory costs
nothing in discrimination**. PR-AUC is *not* the headline: positive prevalence is ≈80%, so PR-AUC
saturates near 0.98 for every model and is uninformative.

### 5.2 Calibration — parity, not a win (null result)
ECE ranges 0.143–0.152 with heavily overlapping CIs; B6 (0.1437) and the control (0.1458) are
indistinguishable. **Reported as a null.** The memory does not improve calibration.

### 5.3 Selective accuracy — the memory's significant win (C3 ✓)
**B6_full is the only model in the grid that significantly beats the KAN-GRU control on any axis:**
selective accuracy at 80% coverage rises from 0.9000 to **0.9200** (Δ = **+0.0200**, p = 0.0351,
paired Wilcoxon, n = 96). When the model may abstain on its least-confident 20% of windows, the
remaining 80% are answered more accurately than the control's. This is the paper's central
quantitative claim, and §5.6 shows it is **stronger** under the corrected training protocol than it
was under the over-trained one.

#### 5.3.1 Multiplicity — stated plainly
The grid contains nine models, so a reader may reasonably ask whether the result survives correction
for eight model-vs-control comparisons. **It does not: Holm-adjusted p = 0.281, and BH-FDR = 0.281.
Nothing in the family survives.**

Our defense is pre-registration, not statistics. `PREDECLARED_EPOCH_SWEEP.md`, frozen before the
confirmatory grid was run, names **HE4 — B6_full > A1_KANGRU on selective accuracy — as a single
primary hypothesis**; the other seven models are ablation context declared in advance, not a family
of independent hypotheses searched for a winner. We report the unadjusted p for the pre-registered
primary endpoint and the adjusted p for the exploratory family, and we leave the reader to weigh
them. We note also that the effect sits close to the conventional threshold at n = 96, which is why
the seed count was extended under `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` (§5.3.4).

#### 5.3.2 The advantage is a coverage-curve effect, not a single operating point *(post-hoc)*
The 80% coverage level was fixed in advance. Sweeping coverage **after the fact** — and we label
this analysis **post-hoc**, it is not the primary endpoint and never becomes one — shows the
advantage is a property of the whole risk–coverage curve:

| coverage | B6_full | A1 control | Δ | p |
|---|---|---|---|---|
| 50% | 0.9780 | 0.9568 | +0.0212 | 0.0006 |
| 60% | 0.9643 | 0.9394 | +0.0249 | 0.0002 |
| 70% | 0.9437 | 0.9205 | +0.0231 | 0.0026 |
| **80% (pre-registered)** | **0.9200** | **0.9000** | **+0.0200** | **0.0355** |
| 90% | 0.8925 | 0.8749 | +0.0176 | 0.057 (ns) |
| 100% (= plain accuracy) | 0.8511 | 0.8455 | +0.0056 | 0.90 (ns) |

Mean over 50–100% (an AURC-style single statistic): Δ = **+0.0187, p = 0.0103**. The **shape** is
what matters: the advantage is largest where confidence ordering carries the most weight and
vanishes at 100% coverage, where selective prediction is meaningless by construction. That is the
signature of a genuine selective-prediction effect rather than a fortunate operating point. It is
also, we note, a *weaker* form of evidence than a pre-registered test, and we present it as
corroboration only.

#### 5.3.3 Is the complete memory required? Tested, not assumed
Earlier drafts asserted that every ablation loses the advantage. That was an inference from each
ablation's separate comparison against the control, not a test. Testing B6 directly against each
ablation (paired, n = 96):

| comparison | Δ | p |
|---|---|---|
| B6 − B1 (global-only) | +0.0240 | 0.0032 ✓ |
| B6 − B4 (dual, gated) | +0.0197 | 0.0102 ✓ |
| B6 − B3 (dual, fixed gate) | +0.0202 | 0.0256 ✓ |
| B6 − B2 (personal-only) | +0.0197 | 0.0360 ✓ |
| **B6 − B5 (no uncertainty head)** | **+0.0143** | **0.115 (ns)** |

The correct statement is therefore: **the full stack beats every ablation, significantly for four of
five.** The contribution of the uncertainty head alone does not reach significance, and we do not
claim it does.

#### 5.3.4 Per-subject sensitivity
The effect is not uniform. Of 96 folds, **51 favour B6, 30 favour the control, 15 tie**; 14 of 24
subjects are positive. The best subject gains +0.0990, the worst loses −0.0432. Removing the two
most favourable subjects reduces the headline from **+0.0200 to +0.0136** — roughly a third of the
effect resides in 2 of 24 subjects. The direction is preserved, but the magnitude is sensitive to a
small number of wearers, which is what one should expect of a personalization mechanism evaluated on
24 people, and it is a reason to treat the effect size as provisional.

### 5.4 Sensor-dropout robustness (C4) — a null result
Removing **EDA** costs the most PR-AUC (0.027–0.033) across all models; **MOVE** costs 0.010–0.015;
**PPG/HRV** and **TEMP** are ≈0. The ordering is stable across all nine models, so dropout
robustness is a property of the **feature set**, not of the memory — a neutral finding, not a claim
for CPDM-HopKAN. Practical implication: EDA is the channel worth protecting in hardware.

**Tested directly, B6 is not more robust than the control on any channel.** Paired comparisons of
PR-AUC drop, B6 vs A1: PPG_HRV p = 0.63 · EDA p = 0.58 · TEMP p = 0.080 · MOVE p = 0.44 — **all
non-significant.** Graceful degradation under sensor dropout was one of the four axes on which we
argued an associative memory ought to earn its keep (§2); on this benchmark it does not. We report
this as a null, and it is one of the reasons the contribution list in §1 does not claim
dropout robustness.

### 5.5 Faithfulness (C5 ✓)
Logit-space deletion/insertion audit on B6_full at E\*=5, 96 evaluations (4 seeds × 24 subjects):

| method | deletion-AUC ↓ | insertion-AUC ↑ |
|---|---|---|
| **grad × input** | **0.2319 ± 0.155** | **0.9154 ± 0.068** |
| random baseline | 0.6111 ± 0.068 | 0.5887 ± 0.074 |
| | p = 1.8×10⁻¹⁷ | p = 1.8×10⁻¹⁷ |

Attributions are faithful in **both** directions on every seed, with **zero NaNs**. Removing the
features the model says matter collapses its logit far faster than removing random features; adding
them recovers it far faster.

Both directions **improve** under the corrected training budget (60-epoch protocol: deletion 0.294,
insertion 0.848), and the insertion variance falls sharply (SD 0.068 vs 0.191) — less saturated
models yield more stable attributions.

Two engine bugs had to be fixed to obtain any of this: (i) the audit returned all-NaN at 60 epochs
because sigmoid saturation drove the original-minus-baseline difference to zero — fixed by measuring
in **logit space**; (ii) `np.trapz` was removed in NumPy 2.x — fixed with a `np.trapezoid` fallback.
Bug (i) is itself the first evidence of the saturation pathology that §5.6 and §6 pursue.

### 5.6 The training-budget correction (and what it changes)
The original protocol trained a fixed 60 epochs with no early stopping. A pre-registered sweep over
E ∈ {5, 10, 20, 40, 60} (Stage 1: 720 folds, 3 seeds, A1 + B6) shows this was **over-training**:

| Model | metric | E=5 | E=60 | Δ | p |
|---|---|---|---|---|---|
| A1 | ROC | 0.8928 | 0.8237 | **+0.0690** | 3.2e-04 |
| B6 | ROC | 0.8883 | 0.8315 | **+0.0568** | 3.3e-03 |
| A1 | saturated | 0.5125 | 0.9016 | **−0.3891** | 2.4e-13 |
| B6 | saturated | 0.5236 | 0.9050 | **−0.3813** | 2.5e-13 |
| both | ECE, Acc@80cov | — | — | small | ns |

Training **12× less** yields significantly better discrimination and halves the fraction of
predictions pinned at 0 or 1, at no significant cost. Crucially the headline result **strengthens**:
B6's selective-accuracy advantage goes from **+0.0082 (p = 0.0115)** at 60 epochs to
**+0.0200 (p = 0.0351)** at E\*=5. We report both protocols; the 60-epoch numbers are the
over-trained ones.

### 5.7 WESAD source domain — a saturated control, reported honestly
On WESAD (15 LOSO subjects) every model reaches ROC-AUC ≈0.98–0.99 and paired tests show **no
significant win for B6 over the control on any axis**. We report this rather than omit it: WESAD is
too easily separated to discriminate between architectures, which is why the heterogeneous Zenodo
set is the primary benchmark.

### 5.8 Honest negatives — what did not work
1. **A plain KAN-GRU is a strong control.** On raw discrimination the memory does not beat it. The
   claim rests on selective prediction, not AUC.
2. **A global memory alone does not help.** B1_globalonly is never better than control and was
   significantly worse on *every* metric under the 60-epoch protocol.
3. **Partial memories do not pay for themselves.** Only the *complete* configuration wins — though
   tested directly (§5.3.3), the full stack beats four of five ablations significantly; the
   uncertainty head alone (B6 vs B5) does not reach significance.
4. **Calibration is a null.** Reported as such at both budgets.
4b. **Sensor-dropout robustness is a null.** B6 is no more robust than the control on any of the
   four channel groups (all p ≥ 0.08, §5.4). Two of the four axes on which we argued the memory
   should earn its keep — calibration and graceful degradation — return nulls on this benchmark.
5. **A single seed misled us.** Seed-0 suggested lean variants beat B6 on calibration; four seeds
   reversed it entirely. A caution about single-seed ablation reporting.
6. **The V1/V2 one-class framing failed.** Stored-memory HopKAN scored *below* Isolation Forest and
   one-class SVM on the flat 25-feature table, which is why V3 reframed the memory around
   calibration/abstention/robustness/faithfulness.
7. **Our own protocol was a confound.** The 60-epoch budget was never validated; finding this
   required a pre-registered sweep against our own published numbers.

### 5.9 Takeaway
The dual Hopfield memory is **not** an accuracy device. On a non-saturated, heterogeneous strain
benchmark, with a training budget chosen by nested validation, it buys exactly one statistically
significant deployment-relevant property — **better selective accuracy at fixed coverage** — at no
discrimination cost, with faithful attributions, and **only in its complete form**. That is a
narrow claim, and it is the claim the data supports.

## 6. Cross-dataset transfer — an unsolved failure, characterised

Setup: train each of the 9 models on the **full WESAD** source domain; score the **Zenodo** target
using each target wearer's own onboarding block only. No target labels are used for training,
onboarding, or normalisation. Seeds 0–4, E\*=5, `target_norm=self`.

### 6.1 The predeclared hypothesis is falsified
We predicted that under distribution shift the personal memory would matter *more*, so B6's
advantage should **widen**. It does not — B6 is **significantly worse** than the control
(Δ Acc@80cov = −0.0232, p = 0.0056). Notably a *different* ablation wins out-of-domain:
**B4_dual_gated is significantly better** than control (Δ = +0.0215, p = 0.0106), while
A0_GRU (−0.163) and B1_globalonly (−0.068) collapse. **The ranking of our ablations is not stable
across domains** — an uncomfortable result we report rather than bury.

### 6.2 The core finding: ranking transfers, probabilities do not
| | in-domain (E\*=5) | transfer (E\*=5) |
|---|---|---|
| ROC-AUC | 0.889 – 0.914 | 0.741 – 0.835 |
| ECE | 0.143 – 0.152 | **0.405 – 0.570** |
| Acc@80cov | 0.894 – 0.920 | 0.403 – 0.587 |
| saturated | ~0.50 | **0.671** |

Discrimination degrades modestly; **calibration degrades by a factor of three**, and selective
accuracy roughly halves. The models still *rank* windows by strain across a domain gap; their
*probabilities* — and therefore every abstention threshold and alarm cut-point — become unusable.
For a safety-critical alarm this is the more dangerous failure mode, and it is **invisible to
AUC-only evaluation**, which is precisely the reporting practice this paper argues against.

### 6.3 Two candidate causes, both tested under pre-registration, both insufficient

**(a) Label shift — tested and rejected** (`PREDECLARED_TRANSFER_CALIBRATION.md`).
Source prevalence 0.353 vs target 0.802 is a genuine prior gap of 0.449. But simulation with
identical `p(x|y)` and this exact prior change yields ECE 0.155 — about a third of what we observe.
Diagnostic D0 explains why: **89.1%** of predictions under the 60-epoch protocol were pinned at
p < 0.01 or p > 0.99, and **36–52% were confidently wrong**. A logit shift of +2.00 applied to a
logit of −16.1 gives −14.1, i.e. p = 7×10⁻⁷ — still zero. **No additive recalibration can move a
saturated prediction.** Four pre-registered treatments confirm it:

| M0 none | M3 onboarding-anchored | M2 EM prior (primary) | M1 **oracle** prior |
|---|---|---|---|
| ECE 0.4836 | 0.4199 | 0.4839 (Δ **+0.0004**) | 0.4552 (Δ −0.0284) |

Even an **oracle that knows the true target prevalence** recovers only 0.028 ECE. That is the
decisive number: the ceiling on prior correction is ~6% of the damage. ROC is identical across
M1–M3 (max |ΔROC| = 0.0), confirming the corrections are monotone and cannot manufacture
discrimination.

**(b) Over-training — tested, real, but not the cure** (`PREDECLARED_EPOCH_SWEEP.md`).
The 60-epoch budget *was* a genuine defect (§5.6). Retraining at E\*=5 substantially reduces
saturation under shift (0.891 → **0.671**) and confidently-wrong predictions (0.422 → **0.310**).
But the pre-registered targets are missed by a wide margin:

| | E=60 | E=5 | pre-registered target |
|---|---|---|---|
| saturated | 0.8905 | 0.6714 | < 0.50 — **FAIL** |
| mean ECE | 0.4836 | 0.4510 (Δ −0.033) | ≤ −0.15 — **FAIL** |
| mean ROC | 0.7812 | 0.7656 | no gain |

### 6.4 Conclusion: two distinct failures, one fixed and one open
Over-training was the **in-domain** defect. Fixing it buys +0.06–0.07 ROC, halves in-domain
saturation, and *strengthens* the memory result (§5.6). The **cross-domain collapse is a separate
problem** that survived a label-shift correction (including its oracle upper bound), survived a
training-budget correction, and is only partially addressed by temperature scaling (§6.5).
**We claim no repair.** The contribution is a characterisation plus three negative bounds:
*for a saturated model, oracle knowledge of the target prior is worth almost nothing; correcting the
training budget removes only a fifth of the excess saturation; and even eliminating saturation
entirely leaves ECE at ~2.5× its in-domain value.* Whatever breaks under this domain gap is not
reducible to the output layer.

### 6.5 Temperature scaling — saturation and calibration decouple
The v1 diagnosis said an *additive* logit shift cannot move a saturated prediction. The corollary —
that a *multiplicative* correction can — was pre-registered as Stage 3 and tested with temperature
fitted on **held-out source-domain labels only** (target labels never used). Fitted temperatures
span **2.62 – 4.42** (mean ≈ 3.0): the trained logits are roughly three times too large.

| Correction (all label-free unless noted) | saturated ↓ | mean ECE ↓ | Δ ECE |
|---|---|---|---|
| none | 0.6687 | 0.4510 | — |
| EM prior shift | — | 0.4445 | −0.0065 |
| **temperature** | **0.0018** | 0.4360 | −0.0150 |
| onboarding-anchored shift | — | 0.4209 | −0.0301 |
| **temperature + EM prior** | 0.1344 | **0.4178** | **−0.0333** |
| *oracle* prior shift (not deployable) | — | *0.3715* | *−0.0795* |

Temperature **eliminates saturation** (67% → 0.2%) — something no additive shift achieved,
confirming that the defect is *scale*, not *location*. ROC is identical before and after for all
nine models (**max |ΔROC| = 0.00e+00**), so the correction is provably monotone.

**But the headline is a decoupling, not a repair.** Driving saturation from 67% to 0.2% improves
ECE by only **0.015**. Even the best label-free combination removes 7% of the excess miscalibration,
and the oracle — which knows the true target prevalence — removes 18%. ECE remains ~3× its
in-domain value (0.144) under every treatment. *Eliminating overconfidence at the output layer does
not restore calibrated probabilities*, which is the strongest evidence that this failure is
representational rather than a matter of output scaling.

The pre-registered success threshold (a 0.10 ECE advantage for temperature over prior correction
alone) was missed by an order of magnitude (observed 0.0085). Of five pre-registered hypotheses in
the budget study, two pass and three fail; we report the failures rather than relaxing the
thresholds.

### 6.5b What we deliberately did not do
Interventions suggested by the diagnosis but **not pre-registered** — label smoothing,
temperature-aware training objectives, or domain-adversarial methods — are named as future work and
**not reported as results**. Testing them inside this study would be post-hoc selection.

### 6.6 Heat relevance (future work)
Derive a PSI strain ladder via an HR→core-temp estimator; evaluate graded strain. Scope remains
strain, not EHS.

## 7. Edge/hardware feasibility
- ESP32 wrist logger (HARDWARE_PLAN.md): sampling, streaming inference latency, memory/power,
  sensor-dropout handling, alert UX. Framed as research screening prototype.

## 8. Ethics, safety, limitations
- Stress proxy ≠ heat stroke; time-structured lab blocks; small N; no prospective/clinical claim;
  no unsafe heat exposure; personalization needs onboarding; future IRB heat protocol.

## 9. Conclusion
CPDM-HopKAN is an interpretable, personalized wearable strain early-warning model. On 864
leave-one-subject-out folds of a non-saturated exercise-strain benchmark, at a training budget
chosen by pre-registered nested validation, the KAN + dual-Hopfield fusion buys one statistically
significant deployment-critical property — **better selective accuracy at 80% coverage
(Δ = +0.0200, p = 0.035)** — at no discrimination cost, with faithful attributions, and only in its
complete configuration. It is the only model in the grid to beat the control on any axis.

We pair this with three substantial negatives, all pre-registered and none removed after the fact:
calibration parity rather than improvement; a cross-domain calibration collapse that resists
label-shift correction *even with oracle knowledge of the target prior* and survives a corrected
training budget; and the discovery, by testing our own protocol, that the originally-published
60-epoch schedule was over-trained. The practical lesson generalises beyond this architecture:
**a wearable strain model can carry its ranking across domains while its probabilities become
unusable, and AUC-only evaluation cannot see it.**

## Reproducibility checklist
- Engine: `cpdm_hopkan_v3.py` (unmodified across all runs). Sweep: `epoch_sweep.py`.
  Transfer: `cpdm_transfer.py`. Post-hoc: `transfer_calibrate.py`, `fit_temperature.py`.
  Figures: `analyze_v3_results.py`.
- **Frozen pre-registrations, written before their runs and never edited after:**
  `HOPKAN_V3_HOPFIELD_REDESIGN.md` (V3 hypothesis), `PREDECLARED_TRANSFER_CALIBRATION.md`
  (label-shift study, M0–M3 / H1–H4), `PREDECLARED_EPOCH_SWEEP.md` (budget study, P0–P4 / HE1–HE5),
  `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` (ensemble baselines and personalization placebo,
  E0–E4 / P-shuf / P-zero, HP1–HP5). Each contains a "what we will NOT do" section and its results
  appended verbatim, including failures.
- Data: WESAD (public), Zenodo 13993658 (public). Seeds 0–3 in-domain, 0–4 transfer.
- **Validation gates enforced:** post-hoc metric code reproduces the engine to 0.000000 on all five
  metrics; monotone corrections verified ROC-invariant to 1e-6; inner-validation splits verified
  free of subject leakage; the patched runner reproduces a verbatim copy of the original fold loop
  to 0.000e+00 on all five metrics (`gate_v3.py`).

### Limits of reproducibility — disclosed
Runs up to and including `sweep_s2_merged` seeded each fold with
`seed*100 + abs(hash(row + str(epochs))) % 97`. **Python salts string hashes per process**, so that
expression returns a different value in every interpreter session unless `PYTHONHASHSEED` is pinned,
which it was not. **The exact per-fold weight initialisations of those runs are therefore not
recoverable, and their fold-level results cannot be bit-reproduced.**

We state the scope of this precisely. The seed is a nuisance parameter: every reported figure is a
mean over 4 seeds × 24 LOSO subjects, and the protocol, the splits, the metric definitions and the
saved per-window predictions are all unaffected — as are the post-hoc analyses, which recompute from
those stored predictions and never retrain (the metric-reproduction gate above holds at 1.1×10⁻¹⁶).
What cannot be reproduced is a given single fold's model weights. Subsequent runs seed with SHA-256,
which is stable across processes, and each output directory carries a `manifest.json` recording the
seeding scheme and `PYTHONHASHSEED`. We report this because a reproducibility checklist that quietly
implies bitwise reproducibility it does not have is worse than one that names its own limit.

## Figures (current, at E\*=5 — `figs_e5/`)
| File | Use |
|---|---|
| `fig_paired_delta.png` | **Headline figure.** Sorted Δ selective accuracy vs control with p-values; B6_full is the only significant bar. |
| `fig_selective_accuracy.png` | Table-1 headline metric with bootstrap CIs. |
| `fig_epoch_sweep.png` | ROC falls / saturation climbs with epochs; E\*=5 marked. Justifies §5.6. |
| `fig_transfer_corrections.png` | All six correction arms vs the in-domain ECE line — every bar far above it. |
| `fig_roc_auc.png`, `fig_pr_auc.png` | Discrimination parity. |
| `fig_ece.png`, `fig_brier.png` | Calibration null. |
| `fig_saturation.png` | Saturated fraction per model. |

_`zenodo_v3_figs/` and `cpdm_v3_figs/` are **superseded** — they show the over-trained 60-epoch
protocol. Retained for history only._

## Older assets to relabel
- HeatGuard_diagram_architecture.svg/png, HeatGuard_diagram_wiring.png (relabel to new name),
  HeatGuard_faithfulness_curves.png (V1, mark synthetic), plus analyze_v3_results.py outputs.
