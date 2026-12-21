# Related Work (expanded, v3) — for the paper's §2

Grouped and citation-keyed to references.bib. Verify each entry before submission.

## 1. Wearable heat-strain and exertional heat stroke (EHS)
The physiological strain index (PSI) combines heart rate and core temperature into a 0–10 scale,
with ≥7.5 flagged as high risk [moran1998psi]; it underpins most wearable heat-strain work and our
strain-label recipe. Real-time classifiers from HR + skin temperature estimate heat-strain risk
without core-temp sensors [heat_classifier_hr_skint]. For EHS specifically, US Army / MIT-Lincoln-Lab
work estimates core temperature from HR and predicts collapse from torso-worn sensors and gait
instability [gait_ehs2022], and a wearable multimodal + anomaly-detection pipeline predicts impending
EHS 33–69 min ahead [ehs_anomaly2023]. A recently published wearable heatstroke-warning system,
also named "HeatGuard", was validated on triathletes in a controlled environment [heatguard_mdpi2026].
**Our difference:** these are application/estimation systems; we contribute a wrist-only, personalized,
interpretable *learning mechanism* (KAN + dual Hopfield memory) with an honest cross-subject benchmark,
and we frame WESAD strictly as a proxy, not EHS validation.

## 2. Kolmogorov–Arnold Networks (KANs)
KANs replace fixed node activations with learnable spline edge-functions, improving accuracy and
interpretability over MLPs on many tasks [liu2024kan]. KAN-AD applies KANs to time-series anomaly
detection [kanad2024]. **Our difference:** we use the KAN as a causal per-timestep encoder feeding an
associative memory, not as a stand-alone detector, and we test whether the KAN encoding transfers to
wearable physiology under strict LOSO.

## 3. Modern Hopfield networks / associative memory
Modern Hopfield networks store exponentially many patterns with one-step softmax retrieval and are
mathematically equivalent to transformer attention [ramsauer2021hopfield]. Energy-based OOD detection
with Hopfield memories has been proposed [hopfieldood2025]. Memory-augmented autoencoders (MemAE)
memorize normal prototypes to sharpen anomaly reconstruction error [gong2019memae]. **Our difference:**
we introduce a *dual global + personal* memory, a KAN-conditioned fusion gate, a trusted decaying online
update, and uncertainty-driven abstention — none of which appear in single-memory prior work — and we use
the retrieval energy as an auditable evidence signal alongside a supervised head.

## 4. Calibration, abstention, and trustworthy alerts
Modern nets are often miscalibrated; ECE and temperature scaling are standard remedies [guo2017calibration].
Safety-critical wearable warning needs calibrated probabilities and the ability to abstain under
uncertainty. **Our difference:** we treat calibration, risk-coverage/abstention, and sensor-dropout
robustness as *first-class objectives the memory must improve*, not afterthoughts, and we report them
per-subject with paired tests.

## 5. Datasets
WESAD is the standard wearable stress benchmark (15 subjects, wrist+chest, TSST stress protocol)
[schmidt2018wesad]; we use its wrist stream as a stress/anomaly proxy. For heat relevance we target a
public Empatica-E4 stress+exercise dataset [zenodo_stress_exercise2024] and derive a PSI strain ladder
[moran1998psi]. Feature extraction uses NeuroKit2 [neurokit2].

## Positioning sentence (drop-in for the intro)
"To our knowledge, CPDM-HopKAN is the first model to fuse a Kolmogorov–Arnold encoder with dual
global/personal Modern Hopfield memories for wearable physiological strain early-warning, and the first
to show that this fusion buys calibration, abstention, and robustness at no discrimination cost under a
strict leave-one-subject-out protocol."
