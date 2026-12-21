> ⚠️ **SUPERSEDED (2026-06-21).** The current proposal of record is **`HeatGuard_HopKAN_Proposal_VenueAgnostic.docx`** — venue-agnostic, application-first, two-spin, with the locked §15.1 contribution claim, the calibration-recipe nugget, the two-dataset strategy, the 4-rung ladder + ablations, lead-time/calibration/faithfulness metrics, and the §11 venue-adaptation map. This Markdown file is kept for history (it reflects the earlier conference-only framing).

# Paper Proposal — HeatGuard (HopKAN): A Wearable Heat-Stroke Early-Warning System

**Course:** CS 4511 Intelligent Computing using ML (III Year, V Sem)
**Student:** Vision
**Target output:** Research paper for a student IEEE / Springer conference + working hardware demo
**Date locked:** 2026-06-21 (revised — heat-stroke use case)

---

## Working title
**HeatGuard: An Interpretable Wearable Heat-Stroke Early-Warning System Combining Modern Hopfield Associative Memory with Kolmogorov–Arnold Networks**

*(Method nickname: "HopKAN". Product/demo name: "HeatGuard".)*

## One-line pitch
A cheap wrist/finger wearable that learns *your* normal thermoregulation and raises an early alarm when your body starts sliding toward heat stroke — built by fusing two celebrated recent AI ideas (the Hopfield network, 2024 Physics Nobel, and Kolmogorov–Arnold Networks, 2024) into one detector that can also *explain* its warning.

## Why this matters (impact)
- Heat waves are intensifying; heat stroke kills outdoor workers, farmers, athletes, soldiers and the elderly — and it is **largely preventable if caught early** (heat exhaustion → heat stroke).
- Standard core-temperature measurement is invasive; most at-risk people have **no monitoring at all**.
- A low-cost early-warning wearable is a real, human "this could save my dad / a farmer in my district" story — easy to convey to a non-technical evaluator.

## Why it's novel & publishable (the gap — verified June 2026)
- **KAN + Hopfield memory** is unpublished in any domain (the core method novelty).
- **No KAN applied to heat stress / core-temperature / thermal strain**; **no associative-memory anomaly framing** for heat stroke either. → Double novelty gap.
- Strong baselines already exist to compare against (ECTemp™ core-temp algorithm; 2025 deep-learning core-temp models) — which *strengthens* the paper.

## Contributions (what the paper claims)
1. **Novel architecture:** first hybrid of a KAN feature encoder with a Modern Hopfield memory of "normal" patterns for anomaly detection (HopKAN).
2. **New application:** first use of KAN and of associative-memory anomaly detection for wearable heat-strain / heat-stroke early warning.
3. **Interpretable warning:** visualize which physiological driver (rising heart rate, falling SpO₂, skin temperature, or ambient heat index) triggered the alert.
4. **Real-time edge demo + public-dataset benchmark**, plus ablations.

## Method (pipeline)
Per time window, inputs = heart rate (+ HRV), **blood-oxygen saturation (SpO₂)**, skin/body temperature, ambient temperature + humidity (→ heat-index / WBGT proxy), optional motion.
1. Feature window **x** → **KAN encoder** → latent **z**.
2. Fill a **Modern Hopfield memory** with latent vectors of *normal / low-strain* thermoregulation.
3. At inference, **query** the memory with **z**; retrieve the closest normal pattern.
4. **Anomaly score** = energy / distance between **z** and the retrieved pattern.
   - Body coping normally → low score. Body sliding into heat strain → no good match → high score → **early alarm**.
5. **Labels for evaluation** via the **Physiological Strain Index (PSI)** (computed from core temp + heart rate) or an estimated-core-temp threshold — so we can measure detection *and lead time*.

## Baselines
Rule/threshold (heat-index or PSI cutoff) · Isolation Forest · One-Class SVM · Autoencoder · plain MLP · **plain KAN** (ablation) · XGBoost (supervised reference) · ECTemp-style core-temp estimate + threshold.

## Metrics (rare, imbalanced events — NOT plain accuracy)
PR-AUC (primary) · ROC-AUC · Recall @ low false-positive rate · **Lead time** (how many minutes earlier it warns vs a fixed threshold) ← strong, intuitive figure · F1 · confusion matrix.

## Dataset (honest plan)
No single perfect public "heat-stroke" dataset exists — so:
- **Primary:** open wearable physiological datasets during exertion / heat exposure (e.g., 2025 acute-stress + exercise wearable dataset; occupational heat-stress biosensor data; treadmill/cycling core-temp datasets with HR + skin temp + rectal-temp reference). Derive strain labels via PSI.
- **Plan B / bonus novelty:** collect a small **pilot dataset with our own HeatGuard hardware** (volunteer exercise sessions in warm conditions) — own data is itself a publishable contribution.

## Hardware (cheap, "for namesake") — Bill of Materials (~₹1,300–1,600)
| Part | Role | ~Cost |
|---|---|---|
| ESP32 dev board | MCU + Wi-Fi streaming | ₹400 |
| MAX30102 **pulse oximeter** | Heart rate **+ blood oxygen (SpO₂)** | ₹300 |
| MLX90614 (IR) or MAX30205 | Skin/body temperature | ₹300–500 |
| DHT22 | Ambient temp + humidity (heat index) | ₹150 |
| Buzzer + LED + 0.96" OLED | Local alert + display | ₹200 |

**Architecture:** Sensors → ESP32 → stream to laptop → HopKAN scores each window → if heat-strain anomaly, buzzer + OLED "HEAT RISK" + dashboard alert. (Training/benchmark offline; hardware does live inference for the demo.)

## The demonstration (what you SHOW at reviews / viva)
Safe and reproducible: **warm the body-temp sensor** (hand/warm pack) and a small heat source near the ambient sensor to push the heat index up, with elevated heart rate → HopKAN flags a heat-strain anomaly → buzzer sounds, OLED shows "HEAT RISK", dashboard highlights *why* (e.g., "skin temp + ambient heat index broke the normal pattern"). No risk to anyone.

## Stack
Python · PyTorch · `pykan`/`efficient-kan` · `hflayers` (Modern Hopfield) · scikit-learn · pandas · matplotlib · Arduino/ESP-IDF firmware. All free / Colab-friendly.

## Timeline (3–5 weeks)
- **W1:** Dataset + EDA + PSI strain-labeling + metric pipeline + baselines (Isolation Forest, Autoencoder, rule). Order/assemble hardware. → *Review 1.*
- **W2:** Build KAN encoder + Hopfield memory; first end-to-end scores. Firmware streaming.
- **W3:** Tune (β, memory size, threshold) + full benchmark + ablation; integrate live hardware. → *Review 2.*
- **W4:** Interpretability + lead-time analysis + live demo; optional pilot data collection.
- **W5 (buffer):** Write paper (IEEE/Springer format) + slides. → *Review 3 + viva.*

## Candidate venues (student-friendly)
Regional IEEE conferences (ICCCNT, ICACCS, INDICON, etc.) · Springer LNNS/AISC proceedings · institutional/national student conferences. *(Verify KAN-heat-stress prior art before submission.)*

## Honest risks & mitigations
- **Dataset match** is the main constraint → use exertion/heat datasets + PSI labels, and collect a small pilot set with our own hardware.
- **Skin temp ≠ core temp** → we estimate *strain*, we do not diagnose; frame as a **screening / early-warning aid, NOT a certified medical device** (state this in paper + demo).
- **Cheap-sensor noise** → signal smoothing/filtering (adds a methods paragraph).
- **Novelty = the combination + application**, not raw accuracy → frame accordingly.

## Course-outcome mapping
CO3 (supervised learning) · CO4 (clustering / unsupervised framing) · CO5 (deep-learning model design). Touches Unit II (uncertainty), Unit IV (anomaly detection), Unit V (neural networks).
