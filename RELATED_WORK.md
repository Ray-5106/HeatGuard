# Related Work — Detecting the Early Heat-Strain Window

_For the HeatGuard (HopKAN) paper. Last updated: 2026-06-21._

Scope: methods that detect / predict heat strain (the heat-exhaustion → impending-heat-stroke window) from environmental and/or wearable physiological signals. Grouped into five families, each with representative works, what they do, and limitations. Ends with a gap analysis positioning HopKAN.

---

## Family 1 — Environmental & physiological strain *indices*
Rule/formula-based scores, the classical occupational-safety approach.

- **WBGT (Wet Bulb Globe Temperature)** and **Heat Index / UTCI** — environment-only "how hot it feels" standards used for work/rest guidelines. Simple, but ignore the individual's body response.
- **Physiological Strain Index (PSI)** — Moran et al. (1998): combines **rectal temperature + heart rate** into a 0–10 scale; the most widely used physiological heat-strain index. Variants: Buller's adaptive upper-limit modification; **Perceptual Strain Index (PeSI)** using perceived exertion + thermal sensation.

**Limitations:** PSI requires **core temperature**, which means an invasive rectal probe or an ingestible telemetry pill — impractical for everyday wearables. Indices are **population-level threshold rules**, not personalized, and a 2021 study showed PSI **does not reliably identify individuals** approaching their thermal-tolerance limit. They are reactive (score *now*), not predictive, and not learned from data.

## Family 2 — Non-invasive **core-temperature estimation** (the dominant wearable approach)
Estimate core temperature from heart rate (and sometimes skin temp), then apply a threshold.

- **ECTemp™** (Buller et al., 2013): an **extended Kalman filter** mapping sequential HR → core temp. Validated on 52,000+ observations / 83 subjects (bias −0.03 ± 0.32 °C); later updated with a sigmoid curve and age/fitness adjustments.
- **Kalman-filter variants** using skin temperature + heat flux + HR; a **residual-compensated adaptive Kalman filter** (2025).
- **Deep-learning estimators (2025):** a **conformal deep-learning** model (≈0.29 °C error, ~12× better calibrated uncertainty than ECTemp, 140k+ measurements); an **LSTM–Kalman hybrid** (RMSE 0.31 °C from HR alone); practical DL models for workers.

**Limitations:** these solve a **regression** problem (predict a temperature) and still need a **separate threshold/index** to declare risk. They are **supervised** — they need gold-standard core-temp labels (rectal/pill) to train. They are **black boxes** (no per-signal explanation) and are **not framed as anomaly/event detection**. None use associative memory or KAN.

## Family 3 — Supervised **machine-learning** heat-strain prediction
Classify/forecast strain from features.

- **Feature-importance ML** (Random Forest, XGBoost, SVR, MLP) forecasting personal heat strain from environment + body composition (≈1,417 records); top features: dry-bulb & radiant temperature, humidity, body fat.
- **Climate-informed ML** (Logistic Regression, RF, LSTM, Bi-LSTM, **Transformer**) on 52,846 records / 2,300 patients; Transformer ≈92.7% accuracy.

**Limitations:** require **labeled outcomes** (strain/illness), which are scarce and ethically hard to collect for *actual* heat stroke; mostly **black-box**; trained on population datasets, weak personalization; classification framing needs examples of the dangerous class.

## Family 4 — Commercial / operational wearables
Closed-source products used in industry/military/sport.

- **Kenzen** armband — core temp, HR, **sweat rate (L/hr)**, real-time alerts.
- **SlateSafety BAND V2** — HR, core temp, exertion, VO₂; work/rest automation.
- **Equivital eq02+** — ECG, HR, respiration, skin & core temp.
- **Zephyr BioHarness** — HR, accelerometry, estimated core temp.

**Limitations:** **proprietary, closed algorithms** (largely threshold/PSI-based), **expensive**, **not interpretable or reproducible** for research, and no published use of associative-memory or KAN methods. Not accessible to a student/open-science project.

## Family 5 — Unsupervised / **anomaly-detection** on physiological wearables (adjacent field)
Established for *general* health, but **not** specialized to heat strain.

- **Autoencoder reconstruction** models (DAGMM, OmniAnomaly, **USAD**, MSCRED) for general health/time-series anomalies.
- **VAE-BiLSTM** for heart-rate anomaly detection; **LC-LSTM-DAE** early-warning from raw wearable data; transformer-based **unsupervised** early detection of infection from wearables ("AI on the Pulse").
- Rationale repeatedly stated in this literature: labeled deterioration data is scarce, so **unsupervised, learn-the-normal anomaly detection** is the practical path.

**Limitations / opportunity:** this one-class framing is proven for general health **but essentially unused for heat strain**, and **never** with a **Hopfield associative memory** or a **KAN** encoder. This is the opening.

## Public datasets (for benchmarking)
- **Wearable Physiological Signals under Acute Stress and Exercise Conditions** (Nature *Scientific Data*, 2025; PhysioNet): Empatica E4, 36 subjects — **EDA (sweat), skin temperature, blood-volume-pulse → HR/HRV, accelerometry**, during stress + aerobic/anaerobic exercise. **Best fit** — it contains almost exactly our sensor suite (incl. sweat) and exertion as a strain proxy.
- **PhysioNet** temperature topic index (additional core/skin-temp datasets).
- Occupational/military treadmill–cycling protocols with rectal-temp reference + HR + skin temp (often partially restricted).
- **TherLiD** (infrared vs contact temperature, MIMIC-IV/eICU) — for sensor-calibration context.

---

## Gap analysis — where HopKAN sits

| Approach | Needs invasive core temp? | Needs labeled danger examples? | Interpretable? | Heat-specific anomaly framing? | Open / reproducible? |
|---|---|---|---|---|---|
| Indices (PSI/WBGT) | Yes (PSI) | No | Partly (formula) | No (threshold) | Yes |
| Core-temp estimation (Kalman/DL) | For training labels | Yes (regression labels) | No | No | Mixed |
| Supervised ML | No | **Yes** | Usually no | No | Mixed |
| Commercial wearables | Estimated | n/a | **No (closed)** | No | **No** |
| Unsupervised anomaly (general) | No | **No** | Sometimes | **Not for heat** | Yes |
| **HopKAN (ours)** | **No** | **No (one-class, learns normal)** | **Yes (KAN curves)** | **Yes** | **Yes** |

**Positioning statement (for the paper intro):**
Existing heat-strain detection either depends on invasive core-temperature measurement (PSI), reduces the problem to supervised core-temperature regression that still needs a threshold (Kalman/ECTemp and recent deep-learning estimators), or uses black-box supervised classifiers that require scarce labeled heat-illness outcomes; commercial monitors add closed, threshold-based alerts. Unsupervised anomaly detection is well established for general health monitoring but has not been specialized to heat strain, and never with associative memory or Kolmogorov–Arnold networks. **HopKAN** addresses this gap: a one-class, **learn-the-normal** detector (no labeled heat-illness events needed) that is **interpretable** (KAN learnable-function encoder) and **memory-based** (Modern Hopfield retrieval as the anomaly score), operating on multi-signal wearable data **including sweat (EDA)**, and framed explicitly as **early-warning event detection** rather than core-temperature regression.

---

## Key references (verify/expand before submission)
- Moran et al., *A Physiological Strain Index to Evaluate Heat Stress* — https://apps.dtic.mil/sti/tr/pdf/ADA365451.pdf
- PSI reliability critique (Eur J Appl Physiol, 2021) — https://link.springer.com/article/10.1007/s00421-021-04642-3
- Wearable monitoring for thermal-work strain (J Appl Physiol, 2017) — https://journals.physiology.org/doi/full/10.1152/japplphysiol.00353.2017
- ECTemp / HR→core-temp algorithm — https://pmc.ncbi.nlm.nih.gov/articles/PMC9256956/
- Kalman filter from skin temp + heat flux + HR — https://www.sciencedirect.com/science/article/abs/pii/S0010482518301343
- Residual-compensated adaptive Kalman filter (2025) — https://www.sciencedirect.com/science/article/pii/S0208521625000762
- Conformal deep learning for core temp (Nature Comms Eng, 2025) — https://www.nature.com/articles/s44172-025-00548-6
- Practical DL core-temp model for workers — https://www.sciencedirect.com/science/article/abs/pii/S0306456525000361
- Forecasting personal heat strain, feature importance (ESWA, 2024) — https://www.sciencedirect.com/science/article/pii/S0952197624006651
- Real-time core temp from wearable HR (Building & Environment, 2026) — https://www.sciencedirect.com/science/article/pii/S0360132326001745
- AI on the Pulse — real-time wearable anomaly detection (arXiv, 2025) — https://arxiv.org/html/2508.03436v1
- VAE-BiLSTM heart-rate anomaly detection — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10294855/
- Wearable Physiological Signals under Acute Stress and Exercise (Nature Sci Data, 2025) — https://www.nature.com/articles/s41597-025-04845-9
- PhysioNet temperature datasets — https://physionet.org/content/?topic=temperature
