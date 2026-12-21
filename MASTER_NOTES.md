# HeatGuard (HopKAN) — Master Project Notes

**Course:** CS 4511 — Intelligent Computing using ML (Theory + Project), III Year, V Semester
**Institution:** Chennai Institute of Technology
**Student:** Vision (Rayhan)
**Goal:** A unique, useful, *publishable* ML project built around a Nobel-grade / groundbreaking idea, with a small hardware module. **Ambition escalated (2026-06-21): aim for the highest grade/venue reachable as a student** — top-project grade + a top-venue *workshop* or strong biomedical conference, not a regional student track as the ceiling. See §14.
**Last updated:** 2026-06-21

> This file is the single, complete record of everything discussed in the planning conversation — the journey, the reasoning, the research findings (with citations), the locked decisions, and the open items. If a session is lost, start here.

---

## 0. TL;DR — Current locked state

- **Method (the novelty):** **HopKAN** — a hybrid anomaly detector fusing a **Kolmogorov–Arnold Network (KAN)** encoder with a **Modern Hopfield Network** associative memory. The Hopfield memory stores "normal" patterns; retrieval error = anomaly score. KAN provides an *interpretable* feature encoder. **This fusion is unpublished in any domain.**
- **Use case (the application):** **HeatGuard** — a low-cost **wearable heat-stroke early-warning system**. Learns a person's *normal thermoregulation* and alarms when the body slides toward heat strain / impending heat stroke.
- **Why this pairing:** high human impact + small hardware "for namesake" + a genuine method-level novelty gap (no KAN and no Hopfield has been applied to heat strain) + a safe, dramatic live demo.
- **Honest novelty status after literature check:** The *application* (wearable + anomaly detection for early heat stroke) already has a precedent (Yaldiz et al., 2023, autoencoder-based). So novelty is now framed at the **method level**: a new, interpretable, memory-based architecture, benchmarked against that existing approach. Still publishable for a student venue.
- **Ambition (locked 2026-06-21):** aim highest reachable — top-project grade + a top-venue *workshop* (NeurIPS/ICML on time-series / ML-for-health / interpretability) or strong biomedical conference (IEEE BHI / BSN / EMBC). Elevate via a *principled* fusion framing + method-first positioning. Full plan in §14.
- **Deliverables in this folder:** `PAPER_PROPOSAL.md` (one-page proposal), `RELATED_WORK.md` (literature survey), `PROGRESS.md` (session log), this `MASTER_NOTES.md`.
- **Next steps (not yet done):** write the principled-fusion argument + method-first reframe (§14); reposition `PAPER_PROPOSAL.md`/`RELATED_WORK.md` around method-level novelty + 4-rung ladder; pick 1–2 cross-domain validation datasets; build a ranked, dated venue map; build starter Colab notebook (Empatica E4); draft ESP32 firmware + wiring.

---

## 1. Course context & constraints

From the CS 4511 syllabus poster:
- **Structure:** Theory + Project course, 60 periods, 5 units. L-T-P-C = 3-0-2-4.
- **Units:** (I) Intro to Intelligent Computing / AI search; (II) Probabilistic Reasoning & Uncertainty / Bayesian; (III) ML Fundamentals (regression, SVM, trees, RF); (IV) Advanced ML & Ensembles (bagging, boosting, clustering, KNN, GMM, EM, **anomaly detection**); (V) Deep Learning & Applications (NN, CNN, etc.).
- **Course outcomes:** CO1 apply AI; CO2 analyze probabilistic reasoning; CO3 implement supervised learning; CO4 apply clustering; CO5 design deep-learning models.
- **Tools:** Python, Jupyter, Google Colab, MATLAB.
- **Assessment:** IA1/IA2/IA3 + activities (theory, 50) + **Project: Review 1 / Review 2 / Review 3 / Model Viva / Project Report (50)** + End-Sem. → Reviews, viva, and a written report are graded, so a strong **demo** and a clean **paper** both matter.
- **Example project list on poster:** Smart Home AI, Disease Detection, Data Clustering, Fault Detection, Medical Imaging, Credit Fraud Detection, Drowsiness Detection, Energy Prediction, Crop Classification, etc.

**Student's stated constraints / wishes (across the conversation):**
- Compute: Google Colab / free GPU.
- Timeline: medium, 3–5 weeks.
- Wants: **unique + doable + clear, useful use case**, with a **"wow" / groundbreaking** (Nobel-inspired) hook.
- Mostly software, with **a little hardware "for namesake."**
- **Professor is not a deep subject expert** — she expects something *useful and unique that can be put in a research paper*. → Bar is "useful + novel + paper-shaped," not "beat state-of-the-art."
- **Goal escalated to: actually submit to a venue** (IEEE/Springer student conference). → Novelty must be *verifiable* (a reviewer will check prior art).
- Wanted the use case to be **more unique and impactful to people**, and to **include hardware**.

---

## 2. The decision journey (chronological log of options considered)

### 2.1 Starting point
- Pre-existing direction (from earlier progress files): **Modern Hopfield Network for Anomaly / Fraud Detection** — store "normal" transactions in Hopfield memory; retrieval error flags fraud. Baselines: Autoencoder, Isolation Forest, XGBoost. Metrics: PR-AUC, ROC-AUC.
- Even earlier idea (rejected): IoT Predictive Maintenance + Digital Twin (Raspberry Pi, sensors, XGBoost, ReactJS, Blender) — judged too hardware/cloud-heavy and not novel enough.

### 2.2 Brainstorm of Nobel-inspired / groundbreaking ideas
Researched and shortlisted (uniqueness × doability):
- **Modern Hopfield Network** (2024 Physics Nobel — Hopfield) — associative-memory anomaly detection.
- **Boltzmann / RBM** (2024 Physics Nobel — Hinton) — generative / anomaly / recommender.
- **Kolmogorov–Arnold Networks (KAN)** (2024 breakthrough, MIT) — interpretable MLP alternative. ← the fresh "wow" ingredient.
- **AlphaFold / ESM-2 protein embeddings** (2024 Chemistry Nobel) — protein property prediction.
- **Physics-Informed Neural Networks (PINNs)** — solve PDEs with NNs.
- **Quantum ML** (variational quantum classifier / quantum Boltzmann) — novel paradigm, higher risk.

### 2.3 Key research finding — "KAN applied to a domain" is already saturated
Checked novelty per domain; **plain "KAN on X" is already published** for:
- Fraud (multiple 2024–25 papers), medical tabular (heart disease, diabetes, interpretable clinical KAN), energy load forecasting (many), bearing fault / predictive maintenance, water quality, network intrusion, time-series anomaly (KAN-AD, ICML 2025).
→ Conclusion: **the domain alone can't be the novelty.** The **method** must be novel.

### 2.4 The novelty that survived: KAN + Hopfield fusion
- KAN combined with graph (GraphKAN), CNN, LSTM all exist — but **KAN fused with a Hopfield associative memory does not appear in the literature.** → This is the core, defensible novelty.

### 2.5 Adding hardware "for namesake"
- Fraud has no natural hardware → pivoted to **sensor-based anomaly detection** (same HopKAN method, sensor input).
- First hardware idea: **predictive maintenance** (ESP32 + vibration sensor on a motor). Rejected by student as not impactful *to people*.

### 2.6 Pivot to high human-impact + hardware
Options considered:
- **Sleep apnea / breathing-anomaly monitor** (MAX30102 SpO₂) — huge impact (~1B affected, ~80% undiagnosed), clean double-novelty gap (no KAN, no Hopfield), safe "hold-breath" demo. Strong runner-up.
- **Epileptic seizure wristband** — high impact, but **KAN-EEG (2025) already exists**, and demo is awkward.
- **Heat-stress / heat-stroke wearable** ← **CHOSEN.** Climate-relevant, kills outdoor workers/farmers/elderly, preventable if caught early, cheap sensors, safe dramatic demo, verified novelty gap.

### 2.7 Refinements
- **Added pulse oximeter / SpO₂** as a feature — free, because the MAX30102 already measures it.
- **Added sweat sensing (GSR/EDA)** after deep-diving heat-stroke physiology (see §4).
- Reframed honestly: device does **early-warning of heat strain**, it does **not diagnose** heat stroke (needs core temp + CNS assessment).

---

## 3. The method — Hopfield & KAN explained in depth

### 3.1 Modern Hopfield Network ("a memory that recognizes")
- **Classical Hopfield (1982, Nobel 2024):** associative memory — store patterns, recall the closest one from a noisy/partial cue. Limit: tiny capacity (~0.14 × #neurons).
- **Modern Hopfield (Ramsauer et al., 2020, "Hopfield Networks is All You Need"):**
  - **Exponential storage capacity.**
  - **One-shot retrieval** (converges in ~1 step).
  - **Mathematically equivalent to Transformer attention:** update rule ≈ `softmax(β · query · patternsᵀ) · patterns`. **β** (inverse temperature) controls retrieval sharpness (lock onto one memory vs. blend several).
- **Use for anomaly detection:** store *normal* patterns. Query with a new sample → if it retrieves a close match (low energy / high similarity) it's normal; if no good match (high energy) → **anomaly**. The mismatch *is* the anomaly score.

### 3.2 Kolmogorov–Arnold Network (KAN) ("a transparent neural net")
- Standard **MLP:** fixed activation functions on the neurons, learns weights (numbers) on the edges → black box.
- **KAN (Liu et al., 2024):** built on the **Kolmogorov–Arnold representation theorem** (any multivariate function = sums of univariate functions). Puts a **learnable 1-D function (spline) on every edge**; neurons just sum.
- **Consequences we exploit:**
  - **Interpretable:** each edge is a curve you can *plot*; can even snap to symbolic formulas.
  - **Good at nonlinear scientific/physiological relationships** with relatively few parameters.
  - Trade-off: can be slower to train than an MLP; novelty/interpretability is the selling point, not raw accuracy.

### 3.3 How they fit HeatGuard (the synergy)
1. **KAN = "smart senses":** each time-window of sensor readings → KAN encoder → latent vector **z**. Because every KAN edge is a visible curve, this is also where **interpretability** comes from (which signal's curve drove the alert).
2. **Hopfield = "memory of healthy":** fill memory with KAN latents of *normal/low-strain* states. Each new window queries the memory; **anomaly score = distance/energy** between **z** and the retrieved normal pattern.
3. **Why clever (viva soundbite):** *"KAN gives an interpretable view of the body's signals; the Hopfield network remembers what 'healthy' looks like and raises an alarm the moment the body stops matching — an explainable early-warning system that learns from normal data alone."*
4. **Honest nuance:** you don't *strictly* need KAN+Hopfield for accuracy (an autoencoder could detect anomalies too). The defense is the *combination of strengths*: interpretability (KAN) + memory-based, few-shot detection (Hopfield) + novelty of fusing two landmark 2024 ideas.

---

## 4. The use case — heat stroke (clinical grounding)

### 4.1 What it is
- **Heat stroke = core body temperature > 40 °C (104 °F) + central-nervous-system dysfunction** (confusion, ataxia, slurred speech, seizures, collapse). Medical emergency; the CNS part separates true heat stroke from milder illness (cerebellum hit first → ataxia).

### 4.2 The progression (why "early warning" is the right target)
1. **Heat cramps** — cramps, heavy sweating. Mild.
2. **Heat exhaustion** — fatigue, dizziness, nausea, headache, fast HR, heavy sweating; temp rising but usually < 40 °C; mind still intact.
3. **Heat stroke** — temp crosses ~40 °C, thermoregulation collapses, CNS fails → organ damage, death if untreated.
→ HeatGuard targets the **exhaustion → impending-stroke window**, alarming *before* the threshold.

### 4.3 Two types (key to the sweat question)
- **Classic heat stroke** — elderly/infants/ill, during heat waves, slow onset; often **hot, DRY skin (anhidrosis — sweating has failed).**
- **Exertional heat stroke** — young/fit (athletes, soldiers, workers), rapid onset during activity; often **still sweating heavily.**

### 4.4 Pathophysiology (one paragraph)
Thermoregulation is overwhelmed → circulatory failure (can't shed heat), direct heat cytotoxicity, systemic inflammation, endothelial (blood-vessel) injury, and coagulation cascade → multi-organ damage.

### 4.5 The sweat twist (important)
- **Sweating is NOT a reliable standalone sign.** Classic = dry skin (anhidrosis); exertional = profuse sweat. Doctors are warned not to rule out heat stroke just because someone is sweating.
- **Implication for HeatGuard:** sweat is valuable **not as a yes/no flag**, but as one more thread — the danger is sweat behaving *inconsistently* with everything else (temp + HR climbing while the cooling/sweat response stalls or mismatches). That multi-signal contradiction is exactly what the Hopfield "memory of normal thermoregulation" is built to catch — and makes the method look smarter than a threshold.

### 4.6 Honesty / framing
- HeatGuard is a **screening / early-warning aid, NOT a certified medical device.** It detects the early strain window; it cannot diagnose heat stroke (which needs core temp + CNS assessment). State this explicitly in the paper and demo.

---

## 5. Parameters

### 5.1 Input parameters (measured by the wearable)
| Parameter | Sensor | Unit | Relevance |
|---|---|---|---|
| Heart rate (HR) | MAX30102 | bpm | Rises ~33 bpm per 1 °C core-temp increase |
| Heart-rate variability (HRV) | MAX30102 (pulse intervals) | ms | Drops under physiological strain |
| Blood oxygen (SpO₂) | MAX30102 (pulse oximeter) | % | Can fall in severe heat illness |
| Skin / body temperature | MLX90614 (IR) or MAX30205 | °C | Climbs as body overheats |
| Ambient temperature | DHT22 | °C | Environmental heat load |
| Ambient humidity | DHT22 | % RH | Blocks sweat evaporation — key driver |
| **Sweat / skin conductance (GSR/EDA)** | Grove GSR | µS | Sweat-gland activity; its breakdown is a danger pattern |
| Motion / activity *(optional)* | MPU6050 | g | Exertion context + artifact rejection |

### 5.2 Derived parameters (computed)
- **Heat Index / WBGT proxy** (from ambient temp + humidity).
- **Physiological Strain Index (PSI)** (from HR + temp) — also used to *label* danger states for evaluation.
- **Estimated core body temperature** (from HR, ECTemp-style).
- **Skin-to-ambient temperature gradient.**
- **Per-window trends** — mean, std, and *slope* of HR/temp/SpO₂ (rate of change often more telling than absolute value).

### 5.3 Model parameters / hyperparameters (the ablation knobs)
- **KAN:** layers/width · **grid size G** (spline detail) · spline order k (e.g. cubic=3) · grid range · sparsity regularization λ · latent dimension (output to Hopfield).
- **Hopfield:** **β** (retrieval sharpness — most important) · memory size (# stored normal patterns) · pattern dimension · update steps (usually 1).
- **Detector/pipeline:** window length (30–60 s) · overlap/stride · sampling rate · **anomaly threshold** (from target FPR) · **alarm persistence** (consecutive abnormal windows before buzzing — kills false alarms).
- **Training:** learning rate · optimizer · epochs · batch size · train-on-normal-only split.
- **Headline ablation figures:** β, memory size, KAN grid size G.

---

## 6. Hardware ("for namesake") & demo

### 6.1 Bill of materials (~₹1,600–2,100 incl. GSR)
| Part | Role | ~Cost |
|---|---|---|
| ESP32 dev board | MCU + Wi-Fi streaming | ₹400 |
| MAX30102 pulse oximeter | HR + SpO₂ | ₹300 |
| MLX90614 (IR) or MAX30205 | Skin/body temperature | ₹300–500 |
| DHT22 | Ambient temp + humidity | ₹150 |
| Grove GSR module | Sweat / skin conductance | ₹300–500 |
| Buzzer + LED + 0.96" OLED | Local alert + display | ₹200 |

### 6.2 Architecture
`Sensors → ESP32 → stream to laptop → HopKAN scores each window → if heat-strain anomaly: buzzer + OLED "HEAT RISK" + dashboard alert.`
(Training/benchmark offline; hardware does live inference for the demo.)

### 6.3 Live demo (safe, reproducible)
Warm the body-temp sensor (hand / warm pack) + a heat source near the ambient sensor to push the heat index up, with elevated HR → HopKAN flags a heat-strain anomaly → buzzer + OLED + dashboard shows *why* (e.g., "skin temp + heat index broke the normal pattern"). No risk to anyone. Strong viva moment. The **lead-time** figure (minutes of early warning) is the most intuitive result for a non-technical panel.

---

## 7. Related work (5 families) — see `RELATED_WORK.md` for full detail

1. **Strain indices (PSI, WBGT, Heat Index):** PSI (Moran 1998) blends core temp + HR (0–10). Needs invasive core temp; population-level threshold; 2021 study shows PSI unreliable for individuals.
2. **Core-temp estimation from HR (dominant wearable route):** ECTemp™ (Buller 2013, Kalman filter); 2025 deep-learning versions (~0.29 °C error). But: supervised regression, needs a threshold on top, black box.
3. **Supervised ML prediction:** RF/XGBoost/LSTM/Transformer (one study ~93%). Needs labeled danger examples (scarce); black box.
4. **Commercial wearables:** Kenzen, SlateSafety, Equivital, Zephyr. Closed, expensive, threshold-based, not reproducible.
5. **Unsupervised anomaly detection on wearables (adjacent):** autoencoders (USAD, OmniAnomaly), VAE-BiLSTM, etc. Proven for general health; **not specialized to heat strain, never with Hopfield or KAN.** ← the opening.

---

## 8. Novelty check (the critical literature verification)

**Method (general):**
- KAN + anomaly detection exists (KACNet 2025; KAN-AD 2024).
- Hopfield + outlier detection exists (AROHNN 2023).
- **KAN + Hopfield fusion: NOT found anywhere.** ← core novelty.

**Application (heat domain) — important findings:**
- **Yaldiz et al. (2023, IEEE JBHI):** "Early Prediction of Impending Exertional Heat Stroke With Wearable Multimodal Sensing and **Anomaly Detection**." HR + accelerometry → compressed representations → anomaly detection; predicted impending EHS **33–69 min before collapse** (US Army Rangers). → **The wearable + anomaly-detection-for-heat-stroke concept is already published.** This becomes our **primary baseline**, not a novelty we can claim.
- **Chen et al. (2017):** wearable heat-stroke device using **GSR + HR + body temp + fuzzy logic** + alert. → even the hardware+sweat concept exists.
- **Shakerian et al. (2021):** wristband + supervised learning for construction heat strain (~92%).

**KAN-alone / Hopfield-alone in the heat domain — verified ABSENT:**
- No paper applies **KAN** to heat stroke / heat strain / core temp.
- No paper applies **Hopfield** to heat stroke / heat strain.
- The heat field uses fuzzy logic, supervised ML/ridge regression, and autoencoder-based anomaly detection — **never KAN or Hopfield.**

**Therefore the standing novelty (3 stacked layers):**
1. First to apply **KAN** to heat-strain detection.
2. First to apply **Hopfield** (associative memory) to heat-strain detection.
3. First to **fuse** KAN + Hopfield (anywhere).

**Repositioned contribution statement:** *Not* "first to use anomaly detection for heat stroke" (Yaldiz did that). Instead: *"a novel, interpretable, memory-based architecture (KAN encoder + Hopfield retrieval) for early heat-strain detection, benchmarked against the existing reconstruction/autoencoder approach, offering comparable-or-better early-warning lead time **with interpretability** on low-cost hardware."*

**The 4-rung benchmark ladder (turns prior art into ablations):**
- Baseline A: existing autoencoder/reconstruction approach (Yaldiz stand-in) + Isolation Forest / One-Class SVM.
- Baseline B (mini-contribution): plain KAN detector — untried in heat domain.
- Baseline C (mini-contribution): plain Hopfield detector — untried in heat domain.
- **Main method: KAN + Hopfield fusion** — the headline.

**Tooling note:** Novelty checked via Consensus (academic search) + general web search. Google Scholar was **not** directly searchable (no browser connected; Scholar blocks scrapers). To fully satisfy a Scholar check, run these manually:
- `scholar.google.com/scholar?q="Hopfield"+"Kolmogorov-Arnold"`
- `scholar.google.com/scholar?q=Kolmogorov-Arnold+network+heat+stroke`
- `scholar.google.com/scholar?q=wearable+anomaly+detection+exertional+heat+stroke`
- `scholar.google.com/scholar?q=Hopfield+network+heat+stress+anomaly`

---

## 9. Paper plan (see `PAPER_PROPOSAL.md` for full version)

- **Working title:** *HeatGuard: An Interpretable Wearable Heat-Stroke Early-Warning System Combining Modern Hopfield Associative Memory with Kolmogorov–Arnold Networks.*
- **Contributions:** (1) novel KAN+Hopfield architecture (HopKAN); (2) first KAN/associative-memory application to heat strain; (3) interpretable warning (which driver fired); (4) real-time edge demo + public-dataset benchmark + ablations.
- **Method pipeline:** sensor window → KAN encoder → latent z → Hopfield memory of normal → retrieval/energy = anomaly score → sustained high score = early alarm. Eval labels via PSI / estimated-core-temp threshold.
- **Baselines:** rule/threshold (heat index, PSI) · Isolation Forest · One-Class SVM · Autoencoder (Yaldiz-style) · plain MLP · plain KAN · plain Hopfield · XGBoost (supervised ref).
- **Metrics:** PR-AUC (primary) · ROC-AUC · recall@low-FPR · **lead time** · F1 · confusion matrix.
- **Dataset:**
  - **Primary:** "Wearable Physiological Signals under Acute Stress and Exercise Conditions" (Nature *Scientific Data*, 2025; PhysioNet) — Empatica E4: **EDA (sweat), skin temp, BVP→HR/HRV, accelerometry**, during exercise. Best fit (matches our sensor suite incl. sweat). Define strain labels via PSI.
  - **Plan B / bonus:** collect a small pilot dataset with our own hardware (own data = extra contribution).
- **Timeline (3–5 wks):** W1 data+EDA+PSI labels+metrics+baselines (Review 1); W2 KAN+Hopfield first scores + firmware; W3 tune+benchmark+ablation+hardware integration (Review 2); W4 interpretability+lead-time+live demo; W5 write paper+slides (Review 3 + viva).
- **Venues (revised — see §14):** *aim* = top-venue **workshop** (NeurIPS/ICML on time-series / ML-for-health / interpretability) or strong **biomedical conference** (IEEE BHI, IEEE BSN/EMBC). *Floor / safety net* = regional IEEE/Springer student tracks (ICCCNT, ICACCS, INDICON). Avoid top ML main track (trap: high cost, near-zero hit rate). Verify prior art per venue.
- **Course mapping:** CO3, CO4, CO5; Units II, IV, V.

---

## 10. Honest risks & mitigations
- **Application overlap (Yaldiz 2023):** reposition novelty to method level; use Yaldiz as the baseline. ✔ handled.
- **Dataset match:** no perfect public "heat-stroke" set → use exertion/heat datasets + PSI labels + optional own pilot data.
- **Skin temp ≠ core temp:** estimate *strain*, don't diagnose; "screening aid, not a medical device."
- **Cheap-sensor noise (incl. GSR):** signal smoothing/filtering (adds a methods paragraph).
- **Sweat is not a standalone sign:** use it as one signal among many (multi-signal pattern), not a flag.
- **Novelty = combination + application**, not raw accuracy → frame accordingly; interpretability is the differentiator vs. the autoencoder approach.

---

## 11. Open decisions & next steps
- [ ] Confirm repositioning to method-level novelty + 4-rung ladder; update `PAPER_PROPOSAL.md` and `RELATED_WORK.md` accordingly.
- [ ] (Optional) Run the Google Scholar passes manually (or connect Claude-in-Chrome so they can be run live).
- [ ] Build **starter Colab notebook**: load Empatica E4 dataset, compute PSI strain labels, set up metric pipeline, run Isolation Forest + Autoencoder baselines. (Review 1 material.)
- [ ] Draft **ESP32 firmware + wiring diagram**; order parts; assemble.
- [ ] Build the interactive demo dashboard (anomaly score + Hopfield retrieval + KAN curves).
- [ ] (Optional) Architecture diagram for slides.
- [ ] **Write the principled-fusion argument** (§14.4) into the method section — calibrated Hopfield energy (β→target FPR) + retrieval naming the closest stored normal pattern + KAN per-edge curves for signal attribution.
- [ ] **Method-first reframe** (§14.5): position HopKAN as a *general* interpretable anomaly detector; pick 1–2 cross-domain validation benchmarks (heat strain = flagship case study).
- [ ] **Add a calibration + interpretability evaluation** (quantify, don't just plot) — not only detection metrics.
- [ ] **Build a ranked, dated venue map** (bar + deadline + prior-art check per venue).

---

## 12. Key references
**Method:**
- Ramsauer et al. (2020), *Hopfield Networks is All You Need* — arXiv:2008.02217.
- Liu et al. (2024), *KAN: Kolmogorov–Arnold Networks* — arXiv:2404.19756.
- KAN-AD (2024), time-series anomaly detection — arXiv:2411.00278.
- KACNet (2025), KAN+CNN autoencoder anomaly detection — IEEE TGRS.
- AROHNN (2023), Hopfield-based outlier detection.

**Nobel context:**
- Nobel Prize in Physics 2024 — Hopfield & Hinton (neural networks / Boltzmann machines).
- Nobel Prize in Chemistry 2024 — Baker, Hassabis, Jumper (AlphaFold / protein design).

**Heat-stroke / heat-strain:**
- Yaldiz et al. (2023), *Early Prediction of Impending Exertional Heat Stroke...* — IEEE JBHI. **[primary baseline]**
- Chen et al. (2017), *Design and Development of a Wearable Device for Heat Stroke Detection* — Sensors (fuzzy logic, GSR+HR+temp).
- Shakerian et al. (2021), worker-centric wearable heat-strain assessment — Safety Science.
- Moran et al. (1998), Physiological Strain Index (PSI) — DTIC.
- PSI reliability critique (2021) — Eur J Appl Physiol.
- Buller et al. (2013), ECTemp™ HR→core-temp Kalman filter.
- Conformal deep learning for core temp (2025) — Nature Comms Engineering.
- Heat stroke pathophysiology — StatPearls / NCBI; Frontiers in Physiology (2025).
- **Dataset:** Wearable Physiological Signals under Acute Stress and Exercise Conditions (2025) — Nature Scientific Data / PhysioNet.

---

## 13. Plain-language pitch (for reviews / viva / non-technical audience)

**20-second pitch:** *"Imagine a wearable with a perfect memory of what your body looks like when it's coping fine with heat. The moment your heart rate, temperature, oxygen, and sweat start forming a pattern it doesn't recognize as normal, it warns you — early, before heat stroke hits. I build that 'memory' from two celebrated 2024 AI ideas — the Hopfield network (Physics Nobel) and Kolmogorov–Arnold Networks — and unlike most systems, mine can show you the reason it got worried."*

**Use case:** Heat waves are intensifying; heat stroke kills outdoor workers, farmers, athletes, and the elderly — and it's largely preventable if caught early. Most at-risk people have no monitoring (core-temp testing is invasive). A cheap wearable that learns *your* normal thermoregulation and warns at the heat-exhaustion stage — while there's still time to stop, hydrate, and cool — is a real, human, life-saving aid. The same engine generalizes to other "spot the abnormal" problems (intrusion detection, machine faults), showing the idea is bigger than one dataset.

---

## 14. Ambition & elevation strategy (the two-bar plan)

**Decided 2026-06-21:** aim for the highest grade/venue reachable as a student — *"aim for 100/10 to land 2/10."* Recalibrated below so the high aim is real, not just loud.

### 14.1 Two bars, opposite instincts, one shared spine
- **Bar 1 — college grade:** professors want a *wow* prototype — working hardware + a safe, reproducible live demo + a story they can retell to the department. Rewards drama, tangibility, polish.
- **Bar 2 — the paper (multi-stage review):** rewards the opposite — verifiable novelty, honest positioning vs prior art, ablations, reproducibility, no overclaiming.
- **Shared spine (~60% of the work):** the same HopKAN engine + lead-time result feeds both. Build engine + benchmark once (paper), then wrap it in firmware + dashboard (demo). One project, two presentation layers. Course Reviews 1/2/3 are the schedule that forces the paper's components out on time — scaffolding, not a competing obligation.

### 14.2 The aiming asymmetry (aim the two bars differently)
- Over-aiming the **grade** is cheap (worst case: more rigor than the panel needed) → aim it at the absolute ceiling (best-project / distinction).
- Over-aiming the **paper** is expensive (a desk-reject from a top venue burns months and teaches less than an acceptance one notch down) → aim *one notch below* the moonshot, where you can actually land.

### 14.3 Honest ceiling of the current scope
Three structural caps a tough reviewer will press:
1. Labels are **PSI proxies**, not real heat-stroke ground truth.
2. Dataset is **borrowed**, not ours.
3. Novelty is **"combination"** without a stated reason the fusion is *better by design*.

→ Fine at a regional student track; all three get hammered at a top venue. (1)–(3) are improvable. **Permanent cap:** you cannot ethically induce heat stroke → no true ground truth → the clinical claim is forever *"early-warning / screening aid,"* never *"diagnosis."* Stop claiming diagnosis and this stops being a weakness.

### 14.4 The elevation lever — make the fusion *principled*, not just novel
Reframe from "two 2024 ideas stuck together" to a coherent design argument:
- An autoencoder gives **one uninterpretable reconstruction scalar.**
- **HopKAN gives more, by construction:** a Hopfield **energy** score whose temperature **β** is *calibratable to a target false-alarm rate*; **retrieval that names which stored normal pattern** you stopped matching; and a **KAN encoder whose every edge is an explicit curve** that traces the alarm back to specific physiological signals.
- **Contribution sentence:** *"interpretable, memory-grounded, calibrated anomaly detection — with evidence it is better-calibrated / more interpretable than the autoencoder at equal detection performance."*
- This is the difference between a 2 and a 5+ on the venue scale. **Show it, don't assert it:** quantify calibration + interpretability, not just plot pretty curves.

### 14.5 The reframe that unlocks the venue ceiling — method-first
Position **HopKAN as a general interpretable anomaly detector**, with **heat strain as the flagship high-impact case study**, validated on **1–2 other anomaly benchmarks** to show it generalizes. Converts a niche *application* paper (small audience, capped venue) into a *method* paper (broad audience, higher ceiling) — same engine, wider room.

### 14.6 Where to actually aim
- **Moonshot (reachable):** a **workshop at a top venue** (NeurIPS / ICML workshop on time-series, ML-for-health, or interpretability) **or** a **strong biomedical conference** (IEEE BHI, IEEE BSN / EMBC). Prestigious, student-accessible, rewards novel + interpretable + not-necessarily-SOTA. **This is the "100."**
- **Trap to avoid:** top ML *main track* (NeurIPS / ICML / ICLR) — high cost, near-zero hit rate at this stage, less learning per month than a workshop acceptance.
- **Floor (safety net):** regional IEEE / Springer student track (ICCCNT, ICACCS, INDICON) — already cleared by the base project. Even the "2/10" outcome from the moonshot lands well above this.

### 14.7 Work this implies (mirrored into §11)
- Write the principled-fusion argument (14.4) into the paper's method section.
- Pick 1–2 cross-domain validation datasets for the method-first framing (14.5).
- Add a calibration + interpretability evaluation, not just detection metrics.
- Build a ranked, dated venue map (bar + deadline + prior-art check per venue).

---

## 15. Locked decisions — session 2 (2026-06-21): the contribution claim + the label protocol

Two cruxes from §14.3 were pressure-tested and resolved. They form **one coherent story**, not two fixes: *"a calibrated, interpretable, jointly-trained memory-based detector that buys early-warning lead time — proven not to be label leakage."* Making lead-time the headline (Crux 2) is exactly what licenses not claiming accuracy (Crux 1).

### 15.1 Crux 1 RESOLVED — what HopKAN actually claims
**Locked claim:** an **interpretable, calibrated, end-to-end-trained memory-based anomaly detector** — NOT a more accurate one. Detection performance is claimed only at **parity** with the autoencoder/OCSVM baselines; never as "we beat SOTA." Claiming accuracy loses to one reviewer question; claiming + *measuring* the three properties below wins.

**The principled rationale (answers "why not k-NN / OCSVM / autoencoder?"):**
1. **Hopfield retrieval is differentiable** → KAN encoder + associative memory train **jointly, end-to-end**. k-NN cannot. This is the specific design reason Hopfield belongs (not just "a 2024 idea").
2. **β = calibration knob** → operating point set directly to a target false-alarm rate, no post-hoc threshold sweep.
3. **Retrieval names the closest stored "normal" pattern** → free instance-level explanation; autoencoder gives one opaque scalar.

**Two claims MUST become numbers (or it's still assertion):**
- **Calibration (measure it):** set β to a target FPR on validation → plot nominal-vs-realized FPR at test (reliability curve / ECE). A column competitors literally cannot fill without a threshold sweep.
- **Interpretability via FAITHFULNESS, not plots:** on an alarm, the explanation blames signal X → **perturb X and show the anomaly score collapses far more than perturbing a random signal.** Quantitative faithfulness metric.

**Consequence — KAN is on probation:** the experiment that justifies KAN is the ablation **MLP+Hopfield vs KAN+Hopfield**. KAN earns its place ONLY via a measurable signal-attribution/interpretability gain (ideally at no accuracy cost). If the ablation shows no gain → **drop KAN.** So the attribution experiment is load-bearing, not optional.

### 15.2 Crux 2 RESOLVED — PSI label circularity
Problem: PSI ≈ deterministic function of HR + core temp; if HR/temp are inputs and a PSI threshold is the label, concurrent detection is partly tautological.

**Resolution = protocol choice + one ablation (turns the weakness into a strength):**
1. **Headline metric = early-warning LEAD TIME under a strict causal protocol.** Event = first time PSI crosses the danger threshold. Model sees **only past/current** windows, must raise a *sustained* alarm *before* the crossing. Because the label is a *future* threshold and the model sees sub-threshold data, using HR/temp is legitimate **forecasting**, not tautology.
2. **Concurrent PR-AUC** still reported, but explicitly **not** the novelty claim — one-line caveat that it is partly determined by label construction.
3. **Killer move — label-leakage ablation:** run (a) with HR+temp in inputs vs (b) HR+temp **held out**, predicting impending strain from peripheral signals only (SpO₂, HRV, EDA/sweat, ambient heat index, motion). If peripheral-only still gives useful lead time → the result is NOT the model recovering its own label. This flips a "reject—circular" reviewer.
4. Keep the honest framing: PSI is a proxy; **screening aid, not diagnosis.**

### 15.3 Dataset verified (2026-06-21) — RESOLVED, with consequences
Primary dataset = "Wearable Physiological Signals under Acute Stress and Exercise Conditions" (Nature Sci Data 2025 / PhysioNet), Empatica E4. Verified via web search:
- **HAS:** EDA (sweat), BVP→HR/HRV, skin temperature, tri-axial accelerometry. (4 of our 8 sensors.) 36 subjects stress, 30 aerobic, 31 anaerobic.
- **MISSING — SpO₂:** standard E4 has NO SpO₂ sensor (only Empatica's newer Health Monitoring Platform does). → SpO₂ (§5.1) is **hardware-only**, not validatable on this benchmark.
- **MISSING — ambient temp/humidity:** wrist device, no environmental channel. → **body-vs-environment fusion** + heat-index/WBGT derived feature (§5.2) are **hardware-only**.
- **MISSING — heat exposure:** conditions are STRESS (math/emotional) + AEROBIC + ANAEROBIC (stationary bike). **No heat condition.** On this data the target is **exertional/physiological strain, not heat strain.**

**Consequences:**
1. **Reframe (recommended, also stronger):** public-data validation = **physiological/exertional strain** (PSI label still valid — HR+temp based); **heat = motivating application shown on the hardware** (which has ambient + SpO₂ + GSR). Aligns with method-first §14.5: HopKAN = general strain/anomaly detector, heat = flagship case study. Three regimes (stress/aerobic/anaerobic) = bonus for cross-regime "learn normal, flag strain."
2. **Crux-2 held-out ablation shrinks** to EDA + HRV + motion (no SpO₂/ambient to hold in or out). Thinner but still valid.
3. **"It's not really heat"** is now a guaranteed reviewer point → pre-empt with the reframe + honest "no public heat dataset matches our sensor suite" statement.

**FORK — RESOLVED (2026-06-21, my call; user deferred "no idea"):** ran the hunt. No single public clinical heat-stroke wearable dataset is cleanly downloadable AND matches a low-cost sensor suite (core-temp-under-heat benchmarks exist but use rectal probes, no EDA). → **Decision: lock the reframe (b) AND go two-dataset.** See §15.7.

### 15.4 What changed for downstream docs
- `PAPER_PROPOSAL.md`: contribution sentence → 15.1 wording; metrics → lead-time primary, PR-AUC caveated; add calibration + faithfulness evals; add MLP-vs-KAN+Hopfield and HR/temp-holdout ablations to the ladder.
- `RELATED_WORK.md`: add the "why not k-NN/OCSVM/AE" framing (differentiable joint training) explicitly; refresh commercial-wearable family with 2026 facts (15.5).
- Eval plan: faithfulness-by-perturbation and reliability-curve calibration are now first-class, alongside detection metrics.

### 15.5 Competitive positioning — "smartwatches/products already exist" (viva Q + paper intro)
Verified via web search (June 2026). **Split the objection in two — they are different products.**

**(a) Consumer smartwatches (Apple Watch, Garmin, Samsung) do NOT do heat-stroke warning.** Not a standard feature on any mainstream model in 2026. They read *skin* temp (not core); on-wrist core temp is still "a ways off" + battery-prohibitive. Best case = a skin-temp "overheating zone" nudge (Withings ScanWatch 2) or generic high-HR alert. → The literal claim "smartwatches already detect heat stroke" is **false and citable**. A watch shows numbers; it doesn't model heat strain.

**(b) Dedicated occupational wearables DO exist and are good — say this BEFORE a reviewer does.** Kenzen (arm device; ML core-temp est. MAE ≈ 0.25 °C, r ≈ 0.94; tracks HR + sweat rate) and SlateSafety BAND V2 (real-time core-temp est.; alerts 15–30 min ahead; *already personalize* by age/fitness/acclimatization; 13,200 alerts managed in 2024, 78% intervention). Pretending these don't exist = instant loss of credibility. (Already in §7.4.)

**Edge is RESEARCH-level, not product-level. Four claims that survive:**
1. **Open + reproducible** — commercial algorithms are proprietary/unpublished; can't read, benchmark, or build on them. A published reproducible method is a contribution a closed product can't be.
2. **No core-temp ground truth required** — they regress core temp then threshold (the supervised route §7 critiques); HopKAN learns "normal" unsupervised — no labeled danger cases, no ingestible-pill ground truth.
3. **Interpretable alerts** — theirs are black boxes (alert, don't say which signal); HopKAN names the driver (KAN attribution + Hopfield retrieval). Builds trust, cuts alarm fatigue.
4. **₹2,000 commodity/open hardware** — enterprise B2B pricing excludes the most at-risk, least-served population (outdoor workers, farmers, developing world). Accessibility framing.

**TWO claims to NOT make (commercial systems already own them):**
- ✗ "We warn earlier" — their 15–30 min ≈ our target; lead time is our *metric at parity*, not a win over them.
- ✗ "We personalize" — they already calibrate to the individual; ours is a *different mechanism* (learn the person's own multi-signal normal), not a they-don't/we-do.

**Viva one-liner:** *"A smartwatch is the sensing; HeatGuard is the intelligence — a transparent, learn-your-own-normal detection method that could run on those same sensors. Unlike the closed commercial systems that do target heat strain, mine is interpretable, reproducible, needs no core-temp ground truth, and runs on ₹2,000 of parts."*

### 15.6 Still open after session 2 (discuss next)
- **Dataset fit + §15.3:** RESOLVED → two-dataset strategy (§15.7). Heat framed as application, not dataset claim.
- **Scope vs timeline:** 3–5 wks solo for engine + 4-rung ladder + calibration eval + faithfulness eval + method-first cross-domain datasets + firmware + dashboard + paper + 3 reviews is heavy. The **cross-domain validation (§14.5) is the first cut** under time pressure (keep as "future work" if needed).
- **Own pilot data** (cap §14.3 #2): decide yes/no — touches scope.
- **Venue map + deadlines** (§14.7).

### 15.7 Dataset strategy DECIDED (2026-06-21) — two datasets, method-first
**Backbone:** HopKAN reframed as a **strain / anomaly detector**; **heat stroke = motivating application** (shown on hardware, which has ambient + SpO₂ + GSR). No public clinical heat-strain set fits a cheap sensor suite — state this honestly.

**Two public datasets (the secondary doubles as the §14.5 cross-domain validation — one move covers the heat gap AND generalization):**
1. **Primary — exertional/physiological strain:** "Wearable Physiological Signals under Acute Stress & Exercise" (Nature Sci Data 2025 / PhysioNet), Empatica E4: EDA, BVP→HR/HRV, skin temp, accel. Label via PSI. Regimes: stress / aerobic / anaerobic.
2. **Secondary — thermal + environment:** **AutoTherm** (thermal-comfort benchmark) — *same E4 sensors* (skin temp, GSR/EDA, HR) **+ ambient temp + relative humidity**. Restores body-vs-environment fusion + heat-index/WBGT feature + a warm/hot thermal axis *in the data*. Candidate alt: Nature 2025 "Cardiac + Electrodermal + Environmental" multimodal (s41597-025-05051-3).

**What this buys:** (1) heat/thermal + ambient dimension back in the data, not just hardware; (2) free method-first cross-domain validation; (3) honest reviewer line — *"no public clinical heat-strain dataset matches a low-cost sensor suite, so we validate the method across exertional-strain and thermal-environment data and demonstrate the heat-stroke deployment on hardware."*

**Pilot data (own hardware):** optional bonus / future work, NOT load-bearing.

**AutoTherm — VERIFIED & LOCKED (2026-06-21):**
- **License:** CC-BY 4.0 (academic use OK w/ attribution).
- **Channels:** 31 signals incl. same Empatica E4 (skin temp, GSR/EDA, HR) **+ ambient temp + relative humidity** → restores body-vs-environment fusion in-data.
- **Label:** thermal-sensation / comfort ratings via Cozie app; indoor data from a **self-built climatic chamber** → real cool→neutral→warm/hot axis.
- **Size/format:** 18 subjects indoor (use this subset) + 20 in-vehicle (BMW); time-series.
- **Download:** public on Zenodo. ⚠ exact record NOT pinned — the floating `zenodo.org/record/5502441` looks like a DIFFERENT thermal-comfort dataset; grab canonical record from paper's data-availability section (arXiv 2211.08257 / ACM 10.1145/3678503). Tiny residual.
- **Honesty caveats:** (1) label = *perceived* thermal comfort (subjective), NOT PSI strain, NOT clinical heat strain → frame as "learn normal/comfortable → flag warm/hot deviation," a *different domain* (the point of cross-domain validation), not heat-stroke evidence. (2) subjects kept in safe comfort ranges → demonstrates environment-fusion + interpretability, not danger detection. (3) prefer indoor climatic-chamber subset over in-vehicle (fewer confounds).

**Sensor reconciliation note:** SpO₂ has NO public-data validation in either set (E4 lacks it) → SpO₂ is a hardware-demo feature only; do not put SpO₂-based quantitative claims in the benchmark results.

---

## 16. Deliverables produced

### 16.1 Review-1 PBL slides — `HeatGuard_PBL_Review1.pptx` (2026-06-21)
Filled the college's EC(ACT) PBL template with HeatGuard content. 7 slides: title · problem-statement table · problem statements · abstract · literature survey ×10 (heat/clinical family on slide 5 + KAN/Hopfield method family on slide 6) · thank-you. Kept the college's format; fixed its errors (merged Remarks cell now holds all 3 solutions, normalized footers, added missing YEAR/SEM).
- **Placeholders the user must fill:** `[Mentor Name]` (title slide) and `[Review Date]` (footers).
- **Team kept as in template — CONFIRM:** Monish S (24AC0033), Rayhaan Hammed (24AC0044).
- Lit survey is deliberately built to expose the novelty gap: heat domain uses fuzzy logic / supervised ML / regression / autoencoder — never KAN or Hopfield; method side has KAN-alone (KAN-AD, KACNet) and Hopfield-alone (AROHNN) but **no fusion**.
- Venue retargeting (IEEE/Elsevier/Scopus, conference-now-journal-later) discussed but NOT yet written into §14; pending.

### 15.8 Publication strategy — venue-agnostic "master paper" (user clarified 2026-06-21)
User wants to submit to **journals AND conferences, no specific venue chosen yet** → wants output that adapts to any publication. Implications:

- **Master-paper model:** write ONE rigorous *superset* manuscript = source of truth; derive venue variants (4-pg workshop / 6–8-pg conf / full journal) by expanding/trimming modular sections, NOT rewriting.
- **Dual-submission reality (honest constraint):** cannot submit the SAME paper to a journal + conference simultaneously (prohibited everywhere). Legit "both" = **sequenced**: conference first (faster, feedback), THEN a *substantially extended* journal version (publishers require real new material, commonly ~30%+; varies → check target policy). Journal = genuine extension (more experiments, 2nd dataset expanded, deeper analysis), not a reprint.
- **Two-spin design (same engine, foreground differs) — this is what makes it venue-agnostic:**
  - *Method spin* → ML workshops/journals: HopKAN = general interpretable, calibrated anomaly detector; cross-domain validation leads; heat = one case study.
  - *Application spin* → biomedical (IEEE BHI / J-BHI / Sensors / EMBC): HeatGuard wearable; heat framing + hardware lead; method = the engine.
  - Master written so either can be promoted to the front. (= §14.5 method-first, now with a 2nd purpose.)
- **Venue-agnostic mechanics:** LaTeX + swappable doc classes (IEEEtran covers most IEEE conf+journal; Springer LNCS; NeurIPS/ICML workshop class); self-contained high-res figures/tables; expandable sections; reproducibility appendix.
- **Reproducibility package** (code + configs + data pointers) built ONCE — required by journals, valued by conferences.
- **SETTLES the nugget question:** journal-capable ⇒ needs a real methodological contribution (not just "combination + interpretability framing," which journals bounce). → **Nugget LOCKED (pending user OK): calibration recipe for Hopfield anomaly detection** (set β from a target FPR analytically) — cheapest to execute, hardest to call incremental, doubles as the calibration claim. [Alternatives considered: interpretability-aware training objective; interpretable memory slots — kept as possible *additional* nuggets if time allows.]
- **Deliverables to produce:** (1) master manuscript (superset, source of truth); (2) venue-adaptation map (sections to expand/cut per format + which spin per venue family).

**RESOLVED — session 3 (2026-06-21):**
- (1) Calibration-recipe nugget **LOCKED** as the primary methodological contribution. Interpretability-aware training objective + interpretable memory slots kept as optional secondary nuggets if time allows.
- (2) First build done = **repositioned venue-agnostic proposal**, delivered as **Word (.docx)**: `HeatGuard_HopKAN_Proposal_VenueAgnostic.docx` (10 pp, validated).
- (3) Lead spin = **application-first** (HeatGuard wearable leads; method-first spin written to stay promotable for ML venues).
- The .docx supersedes the old `PAPER_PROPOSAL.md` (conference-only framing) as the current proposal of record.
- **Next:** grow the .docx into the full LaTeX master manuscript · build the ranked dated venue map · start the Colab engine (datasets + PSI labels + baselines + HopKAN skeleton).
