# ML PBL — Project Progress Log

_Last updated: 2026-06-21_

## Goal
Find a **unique + doable** ML project based on Nobel-prize-grade ideas (Hopfield Neural Networks, Quantum Machine Learning, AlphaFold/protein design, Boltzmann machines, etc.) with a clear real-world use case.

## Status
- [x] Brainstormed candidate ideas (this doc)
- [x] Direction LOCKED: **Modern Hopfield Network for Anomaly/Fraud Detection**
- [ ] Dataset chosen (credit-card fraud / NSL-KDD / sensor) — pending user
- [ ] Build baseline (autoencoder + Isolation Forest)
- [ ] Build Hopfield detector + benchmark
- [ ] Final evaluation + report

## Constraints (from user, 2026-06-21)
- Compute: Google Colab / free GPU
- Timeline: medium, 3–5 weeks
- Wants: unique + doable + clear use case

---

## LOCKED PLAN — Modern Hopfield Network Anomaly Detector

**Concept:** Store "normal" samples in a Modern Hopfield layer (associative memory). At
test time, retrieve each input against memory; distance/energy = anomaly score. Normal
points snap to a stored pattern (low score); anomalies don't (high score).

**Novelty / contribution:** Benchmark Hopfield associative-memory anomaly detection vs.
(a) classic autoencoder and (b) Isolation Forest on the same dataset. Claim: associative
memory is competitive or better — uncommon framing in the literature.

**Dataset candidates:** Credit-card fraud (Kaggle ULB, ~285k rows, highly imbalanced) [default] /
NSL-KDD network intrusion / bearing-sensor fault data.

**Stack:** Python, PyTorch, `hflayers` (Modern Hopfield), scikit-learn (IsolationForest,
metrics), pandas, matplotlib. All Colab-friendly.

**Metrics:** ROC-AUC, PR-AUC, precision/recall/F1 at chosen threshold, confusion matrix.

### Week-by-week (3–5 weeks)
- **Week 1:** Pick dataset; EDA; preprocess (scale, train on normal-only split); reproduce
  a simple autoencoder baseline + Isolation Forest. Establish metric pipeline.
- **Week 2:** Implement Modern Hopfield memory of normal patterns; define anomaly score;
  get first end-to-end numbers.
- **Week 3:** Tune (beta/temperature, memory size, threshold); run head-to-head benchmark;
  ablation (memory size vs performance).
- **Week 4:** Robustness (noise, contamination ratio), plots, error analysis.
- **Week 5 (buffer):** Write report, build demo notebook + slides.

### Deliverables
Colab notebook (clean), comparison plots/table, short report, presentation.

---

## Nobel context (why these count as "Nobel ideas")
- **2024 Physics Nobel** → John Hopfield & Geoffrey Hinton — Hopfield networks (associative memory) & Boltzmann machines (foundations of modern deep learning).
- **2024 Chemistry Nobel** → Hassabis, Jumper, Baker — AlphaFold & computational protein design.
- **Quantum ML** — not a single Nobel, but builds on Nobel-winning quantum mechanics; very "novel" and demo-able on simulators.

---

## Candidate Project Ideas (ranked: uniqueness × doability)

### TIER 1 — Recommended (unique AND clearly doable)

**1. Modern Hopfield Network as an Anomaly / Fraud Detector**
- Idea: Use a Modern Hopfield Network ("Hopfield is all you need", 2020) as content-addressable memory of *normal* patterns. Inputs far from any stored memory = anomalies.
- Use case: credit-card fraud detection, network intrusion (NSL-KDD), or industrial sensor fault detection.
- Why unique: most people do autoencoders for anomaly detection; Hopfield associative-memory framing is fresh.
- Doable: PyTorch, `hflayers` library; tabular datasets are small. ~Strong PBL scope.

**2. Classic Hopfield Network for Image Reconstruction / Denoising**
- Idea: Store binary patterns (digits, logos, characters), then recover the correct one from a noisy/partial input — content-addressable memory.
- Use case: degraded document/character restoration, QR/logo cleanup, memory-recall demo.
- Why unique: directly demonstrates the Nobel concept; very visual and explainable.
- Doable: easiest to implement from scratch (~100 lines). Great if time is tight.

**3. Quantum Machine Learning Classifier (Variational Quantum Classifier / Quantum Kernel SVM)**
- Idea: Encode small feature vectors into qubits, train a variational circuit (or quantum kernel) to classify.
- Use case: small-scale medical diagnosis (breast cancer / diabetes), fraud, or material classification.
- Why unique: genuinely novel paradigm; compare quantum vs classical SVM head-to-head.
- Doable: PennyLane or Qiskit on a **simulator** (no real quantum hardware needed). Keep features ≤ 8.

### TIER 2 — Strong, slightly more effort

**4. Hopfield Network for Combinatorial Optimization (Hopfield–Tank TSP)**
- Idea: The original Hopfield-Tank energy-minimization approach to the Traveling Salesman Problem.
- Use case: delivery/route optimization, PCB drilling order.
- Why unique: shows neural nets solving optimization, not just classification.
- Doable: medium; tuning energy weights is fiddly but well-documented.

**5. Restricted Boltzmann Machine (RBM) Recommender**
- Idea: Hinton's RBM for collaborative filtering (the original Netflix-prize trick).
- Use case: movie/product recommendation (MovieLens).
- Why unique: ties to the *other* half of the 2024 Physics Nobel (Boltzmann machines).
- Doable: medium; PyTorch implementation, clean dataset.

**6. AlphaFold-flavored Protein Property Predictor**
- Idea: Use pretrained protein embeddings (ESM-2) — the lineage of AlphaFold — to predict a property (e.g., thermostability, enzyme class, solubility) with a light classifier head.
- Use case: bio/pharma screening — flag promising proteins fast.
- Why unique: rides the 2024 Chemistry Nobel; "real research" feel.
- Doable: medium; you don't train AlphaFold — you use embeddings + small model.

### TIER 3 — Ambitious / stretch

**7. Hybrid Quantum-Classical Neural Net** (classical CNN feature extractor + quantum layer) for image classification.
**8. Quantum GAN** for generating small synthetic data.
**9. Diffusion-style protein/molecule generation** (RFdiffusion lineage) — heavy compute.

---

## Top recommendation
If you want **maximum uniqueness with controlled risk: Idea #1 (Modern Hopfield anomaly detector)** or **#3 (Quantum classifier)**. If you want a **safe, visual, guaranteed-to-finish** project: **#2 (Hopfield image reconstruction)**, then add a twist.

## Open questions for user
1. Course level + team size + timeline?
2. Compute available (just laptop / Colab / GPU)?
3. Preference: Hopfield family, Quantum ML, or Protein/AlphaFold?
4. Deliverable expected (code + report + presentation? live demo?).

## Next step
Awaiting user's pick → then lock dataset and build plan.
