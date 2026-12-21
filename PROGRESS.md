# ML PBL — Progress Log

**Project:** Modern Hopfield Networks (MHN) for Anomaly / Fraud Detection
**Owner:** Vision
**Started:** 2026-06-21
**Purpose of this file:** Running record of work so progress is never lost between sessions. Updated every time a result is produced.

---

## Session Log

### 2026-06-21 — Session 3 (PUBLICATION OUTPUT — venue-agnostic)
- **Context loaded:** read MASTER_NOTES, PROGRESS, PAPER_PROPOSAL, RELATED_WORK. Project state fully understood.
- **User intent (restated):** submit to journals AND conferences; no venue chosen yet; wants an output that can be modified for any publication. Matches MASTER_NOTES §15.8 (master-paper model + two-spin design + venue-adaptation map).
- **Decisions LOCKED by user (2026-06-21):**
  1. First build = **reposition the 1-page proposal** into the venue-agnostic two-spin blueprint.
  2. Format = **Word (.docx)**.
  3. Lead spin = **application-first** (HeatGuard wearable foreground; method-first spin kept promotable).
  4. Nugget = **calibration recipe for Hopfield** locked as primary; interpretability-objective + interpretable-memory-slots kept as optional add-ons.
- **DELIVERED:** `HeatGuard_HopKAN_Proposal_VenueAgnostic.docx` (10 pp, validated, in project folder). Sections: abstract (app-first) · motivation · problem framing · locked contribution claim + calibration nugget · HopKAN method + principled-fusion argument + KAN-on-probation · novelty & honest commercial positioning · two-dataset strategy · 4-rung ladder + ablations + metrics (lead-time primary, calibration, faithfulness) · PSI label protocol · hardware/demo · **§11 venue-adaptation map (two-spin, master-paper model, sequenced conf→journal)** · risks · course mapping · timeline · references.
- **Status:** ✅ Repositioned proposal delivered. Next candidates: (a) grow it into the full LaTeX master manuscript; (b) build the ranked dated venue map; (c) start the Colab engine (datasets + PSI labels + baselines + HopKAN skeleton).

### 2026-06-21 — Session 2 (DIRECTION UPGRADED)
- **New constraint:** Project must be submittable to a student IEEE/Springer conference, and must demo well (Review 1/2/3 + viva). Professor is not a domain expert — wants something **useful + unique + paper-shaped**.
- **Key research finding:** Plain "KAN applied to [fraud/medical/energy/faults/intrusion]" is **already published** (2024–2025) → not novel enough alone. The open gap: **KAN + Modern Hopfield associative memory** fusion is **unpublished**.
- **DIRECTION (new):** **HopKAN** — fuse Kolmogorov–Arnold Network encoder + Modern Hopfield memory into one interpretable anomaly detector. Novelty = the *method*; domain = demonstration.
- **Use case LOCKED (revised):** **Wearable heat-stroke early-warning** ("HeatGuard"). Chosen for high human impact + hardware "for namesake" + verified double novelty gap (no KAN and no Hopfield in heat-stress/core-temp literature). Earlier fraud framing kept only as an optional software-only comparison.
- **Hardware:** ESP32 + MAX30102 (HR) + MLX90614/MAX30205 (skin temp) + DHT22 (ambient) + buzzer/OLED (~₹1,300–1,600).
- **Dataset plan:** public exertion/heat physiological datasets + PSI strain labels; bonus = collect small pilot dataset with own hardware.
- **Demo:** warm the temp sensor + heat source → HopKAN flags heat-strain anomaly → buzzer + "HEAT RISK".
- **Deliverable:** See `PAPER_PROPOSAL.md` (fully rewritten for heat-stroke).
- **Status:** ✅ Plan locked. Next: build starter Colab notebook (load physiological dataset + PSI labels + baselines + HopKAN skeleton); assemble hardware in parallel.

### 2026-06-21 — Session 1
- **Request:** Explain MHN for anomaly/fraud detection (and competing methods) as (a) a real-world problem statement and (b) a literature comparison.
- **Deliverable:** This document, sections 1–5 below.
- **Status:** ✅ Complete (conceptual write-up). Next steps listed in Section 6.

---

## 1. The Problem — Stated for Ordinary People

Almost everyone now moves money digitally: UPI, cards, net-banking, wallets, online shopping.
With that convenience comes a hidden danger — **fraud**:

- A stolen card is used in another city while you're asleep.
- A "bank" SMS tricks you into approving a transfer.
- A fake merchant charges your account again and again in small amounts.
- A loan is taken in your name using leaked identity data.

For a normal person this is frightening because:
1. **Fraud is rare but costly.** Out of thousands of your transactions, maybe one is fraudulent — but that one can wipe out savings.
2. **It must be caught in real time.** A bank has milliseconds to block a payment before the money is gone.
3. **Normal behaviour keeps changing.** What looks "unusual" for one person (a big festival purchase) is normal for another.
4. **You can't show the system every kind of fraud in advance** — criminals constantly invent new tricks.

**So the core technical problem is:**
> Given a stream of transactions where almost all are legitimate and frauds are extremely rare, unseen, and ever-changing — automatically flag the abnormal ones quickly, with few false alarms.

This is an **anomaly detection** problem: learn what "normal" looks like, then spot what doesn't fit.

---

## 2. What is a Modern Hopfield Network (MHN)?

**Classical Hopfield network (1982):** an "associative memory." You store patterns; later you give it a noisy/partial pattern and it *recalls* the closest stored one. Problem: it could only store a small number of patterns (~0.14 × number of neurons) before memories collapsed.

**Modern Hopfield Network (Ramsauer et al., 2020 — "Hopfield Networks is All You Need"):** a continuous, modern version with three big upgrades:
- **Exponential storage capacity** — can store a huge number of patterns.
- **One-step retrieval** — recalls the right memory almost instantly.
- **It is mathematically equivalent to the attention mechanism in Transformers.** The Hopfield "update rule" is essentially `softmax(βQKᵀ)V` — the same formula that powers modern AI like GPT.

**Intuition:** MHN is a smart, content-addressable memory. Show it a query (a new transaction) and it compares that query against a stored set of reference patterns and returns a weighted blend of the most similar ones.

---

## 3. Why MHN Fits Fraud / Anomaly Detection

The connection is natural:

1. **Store "normal" behaviour as memory.** Fill the Hopfield memory with patterns of legitimate transactions (or a learned codebook of them).
2. **Query with a new transaction.** The network retrieves the closest stored normal pattern(s).
3. **Measure the reconstruction / retrieval error.**
   - If the new transaction is **close** to something in memory → it's normal.
   - If the network **cannot retrieve a good match** (high error, low similarity) → it's an **anomaly / likely fraud**.

Key advantages for this problem:
- **Few-shot / one-class friendly:** you can train mostly on normal data and still detect novel fraud (you don't need many fraud examples).
- **Handles rare, unseen patterns:** because it's about *memory matching*, not memorising specific fraud types.
- **Differentiable & integrable:** the `HopfieldLayer` drops into deep networks (e.g., as a memory module after an encoder), so it combines with feature learning.
- **Strong with tabular + set/sequence data:** good for transaction records and event sequences.

---

## 4. Existing Literature — Comparison of Methods

Anomaly/fraud detection has a rich toolbox. Below is how MHN sits against the main families.

| Method family | Representative work | How it detects fraud | Strengths | Weaknesses vs MHN |
|---|---|---|---|---|
| **Classical ML (supervised)** | Logistic Regression, Random Forest, **XGBoost** | Learn a boundary from labelled fraud/non-fraud | Fast, interpretable, strong on tabular data; still industry baseline | Need many labelled frauds; struggle with *new* fraud types |
| **One-Class SVM / SVDD** | Schölkopf et al. (2001) | Wrap a boundary around "normal" data | Pure one-class; no fraud labels needed | Scales poorly to large/high-dim data; sensitive to kernel/params |
| **Isolation Forest / LOF** | Liu et al. (2008); Breunig (2000) | Isolate or density-compare outliers | Very fast, simple, popular baseline | Weak on complex/structured patterns; no representation learning |
| **Autoencoders (AE/VAE)** | Sakurada & Yairi (2014); An & Cho (2015) | Reconstruct normal data; high reconstruction error = anomaly | Deep, unsupervised, scalable; very common in fraud | Can "over-generalise" and reconstruct anomalies too; no explicit memory |
| **GAN-based** | AnoGAN (Schlegl 2017); GANomaly | Learn normal distribution; anomalies score poorly | Captures complex distributions | Unstable training, mode collapse, slow inference |
| **Sequence models (LSTM/GRU)** | Many fraud papers (2016–2020) | Model temporal transaction sequences | Good for time/order patterns | Long-range memory limits; no associative recall |
| **Graph Neural Networks** | GraphSAGE, GEM, fraud-GNNs | Model accounts/merchants as a graph; spot suspicious links | Excellent for organised/ring fraud | Needs graph construction; heavier pipeline |
| **Transformers / Attention** | TabTransformer, anomaly transformers | Self-attention over features/sequences | SOTA representation power | Data-hungry; attention = MHN under the hood |
| **Modern Hopfield Networks** | **Ramsauer et al. (2020)**; Hopfield-layer anomaly models; DeepSVDD+memory variants | Store normal patterns; retrieval error flags anomalies | Exponential memory, one-shot recall, few-shot, attention-equivalent, plug-in layer | Newer/less battle-tested in production; needs care choosing β (sharpness) and stored set |

**The headline relationship:** MHN ≈ the attention mechanism, reframed as *associative memory*. So MHN can be seen as a principled, memory-based cousin of both autoencoders (reconstruction view) and Transformers (attention view) — combining "store normal, flag the unfamiliar" with deep, differentiable learning.

### Where MHN improves on the classics
- vs **Autoencoders:** explicit stored memory of normal patterns reduces the "reconstructs everything" failure mode.
- vs **One-Class SVM / Isolation Forest:** scales to deep features and high dimensions; learns representations.
- vs **Plain Transformers:** clearer memory-retrieval interpretation and works well in **few-shot** settings where fraud labels are scarce.

### Honest caveats
- Relatively **new** in fraud literature — fewer large-scale production benchmarks than XGBoost/AEs.
- Performance depends on the **stored pattern set** and the **inverse-temperature β** (controls how sharply it retrieves).
- On purely tabular, label-rich problems, gradient-boosted trees (XGBoost) often remain a very strong baseline to beat.

---

## 5. One-Paragraph Summary (for a report intro)

Digital payments have made financial fraud a daily risk for ordinary people: frauds are rare, fast, and constantly evolving, so systems must spot abnormal transactions in real time without many examples of fraud to learn from. Modern Hopfield Networks (Ramsauer et al., 2020) offer a fresh angle — they act as a high-capacity associative memory of "normal" behaviour and flag a transaction as suspicious when the network fails to retrieve a close match. Because the Hopfield update rule is mathematically equivalent to Transformer attention, MHNs unify the reconstruction idea behind autoencoders with the representational power of attention, while remaining effective in the low-label, one-class regime that defines fraud detection — positioning them as a compelling alternative to autoencoders, isolation forests, one-class SVMs, GANs, and gradient-boosted trees.

---

## 6. Suggested Next Steps (not yet done)
- [ ] Pick a dataset (e.g., Kaggle Credit Card Fraud, IEEE-CIS, or PaySim).
- [ ] Define the exact MHN setup (Hopfield layer as memory module + encoder).
- [ ] Choose baselines to beat (XGBoost, Autoencoder, Isolation Forest).
- [ ] Decide evaluation metrics (PR-AUC, F1, recall@low-FPR — NOT plain accuracy, since data is imbalanced).
- [ ] Build a literature-comparison table with reported numbers from each paper.
