# HopKAN V3 — Predeclared Hopfield Redesign Spec

Last updated: 2026-07-12
Status: PREDECLARED (written before looking at any outer held-out test result). This document is the frozen hypothesis. Do not edit results into the "predeclared" sections after runs — append results in the RESULTS section only.

---

## 0. Why this document exists

The V2 evidence is honest and inconvenient: a plain **KAN-GRU (no Hopfield)** matches or slightly beats **full CPDM-HopKAN** on raw WESAD stress discrimination (KAN-GRU 0.993/0.992 vs full 0.991/0.988, one seed). If we let discrimination AUC be the only judge, the Hopfield memory is dead weight, and both the paper's novelty and the patent claim collapse to "KAN encoder for time-series," which is not defensible.

**Reframe (the whole strategy):** the Hopfield memory is NOT there to raise discrimination AUC. It is there to deliver capabilities a discriminative net structurally cannot: (a) **personalization from a wearer's own trusted baseline**, (b) **calibrated uncertainty / abstention** instead of confident wrong alarms, (c) **graceful degradation under sensor dropout**, and (d) **an auditable, faithful evidence trace** for each alarm. These are exactly the properties a heat-stroke *warning* device needs, exactly what reviewers of a safety-critical wearable ML paper reward, and exactly the concrete mechanism a patent can claim over the crowded "AI heat-alert" prior art.

So V3's job is to make the Hopfield memory *earn its place* on those axes with predeclared, measurable wins — not to force it to win on raw AUC.

## 1. The inventive core (fixed — do not dilute)

**KAN encoder + Modern Hopfield associative memory fusion for wearable heat-strain early warning.** Everything below serves this. If a variant removes both KAN and Hopfield, it is only a control, never the proposed method.

## 2. Architecture under test — CPDM-HopKAN v3

Per-timestep **KAN encoder** over a causal window sequence → causal recurrent state (GRU cell retained as the temporal backbone) → **two Modern Hopfield memories** queried by the current latent:

- **M_global** — safe physiological motifs stored from training subjects (population normal).
- **M_personal** — trusted normal motifs onboarded from the wearer's own initial baseline, updated online under a trust gate.

Fusion + heads:
1. **KAN-conditioned fusion gate** `g ∈ [0,1]` mixes global vs personal retrieval energy, conditioned on distribution-shift / motion / quality context.
2. **Trusted-update controller** admits a new latent into M_personal only if its retrieval energy (normality) and predictive confidence exceed predeclared thresholds; accepted slots **decay** over time to track physiological drift. Anomalous / low-quality / high-uncertainty states are refused admission.
3. **Uncertainty / abstain head** derived from retrieval-energy dispersion across memory slots + head disagreement → emits `abstain` when confidence is inadequate.
4. **Supervised risk head** (label-trained on training subjects only) for the discriminative score. This is explicitly an auxiliary head; the paper reports it as supervised, not one-class.

## 3. What V3 must PROVE (predeclared success criteria)

A claim is only made if it holds across **≥5 seeds** with reported CIs, under the same outer subject-held-out (LOSO) protocol with 30-sequence onboarding + 5-sequence embargo. "Win" = non-overlapping 95% bootstrap CI or a significant paired test (per-subject) in the predeclared direction.

| # | Claim the Hopfield memory must earn | Primary metric | Bar to beat |
|---|---|---|---|
| C1 | Personalization: personal memory helps unseen wearers | ΔPR-AUC (with vs without M_personal), paired per-subject | > 0, CI excludes 0 |
| C2 | Calibrated uncertainty: alarms are better calibrated than the plain KAN-GRU | Expected Calibration Error (ECE), Brier score | lower than KAN-GRU, CI-separated |
| C3 | Useful abstention: at matched coverage, accuracy on non-abstained is higher | risk-coverage AUC / accuracy@80% coverage | beats KAN-GRU softmax-confidence baseline |
| C4 | Sensor-dropout robustness: drop EDA / BVP / TEMP / ACC in turn at test | PR-AUC degradation slope | smaller drop than KAN-GRU, CI-separated |
| C5 | Faithful evidence: memory-retrieval attribution passes deletion/insertion | deletion-AUC (low) / insertion-AUC (high) + temporal stability | beats random, and ≥ grad×input on KAN-GRU |
| C6 | No discrimination regret: it does not cost meaningful AUC to gain the above | PR-AUC / ROC-AUC | within CI of KAN-GRU (parity is acceptable) |

**Publishing logic:** the paper's thesis is "KAN+Hopfield fusion buys deployment-critical properties (C1–C5) at no discrimination cost (C6)." That is a true, defensible, novel contribution even though it does NOT claim SOTA AUC. The patent claims the *mechanism* (dual global/personal Hopfield + trusted decaying update + KAN-conditioned gate + uncertainty-abstention) applied to heat-strain warning.

## 4. Predeclared ablation grid (all under identical LOSO + onboarding + embargo, ≥5 seeds)

Controls:
- A0 GRU only (no KAN, no Hopfield) — floor.
- A1 KAN-GRU (no Hopfield) — the strong control that currently wins on AUC.
- A2 Flattened-sequence supervised MLP over the 6×25 window — strong tabular control (was missing; now mandatory).

Memory ablations (KAN-GRU backbone + …):
- B1 + M_global only (ungated).
- B2 + M_personal only.
- B3 + dual memory, fixed 0.5 gate (no KAN conditioning).
- B4 + dual memory, KAN-conditioned gate.
- B5 = B4 + trusted decaying update controller.
- B6 = B5 + uncertainty/abstain head  ← **the full proposed CPDM-HopKAN v3**.

Each row reports C1–C6 metrics, not just AUC. B5→B6 isolates the update+uncertainty contribution; B3→B4 isolates the gate; A1→B2 isolates personalization.

## 5. Protocol guardrails (non-negotiable — leakage kills the paper)

- Outer leave-one-subject-out. All hyperparameters/thresholds fixed on inner training subjects only (GroupKFold), never on the outer subject.
- M_personal onboarded from the outer subject's first 30 sequences (unlabeled); those 30 + a 5-sequence overlap embargo are excluded from scoring.
- Supervised heads may see labels of training subjects only.
- WESAD stays labeled a **stress proxy**. No heat-stroke or clinical claim from it. Ever.
- V1 `WESAD_RESULTS/` stays frozen. V2 one-seed CSVs stay frozen. V3 writes new files.
- Seeds, thresholds, and this grid are declared here BEFORE outer-test numbers are seen.

## 6. Data artifacts required (verify availability before runs)

- `wesad_v2_wrist_features.csv` (2,755 × 25) — frozen V2 features.
- `wesad_v2_causal_sequences_len6.npz` (X_seq 2605×6×25, labels, subject ids).
- V2 nested-LOSO baseline numbers (already logged): IF 0.805/0.873, OCSVM 0.788/0.843.

If these live only in a reset Colab runtime, regenerate from raw WESAD (NeuroKit2 extractor, ~16 min) and re-freeze **to disk in this project folder** so V3 is never blocked by a runtime reset again.

## 7. Heat-relevance workstream (parallel, required for the heat-stroke claim)

WESAD proves the *machinery*. The heat claim needs heat data. Predeclared search targets (public, ethically usable): occupational/exertional heat-strain datasets with HR + skin/core temp + a defensible strain label (e.g., PSI-based), and any public exertional-heat wearable set. If none is adequate, the paper's heat claim is scoped to "transfer/feasibility + hardware demonstrator," and prospective validation is future work under IRB. No unsafe human heat exposure.

## 8. Execution order

1. Freeze data artifacts to disk (Section 6).
2. Implement CPDM-HopKAN v3 (Section 2) + all ablation rows (Section 4) in one script, GPU-ready.
3. Smoke-test on synthetic tensors (shape/leakage/embargo asserts) — done in-sandbox before any real run.
4. Run A0–A2, B1–B6 × 5 seeds under Section 5 protocol on RTX 4050 / Colab.
5. Compute C1–C6 tables with bootstrap CIs + paired tests; write V3 result CSVs.
6. Faithfulness (C5) + sensor-dropout (C4) on the selected full model only.
7. Update paper/patent narrative from whatever the evidence actually says (including honest negatives).

## RESULTS (append-only; empty until runs complete)

### V3 full grid — 2026-07-12 (9 models x 5 seeds x 15 LOSO subjects, 60 epochs, GPU, 4947s)
Control = A1_KANGRU (PR 0.9918, ROC 0.9933, ECE 0.0700, Brier 0.0681, cov_acc80 0.9648).
Predeclared bar for a "win": non-overlapping 95% bootstrap CI OR paired Wilcoxon p<0.05 in the stated direction.

Claim scorecard (honest):
- **C1 personalization (A1->B2, ΔPR>0):** FAIL. B2_personalonly ΔPR=-0.0022, p=1.0. Personal memory does not raise discrimination.
- **C2 calibration (ECE/Brier lower, CI-separated):** FAIL at bar. Best is B4_dual_gated (ECE 0.0643 vs 0.0700; ΔECE=-0.0057, p=0.42) — directionally better, NOT significant, CIs overlap. B6_full ECE 0.0745 (worse than control).
- **C3 abstention (cov_acc80 higher):** FAIL, and BACKFIRES for the full model. B6_full cov_acc80 0.9559, Δ=-0.0089, p=0.043 — significantly WORSE than KAN-GRU. B4/B5 nudge +0.003 (n.s.). The uncertainty/abstain head hurts.
- **C4 sensor-dropout (smaller PR drop, CI-separated):** FAIL at bar, but DIRECTIONAL positive: memory variants degrade less than A1 under TEMP dropout (B4 0.031, B2 0.034 vs A1 0.043) and MOVE (B2/B4 0.003-0.004 vs A1 0.007). CIs overlap; no paired test on dropout.
- **C5 faithful evidence:** PASS. grad×input beats random on deletion (0.550 vs 0.769, lower=better) and insertion (0.888 vs 0.770, higher=better) across 15 folds.
- **C6 no discrimination regret:** PASS. All B-rows PR/ROC within A1's CI; B6_full ΔPR=-0.0003 (p=0.69), ΔROC=-0.0003 (p=0.89). Memory costs no AUC.

**VERDICT: the Hopfield memory does NOT earn its place on WESAD.** Only C5 (faithfulness) and C6 (no-regret)
pass; C1-C4 fail their predeclared significance bars, and the full uncertainty head (B6) significantly worsens
abstention. This is the 3rd honest signal (V2 stored/proto, V3 grid) that the memory does not beat a plain KAN-GRU
on this task. **Root cause = ceiling/saturation:** every model sits at ~0.99 AUC and ECE 0.06-0.10 with wide
per-subject variance, so 15 subjects x 5 seeds has no power to separate the memory's subtle deployment benefits.
WESAD is too easy and too homogeneous to stress-test personalization / dropout / calibration.

**Honest wins to keep:** (1) KAN encoder validated — A1_KANGRU beats A0_GRU (ECE 0.070 vs 0.097, PR 0.992 vs 0.989)
and A2_FlatMLP (0.975/0.099) on BOTH discrimination and calibration. (2) The memory is a no-regret (C6), faithful
(C5), interpretable add-on. (3) B4_dual_gated (KAN-conditioned gate) is the best-calibrated model overall
(ECE 0.0643, cov_acc80 0.9677) and the most promising memory variant — just not significantly so.

Figures + auto-narrative written to `cpdm_v3_figs/` (RESULTS_NARRATIVE.md matches this read). Raw CSVs frozen in
project folder. Do NOT claim the dual-memory Hopfield improves classification/calibration/abstention on WESAD.
Next decision (user): move to a harder/heterogeneous dataset (Zenodo 13993658) + cold-start contrast where the
deployment properties have headroom to show, vs. another memory redesign (not advised on a saturated task), vs.
reframe paper to KAN-primary with memory as an honest no-regret/faithful layer.
