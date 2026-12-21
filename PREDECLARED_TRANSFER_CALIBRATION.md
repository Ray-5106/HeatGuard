# PREDECLARED SPEC — Transfer Calibration Repair (v1, FROZEN 2026-08-01)

**Status: FROZEN before any corrected run.** Written *after* seeing the uncorrected transfer
result (§1) but *before* running any correction. Nothing below may be edited after the first
corrected run; changes go in a v2 section with a reason. This file exists so the calibration fix
cannot be mistaken for post-hoc fishing.

---

## 1. What we observed (uncorrected WESAD→Zenodo transfer, 2026-08-01)

Run: `cpdm_transfer.py --seeds 0 1 2 3 4 --epochs 60 --target_norm self`, 9 models.

| Model | PR | ROC | ECE | Brier | Cov@80 |
|---|---|---|---|---|---|
| A0_GRU | 0.9561 | 0.7918 | 0.5741 | 0.5683 | 0.4205 |
| A1_KANGRU (control) | 0.9350 | 0.7715 | 0.4690 | 0.4609 | 0.5359 |
| A2_FlatMLP | 0.9672 | 0.8381 | 0.4568 | 0.4523 | 0.5312 |
| B1_globalonly | 0.9356 | 0.7848 | 0.4596 | 0.4512 | 0.5448 |
| B2_personalonly | 0.9295 | 0.7521 | 0.5170 | 0.5094 | 0.4747 |
| B3_dual_fixedgate | 0.9322 | 0.7691 | 0.4899 | 0.4832 | 0.5104 |
| B4_dual_gated | 0.9311 | 0.7643 | 0.5144 | 0.5072 | 0.4805 |
| B5_dual_update | 0.9315 | 0.7704 | 0.4816 | 0.4735 | 0.5160 |
| B6_full | 0.9342 | 0.7648 | 0.4879 | 0.4800 | 0.5017 |

**Two facts, stated plainly:**
1. **The predeclared V3 hypothesis is FALSIFIED.** We predicted B6's coverage advantage would
   *widen* under distribution shift. It did not: B6 ranks 5th of 9 on coverage (0.5017), below the
   A1 control (0.5359) and below B1_globalonly (0.5448) — the model that was significantly *worst*
   in-domain. This is reported as a negative result regardless of what the correction below does.
2. **Calibration collapses for every model** (ECE 0.115 in-domain → 0.457–0.574 transfer).

## 2. Diagnosis (computed, not assumed)

| Quantity | Value |
|---|---|
| Source (WESAD) positive prevalence | 0.3528 |
| Target (Zenodo) positive prevalence | 0.8015 |
| Prior gap | **0.4487** |
| Observed transfer ECE range | **0.457 – 0.574** |
| Required log-odds shift `logit(π_t) − logit(π_s)` | **+2.0026** |

ROC-AUC (rank-based ⇒ prior-invariant) is largely preserved (0.75–0.84 vs 0.81–0.85 in-domain),
so the encoder's *ranking* transfers. **Label shift (prior shift)** — `p(x|y)` stable, `p(y)` not —
is therefore the leading hypothesis for the calibration collapse.

### 2a. CAUTION — the label-shift magnitude does NOT match (added 2026-08-01, before any run)
An initial reading noted "ECE ≈ prior gap" and treated the diagnosis as confirmed. **That was too
quick, and a simulation check refutes it.** Under a *correctly simulated* pure label shift
(identical `p(x|y)`, π_s = 0.3528 → π_t = 0.80, source-calibrated model, class separation ±1.2σ):

| Quantity | Pure label shift (simulated) | Observed transfer |
|---|---|---|
| Mean source-posterior on target | **0.645** | ~0.35 (implied by ECE) |
| ECE | **0.155** | **0.457 – 0.574** |

Pure label shift produces roughly **one third** of the observed miscalibration, because a
source-calibrated model applied to a target containing *more* positives naturally emits *higher*
probabilities — it partially self-corrects. An ECE equal to the full prior gap instead implies the
model's output is nearly **constant at ≈ π_s**, i.e. it is barely responding to the target's class
composition. That points to **covariate shift / representation failure in addition to label shift**.

**Consequence for this spec:** the diagnosis in §2 is a *hypothesis under test*, not a settled
finding, and H1 may well fail. That is an acceptable outcome and is pre-registered as such.

### 2b. Mandatory diagnostic D0 (run FIRST, before M1–M3)
From `transfer_predictions.csv`, report per model: mean predicted probability on target scoring
windows, its SD, and the mean per-subject SD.
- If **mean prob ≈ 0.60–0.70** and the correction lands ECE near ~0.05 → label shift confirmed,
  M2 is the fix, H1 should pass.
- If **mean prob ≈ 0.35 with low variance** → the model is emitting a near-constant source prior;
  the failure is representation-level and **no prior correction can repair it**. In that case we
  report the collapse as covariate-shift-driven, keep M0–M3 in the table to *demonstrate* that
  prior correction is insufficient, and make no repair claim.
D0's outcome is reported verbatim either way.

**Either way, the reframing holds.** The interesting claim is no longer "our memory transfers
better" (it does not). It is: *a wearable strain model can carry its ranking across domains while
its probabilities become unusable* — and we characterise precisely which kind of shift causes it.
That claim is about the deployment problem, not about our architecture.

## 3. Predeclared correction methods

All operate **post-hoc on logits**; none uses target labels; none retrains. Same trained models,
same folds, so results are paired.

- **M0 — none.** Uncorrected baseline (§1).
- **M1 — oracle prior shift (UPPER BOUND, not deployable).** Add the known
  `logit(π_t) − logit(π_s) = +2.0026` to every target logit. Reported *only* as a ceiling; it uses
  the target prevalence, so it is not a deployable method and will be labelled as such in the paper.
- **M2 — EM-estimated prior shift (PRIMARY, deployable).** Estimate `π̂_t` from *unlabelled* target
  scores using Saerens–Latinne–Decaestecker EM (max 100 iters, tol 1e-6, init `π̂ = π_s`), then
  apply `logit(π̂_t) − logit(π_s)`. Fitted **per target subject on that subject's scoring windows
  only**. No labels touched.
- **M3 — onboarding-anchored shift (deployable, uses the personal-memory baseline we already
  collect).** Assume the `onboard = 30` windows are trusted-normal, and choose the shift `δ` such
  that the mean corrected probability over those windows equals a fixed target `q = 0.15`
  (declared now, not tuned). Uses only the assumed-normal onboarding block already required by the
  method — no new data, no labels.

## 4. Predeclared hypotheses and decision rules

- **H1 (primary).** M2 reduces mean ECE by ≥ 0.20 absolute vs M0, averaged over the 9 models.
  *Decision:* if H1 fails, the label-shift diagnosis is wrong and we report the collapse as
  unexplained; we do NOT search for a third mechanism post-hoc in this paper.
- **H2.** M2 recovers ≥ 60% of the M1 (oracle) ECE improvement — i.e. label-free estimation is
  most of the way to knowing the true prior.
- **H3.** Under M2, model *ranking* by coverage@80 is unchanged in its top-3 membership vs M0.
  *Rationale:* correction is monotone per subject, so a large reshuffle would indicate a bug, not a
  finding.
- **H4 (the architecture question, expected NULL).** Under M2, B6_full does **not** significantly
  beat the A1 control on coverage@80 (paired Wilcoxon, n = 24, α = 0.05).
  *Declared in advance:* we expect this to remain null. If it becomes significant we will report it
  as **exploratory and requiring replication**, not as a confirmed win — because the hypothesis was
  already falsified once at M0 (§1.1).
- **Non-negotiable.** ROC-AUC must be *unchanged* under M1–M3 (any monotone logit shift preserves
  ranking). Any ROC change > 1e-6 is a **bug**, not a result, and blocks reporting.

## 5. Metrics and statistics
Unchanged from the main protocol: PR-AUC, ROC-AUC, ECE, Brier, coverage@80%-accuracy, per-group
sensor-dropout PR drop. 5 seeds × 24 valid target subjects. Paired Wilcoxon vs A1, subject-level.
Report all four methods M0–M3 side by side; no method may be dropped from the table after the run.

## 6. What we will NOT do
- No re-tuning of architecture, epochs, learning rate, onboarding size, or embargo for transfer.
- No selecting `q` in M3 after seeing results (fixed at 0.15 here).
- No dropping the M0 uncorrected result from the paper.
- No re-labelling H4 from "expected null" to "hypothesis" after the fact.

## 6a. Validation status of the tooling (2026-08-01)
`transfer_calibrate.py` self-tested in the CPU sandbox on a correctly simulated label shift:
- EM recovers the target prior to **0.8002** (truth 0.80); EM shift 1.994 vs oracle 1.993.
- ECE 0.155 → **0.003** after M2.
- **ROC invariance check passes exactly (max |ΔROC| = 0.0)** across M1–M3 — confirming the
  corrections are monotone and cannot manufacture a discrimination gain.
A first, malformed simulation (which double-applied the shift) made EM appear to fail; it was the
simulation that was wrong, and finding that is what produced §2a. Logged here deliberately.

## 6b. RESULTS (run 2026-08-01, after freeze — nothing above was edited)

**Validation gate passed first:** M0 reproduces the GPU engine **exactly** (max abs diff = 0.000000
on pr, roc, ece, brier, cov_acc80, all 9 models) after replacing the metric implementations with
verbatim copies from `cpdm_hopkan_v3.py`. An earlier draft of `transfer_calibrate.py` used my own
reimplementations and did **not** match — in particular it inverted `risk_coverage_accuracy`
(the engine computes **accuracy at 80% coverage**, not coverage at 80% accuracy). Bug found and
fixed before any result was read; the paper's §5 wording was corrected accordingly.

### D0 — outcome: **branch 2 (representation failure). Prior correction cannot help.**
| Diagnostic | Value | Predicted by pure label shift |
|---|---|---|
| p < 0.01 or p > 0.99 | **89.1%** | — |
| 0.1 < p < 0.9 | 3.2–10.2% | — |
| mean predicted prob | 0.31–0.46 | 0.645 |
| confidently wrong | **35.6–51.5%** | — |

Saturation, not mis-centring. logit ≈ −16.1; a +2.00 shift → −14.1 → p = 7e-7.

### Hypotheses
| ID | Prediction | Result |
|---|---|---|
| H1 | M2 cuts mean ECE by ≥ 0.20 | **FAIL** — ΔECE = **+0.0004** |
| H2 | M2 recovers ≥ 60% of oracle | **FAIL** (oracle itself only −0.0284) |
| H3 | ranking stable under correction | **HOLDS** |
| H4 | B6 still not > control (expected null) | **HOLDS, and worse**: Δ = −0.0270, p = 0.0017 |
| — | ROC invariance | **HOLDS** across M1/M2/M3 (max |ΔROC| = 0.0) |

Mean ECE: none 0.4836 · onboard_anchor **0.4199** · em_prior 0.4839 · oracle 0.4552.

**Per §2b decision rule: no repair claim is made.** The collapse is reported as covariate-shift /
saturation-driven, with M0–M3 retained in the paper table to *demonstrate* that prior correction —
even with oracle knowledge of the target prior — is insufficient.

**Not done, deliberately:** temperature scaling (which divides rather than shifts logits and *could*
unsaturate) was NOT in this spec. Adding it now would be post-hoc selection. It requires a v2
pre-registration and a fresh run.

## 7. Implementation
`transfer_calibrate.py` (post-hoc; consumes saved per-window logits, no retraining). Requires
`cpdm_transfer.py --save_preds`, which dumps `transfer_predictions.csv`
(model, seed, subject, split[onboard|score], logit, prob, y). Run once, evaluate M0–M3 offline in
the CPU sandbox.
