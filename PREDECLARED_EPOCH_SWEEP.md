# PREDECLARED SPEC v2 — Saturation Repair: Epoch Sweep, Early Stopping, Temperature Scaling

**Status: FROZEN 2026-08-01, before any run.** Written after the v1 transfer/calibration study
(`PREDECLARED_TRANSFER_CALIBRATION.md`) concluded that the failure is representation-level
saturation, not prior shift. Nothing below may be edited after Stage 1 executes; changes go in a
v3 section with a stated reason.

---

## 1. Motivation — two independent signals point at over-training

| Evidence | Source |
|---|---|
| Zenodo ROC **~0.91 at 2 epochs → ~0.83 at 60 epochs** | `ZENODO_V3_RUN_STATE.md` seed-0 smoke vs full |
| Faithfulness returned **all-NaN at 60 epochs** from sigmoid saturation | §5.5, engine bug #1 |
| **89.1%** of transfer predictions pinned at p<0.01 / p>0.99 | v1 spec §6b, D0 |
| **36–52%** of transfer windows **confidently wrong** | v1 spec §6b, D0 |
| Even an **oracle** prior shift recovers only 0.028 ECE | v1 spec §6b |

The engine trains a fixed 60 epochs with **no early stopping and no validation monitoring**
(`train_model`, `cpdm_hopkan_v3.py`). The hypothesis under test: **the 60-epoch budget is itself the
defect** — it drives logits to saturation, destroying calibration, abstention quality and transfer,
while also *reducing* LOSO ROC.

This is a claim about our own protocol, not about the architecture. If it holds, every result in
§5–§6 of the paper was measured on an over-trained model, and the corrected numbers replace them.

## 2. Design — staged, to bound GPU cost

### Stage 1 — epoch sweep (cheap, decides E*)
- Models: **A1_KANGRU (control) and B6_full only.** Two models is enough to locate the optimum and
  keeps cost at ~0.5× a single full-grid seed.
- Epoch budgets: **E ∈ {5, 10, 20, 40, 60}** (60 = current protocol, the incumbent).
- Seeds: **0, 1, 2** (3 seeds).
- Dataset: **Zenodo LOSO**, identical protocol otherwise (onboard 30, embargo 5, 24 valid subjects).
- **E\* is selected by inner-validation ECE + ROC on TRAINING subjects only** (see §4 selection
  rule). E\* is **NOT** selected by looking at test metrics.

### Stage 2 — full grid at E\* (confirmatory)
- All 9 models, seeds 0–3, Zenodo LOSO, epochs = E\*. Direct replacement for the §5 grid.
- Plus the WESAD→Zenodo transfer re-run at E\*.

### Stage 3 — post-hoc temperature scaling (applies to Stage 2 outputs, no retraining)
- **T fitted on held-out SOURCE-domain labelled data only** (source labels are legitimately
  available; target labels are never used). Single scalar T minimising source-validation NLL,
  searched over T ∈ [0.5, 10] by golden-section, 50 evals.
- Applied as `logit / T`. Reported alone (**T**) and combined with the v1 EM prior shift
  (**T + M2**), because temperature *unsaturates* and the shift *re-centres* — they address
  different defects and are not redundant.

## 3. Arms to report (all must appear in the final table; none may be dropped)
| ID | Arm |
|---|---|
| **P0** | incumbent: 60 epochs, no early stop, no temperature (current paper numbers) |
| **P1** | E\* epochs, no early stop |
| **P2** | early stopping on inner-validation ECE (patience 5, max 60, min 5) |
| **P3** | P1 + temperature scaling (source-fitted) |
| **P4** | P1 + temperature + EM prior shift |

## 4. Selection rule for E\* (binding, decided now)
Within each training fold, hold out **20% of training SUBJECTS** (GroupKFold, never windows) as an
inner validation set. For each E, compute inner-validation **ECE** and **ROC**.
**E\* = the smallest E whose mean inner-validation ECE is within 1 SE of the minimum**, ties broken
by higher inner-validation ROC. Smallest-within-1-SE is chosen deliberately to favour the less
over-trained model. Test-set metrics play **no part** in choosing E\*.

## 5. Hypotheses and decision rules

| ID | Prediction | If it fails |
|---|---|---|
| **HE1** | At E\*, Zenodo LOSO **ROC ≥ 0.86** (vs 0.8258 for the A1 control at 60 ep) | Report that the 2-epoch ROC advantage was a small-budget artifact; keep 60-epoch numbers as canonical. |
| **HE2** | At E\*, **saturated fraction (p<0.01 or p>0.99) < 50%** in transfer (vs 89.1%) | Saturation is not epoch-driven; the architecture/loss is implicated. Report as such. |
| **HE3** | At E\*, **transfer ECE improves ≥ 0.15** vs the 60-epoch baseline (0.4836 mean) | The transfer collapse is not repairable by training budget alone. |
| **HE4** | The in-domain **B6 > A1 selective-accuracy win survives** at E\* (paired Wilcoxon p < 0.05) | The §5.3 headline was an over-training artifact — **this would be a major negative result and must be reported as prominently as the original claim.** |
| **HE5** | Temperature scaling (P3) beats prior shift alone (v1 M2) on transfer ECE by ≥ 0.10 | Post-hoc rescaling is insufficient; only retraining helps. |
| **Guard** | ROC must be **identical** between P1 and P3 (temperature is monotone) | Any difference > 1e-6 is a bug and blocks reporting. |

**HE4 is the dangerous one and is declared deliberately.** If the paper's one significant positive
result does not survive a better-trained control, we report that. We do not keep the 60-epoch
number because it is more flattering.

## 6. Metrics and statistics
Unchanged: PR-AUC, ROC-AUC, ECE, Brier, **selective accuracy at 80% coverage** (`cov_acc80` — note
the v1 naming correction), per-group sensor-dropout PR drop, deletion/insertion faithfulness.
Paired Wilcoxon vs A1 at subject level. Plus a new reported diagnostic: **saturated fraction** and
**confidently-wrong rate**, both of which must be reported for every arm.

## 6a. STAGE 1 RESULTS (run 2026-08-01, after freeze — nothing above was edited)

720 folds = 3 seeds × 24 subjects × 5 budgets × 2 models.

### E\* selection (inner-validation only, per the binding §4 rule)
| E | inner-val ECE | inner-val ROC | inner-val saturation |
|---|---|---|---|
| **5** | **0.1154** | **0.8861** | **0.4903** |
| 10 | 0.1218 | 0.8743 | 0.6061 |
| 20 | 0.1227 | 0.8645 | 0.7446 |
| 40 | 0.1379 | 0.8482 | 0.8603 |
| 60 | 0.1383 | 0.8462 | 0.8789 |

1-SE threshold = 0.11856 → **eligible = {5} → E\* = 5.** Inner-val ECE *and* ROC agree; both are
monotone in the same direction, so the selection is unambiguous.

### Test side (reported; played no part in selection)
| E | ROC | PR | ECE | Brier | Acc@80cov | saturated | conf-wrong |
|---|---|---|---|---|---|---|---|
| **5** | **0.8905** | 0.9836 | 0.1428 | 0.1113 | 0.9127 | **0.5180** | **0.0258** |
| 10 | **0.8999** | 0.9841 | 0.1338 | 0.1111 | 0.9187 | 0.6456 | 0.0370 |
| 20 | 0.8739 | 0.9771 | 0.1269 | 0.1156 | 0.9228 | 0.7717 | 0.0572 |
| 40 | 0.8476 | 0.9696 | 0.1227 | 0.1178 | 0.9264 | 0.8840 | 0.0788 |
| 60 | 0.8276 | 0.9656 | 0.1198 | 0.1159 | 0.9280 | 0.9033 | 0.0848 |

### Paired tests, E=5 vs E=60 within model (n=72)
| Model | metric | E=5 | E=60 | Δ | p |
|---|---|---|---|---|---|
| A1 | ROC | 0.8928 | 0.8237 | **+0.0690** | 3.2e-04 |
| A1 | saturation | 0.5125 | 0.9016 | **−0.3891** | 2.4e-13 |
| A1 | ECE | 0.1408 | 0.1195 | +0.0213 | 0.167 (ns) |
| A1 | Acc@80cov | 0.9045 | 0.9241 | −0.0197 | 0.237 (ns) |
| B6 | ROC | 0.8883 | 0.8315 | **+0.0568** | 3.3e-03 |
| B6 | saturation | 0.5236 | 0.9050 | **−0.3813** | 2.5e-13 |
| B6 | ECE | 0.1448 | 0.1201 | +0.0247 | 0.112 (ns) |
| B6 | Acc@80cov | 0.9209 | 0.9318 | −0.0110 | 0.607 (ns) |

**Verdict on the motivating hypothesis: CONFIRMED.** Training 12× less gives **significantly better
discrimination** (+0.06–0.07 ROC) and **halves saturation** (0.90 → 0.51), with **no significant
cost** to ECE or selective accuracy. The 60-epoch protocol was over-training.

### Hypotheses
| ID | Result |
|---|---|
| **HE1** ROC ≥ 0.86 at E\* | **PASS** — 0.8905 (and 0.8999 at E=10) |
| **HE2** saturation < 50% | **BORDERLINE in-domain** — 0.518 at E\*, just above the 0.50 line; the binding transfer test is Stage 2 |
| **HE3** transfer ECE −0.15 | pending Stage 2 transfer re-run |
| **HE4** B6 > A1 survives | **MIXED — see below** |
| Guard | pending Stage 3 |

### HE4 in detail (paired Wilcoxon, n=72)
| E | Δ Acc@80cov (B6 − A1) | p |
|---|---|---|
| 5 (**E\***) | **+0.0164** | 0.081 (ns) |
| 10 | +0.0139 | **0.0093** |
| 20 | +0.0102 | **0.0445** |
| 40 | +0.0170 | **0.0004** |
| 60 | +0.0077 | 0.092 (ns) |

The memory advantage is **positive at every budget** and significant at 10/20/40, but **not
significant at E\*=5** — where the effect size is actually the second largest (+0.0164), so this
reads as higher variance at very short training rather than a vanished effect. Note also that the
original §5.3 claim (60 epochs) is **ns here** (p=0.092) at n=72; this Stage-1 run is not a direct
replication (it withholds 20% of training subjects for inner validation, so each model sees less
data), but it does mean the headline result is **borderline and needs Stage 2's larger n**.
We do **not** move E\* to 40 to obtain significance — the rule is binding.

### ⚠️ Methodological discrepancy to disclose (found 2026-08-01)
Inner-validation ECE and test ECE move in **opposite** directions with epochs
(inner-val 0.115→0.138 worsening; test 0.143→0.120 improving). Two causes, both real:
1. **Different scoring paths.** Inner-val is scored with a plain forward pass
   (`personal_keys=None`); test is scored through `score_stream` with the personal memory and
   trusted update. They are not the same estimator.
2. **In-domain ECE rewards saturation under prevalence imbalance.** At ~80% positives, a model
   that is confidently *right* scores well on ECE, so test ECE improves as the model saturates —
   the very failure mode that destroys transfer.
**Consequence:** ECE was a defensible but imperfect selection criterion. It happened to pick the
right budget here (inner-val agreed with ROC), but the disagreement is itself a reportable finding:
*in-domain ECE is a poor model-selection criterion under prevalence imbalance.* A saturation-aware
criterion belongs in a **v3 pre-registration**, not a post-hoc edit of this one.

## 6b. STAGE 2 RESULTS (run 2026-08-01, after freeze — nothing above was edited)

864 folds = 4 seeds × 24 subjects × 9 models, all at **E\*=5**. Seed-by-seed on Colab, concatenated
here (`sweep_s2_merged/`); seeds are independent so this is identical to a single run.

### In-domain, full grid at E\*=5
| Model | ROC | PR | ECE | Brier | Acc@80cov | saturated | conf-wrong |
|---|---|---|---|---|---|---|---|
| A0_GRU | 0.9139 | 0.9824 | 0.1453 | 0.1084 | 0.9029 | 0.4560 | 0.0206 |
| A1_KANGRU (control) | 0.8966 | 0.9841 | 0.1458 | 0.1134 | 0.9000 | 0.5204 | 0.0237 |
| A2_FlatMLP | 0.9081 | 0.9833 | 0.1430 | 0.1181 | 0.8941 | 0.5935 | 0.0372 |
| B1_globalonly | 0.8968 | 0.9853 | 0.1523 | 0.1154 | 0.8959 | 0.5003 | 0.0205 |
| B2_personalonly | 0.9003 | 0.9854 | 0.1498 | 0.1149 | 0.9002 | 0.5303 | 0.0262 |
| B3_dual_fixedgate | 0.8893 | 0.9841 | 0.1462 | 0.1130 | 0.8998 | 0.5180 | 0.0269 |
| B4_dual_gated | 0.8972 | 0.9841 | 0.1442 | 0.1133 | 0.9002 | 0.5260 | 0.0262 |
| B5_dual_update | 0.8984 | 0.9837 | 0.1480 | 0.1114 | 0.9057 | 0.5201 | 0.0251 |
| **B6_full** | 0.8895 | 0.9825 | 0.1437 | 0.1117 | **0.9200** | 0.5043 | 0.0262 |

### **HE4 — SURVIVES, and the effect roughly doubles** (paired Wilcoxon vs A1, n=96)
| Model | Δ Acc@80cov | p |
|---|---|---|
| **B6_full** | **+0.0200** | **0.0351 ✓** |
| B5_dual_update | +0.0056 | 0.545 |
| A0_GRU | +0.0029 | 0.823 |
| B2 / B4 | +0.0002 | ns |
| B3_dual_fixedgate | −0.0002 | 0.760 |
| B1_globalonly | −0.0041 | 0.703 |
| A2_FlatMLP | −0.0059 | 0.688 |

**B6_full is again the ONLY model that significantly beats the control**, and at E\*=5 the effect is
**+0.0200 vs +0.0082 at 60 epochs** — the properly-trained model shows a *larger* memory advantage.
Ablations remain ordered as before: removing any component loses the win. B6's ROC is
statistically indistinguishable from control (Δ=−0.0072, p=0.51), so the win still costs nothing.

### Transfer at E\*=5 — HE2 and HE3 both FAIL
| Diagnostic (transfer) | E=60 | E=5 | Target |
|---|---|---|---|
| saturated fraction | 0.8905 | **0.6714** | < 0.50 → **FAIL** |
| confidently wrong | 0.4219 | **0.3095** | — (improved) |
| mean ECE (9 models) | 0.4836 | **0.4510** (Δ = −0.033) | ≤ −0.15 → **FAIL** |
| mean ROC | 0.7812 | 0.7656 | — (slightly worse) |
| mean Acc@80cov | 0.5151 | 0.5370 | — (slightly better) |

Shorter training **substantially reduces** saturation under shift (0.89 → 0.67) and confidently-wrong
predictions (0.42 → 0.31), but **does not repair transfer calibration**: ECE improves by only 0.033
against a pre-registered target of 0.15, and transfer ROC does not improve at all.

**Conclusion — the two failures have different causes.** Over-training was the in-domain defect:
fixing it buys +0.06–0.07 ROC, halves in-domain saturation, and *strengthens* the memory result.
The cross-domain collapse is a **separate, unsolved problem** that survives both the prior
correction (v1) and the training-budget fix (v2). We report it as such and claim no repair.

Under transfer, B6 is again **significantly worse** than the control on selective accuracy
(Δ=−0.0232, p=0.0056), while B4_dual_gated is significantly *better* (Δ=+0.0215, p=0.0106) — a
different ablation wins in-domain vs out-of-domain, which is itself worth reporting.

### Hypothesis scorecard
| ID | Result |
|---|---|
| **HE1** ROC ≥ 0.86 at E\* | **PASS** (0.8905 Stage 1; 0.8966 control / 0.9139 A0 Stage 2) |
| **HE2** transfer saturation < 50% | **FAIL** (0.6714, improved from 0.8905) |
| **HE3** transfer ECE −0.15 | **FAIL** (−0.0325) |
| **HE4** B6 win survives at E\* | **PASS** (+0.0200, p=0.0351, n=96 — larger than at 60 ep) |
| **HE5 / Guard** temperature | **BLOCKED — see §6c** |

## 6c. Stage 3 is blocked (implementation gap, disclosed)
`fit_temperature.py` requires **held-out SOURCE-domain labelled predictions** to fit T without
touching target labels. No such file exists: `cpdm_transfer.py --save_preds` saves only target-side
predictions, and the onboarding rows carry `y = -1`. Fitting T on the Zenodo target predictions
would be target-label leakage and is forbidden by §7.

**Unblocking run (source-domain LOSO at E\*=5, cheap):**
```
python epoch_sweep.py --stage 2 --npz wesad_v2_causal_sequences_len6.npz \
    --out ./wesad_e5 --epochs 5 --seeds 0 1 2 3 --save_preds
```
This yields labelled held-out WESAD predictions; then
`fit_temperature.py --source_preds wesad_e5/sweep_predictions.csv --target_preds transfer_e5/transfer_predictions.csv`.
Given HE2/HE3 failed, the prior expectation for HE5 is **weak** — temperature can unsaturate the
33% of predictions still pinned, but 67% saturation means most of the damage is structural.

## 6d. STAGE 3 RESULTS — temperature scaling (run 2026-08-02, after freeze)

Unblocked by a WESAD LOSO run at E\*=5 (`wesad_e5/`, 4 seeds × 15 subjects × 9 models, 74,880
prediction rows, source label rate 0.442). **T fitted on source labels only; target labels never
touched.** Fitted temperatures **2.62 – 4.42** (mean ≈ 3.0) — i.e. the trained logits are ~3× too
large, confirming systematic overconfidence independent of the epoch budget.

### ⚠️ CORRECTION (2026-08-02, after the pooling bug was fixed)
The first Stage-3 pass computed ECE by **pooling all subjects per model**, while the engine and
`transfer_calibrate.py` average **per subject**. That inflated the apparent temperature benefit by
roughly 2× and produced a claim ("temperature + prior beats even the oracle prior shift") that is
**false under correct aggregation**. `fit_temperature.py` has been fixed to per-subject averaging;
a validation gate now confirms its uncorrected arm reproduces `transfer_calibrate.py` to 4.5e-5.
The numbers below are the corrected ones. The buggy values are recorded for the record:
*(pooled/wrong: P3 Δ −0.037, P4 Δ −0.075).*

### Saturation: eliminated by temperature
| arm | saturated fraction |
|---|---|
| P1 none | 0.6687 |
| **P3 temperature** | **0.0018** |
| P4 temperature + EM prior | 0.1344 |

Temperature does what an additive shift structurally cannot: it **unsaturates**, confirming the
v1 §2a diagnosis that the failure is *scale*, not *location*. (P4 re-saturates partially because the
per-subject EM shift pushes some already-rescaled logits back toward the rails.)

### Calibration: all six arms, per-subject, directly comparable
| arm | mean ECE | Δ vs none |
|---|---|---|
| P1 none | 0.4510 | — |
| M2 EM prior (shift, label-free) | 0.4445 | −0.0065 |
| **P3 temperature (label-free)** | 0.4360 | −0.0150 |
| M3 onboarding-anchored (shift, label-free) | 0.4209 | −0.0301 |
| **P4 temperature + EM prior (label-free)** | 0.4178 | −0.0333 |
| **M1 oracle prior (shift, NOT deployable)** | **0.3715** | **−0.0795** |

**Corrected conclusions:**
1. **The oracle prior shift remains the single best correction** (−0.0795) — the earlier claim that
   P4 beat it was a pooling artifact and is **withdrawn**.
2. Among **deployable, label-free** methods, **P4 (temperature + EM prior) is best** (−0.0333),
   followed by the onboarding-anchored shift (−0.0301). Temperature alone (−0.0150) beats the EM
   prior shift alone (−0.0065), consistent with scale being the larger defect.
3. **Every correction is small.** The best label-free method removes 7% of the excess ECE; even the
   oracle removes only 18%. ECE 0.42 remains ~3× the in-domain 0.144.
4. **Saturation and calibration decouple.** P3 drives saturation to 0.2% yet improves ECE by only
   0.015 — *eliminating overconfidence at the output does not restore calibrated probabilities.*
   This is the strongest evidence that the transfer failure is representational, not output-layer.

### Guard: PASS
ROC identical before/after temperature for all nine models, **max |ΔROC| = 0.00e+00** (exact).

### HE5 verdict
> HE5: temperature (P3) beats prior shift alone (M2) on transfer ECE by ≥ 0.10.

P3 − M2 = 0.4360 − 0.4445 = **−0.0085**. Directionally correct, an order of magnitude short of the
threshold. **HE5 FAILS** — and fails harder under correct aggregation than it appeared to under the
buggy one. Threshold not relaxed.

### Final scorecard for spec v2
| ID | Result |
|---|---|
| HE1 ROC ≥ 0.86 at E\* | **PASS** |
| HE2 transfer saturation < 50% | **FAIL** by retraining (0.669); **achieved post-hoc** by temperature (0.002) — but ECE barely moves |
| HE3 transfer ECE −0.15 | **FAIL** (best label-free −0.033; oracle −0.080) |
| HE4 B6 win survives at E\* | **PASS** (+0.0200, p=0.0351) |
| HE5 temperature beats prior by ≥0.10 | **FAIL** (−0.0085 after the pooling fix) |
| Guard ROC invariance | **PASS** (0.00e+00) |

**Two of five hypotheses pass. The in-domain story is fixed and stronger; the cross-domain story is
better understood and still unrepaired.** No claim of a transfer fix is made.

## 7. What we will NOT do
- Choose E\* by test performance, or re-choose it after seeing Stage 2.
- Tune learning rate, batch size, architecture, onboarding size, or embargo in this study.
- Drop P0 (the incumbent) from any table.
- Report P3/P4 without P1, or temperature without the ROC-invariance guard.
- Silently replace the §5 numbers: if Stage 2 changes them, **both** are shown, with the 60-epoch
  numbers labelled as the over-trained protocol.
- Re-run with more seeds until a p-value crosses 0.05.

## 8. Implementation
`epoch_sweep.py` (Stage 1 + 2, GPU) and `fit_temperature.py` (Stage 3, CPU, post-hoc).
Both reuse the engine verbatim; `train_model` is extended with optional early stopping via a new
keyword only — **the default 60-epoch path is unchanged** so all existing results remain
reproducible.

## 9. Cost estimate
Stage 1 ≈ 0.5 × one full-grid seed × 3 seeds ≈ **1.5–2 h**.
Stage 2 at E\*=20 ≈ 23 min/seed × 4 ≈ **1.5 h** + transfer re-run ≈ 0.5 h.
Stage 3 ≈ minutes on CPU. **Total ≈ 4 h GPU.**
