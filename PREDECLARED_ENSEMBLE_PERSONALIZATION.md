# PREDECLARED SPEC v3 — Ensemble Baselines, Personalization Placebo, Seed Extension

**Status: FROZEN 2026-08-02, before any run.** Written after the §6p pre-hardware fortification
audit (`fortify_probe.py`, `FORTIFY_PROBE_RESULTS.txt`) identified two threats to the paper's single
significant result. Nothing below may be edited after the first run executes; corrections go in a
v4 section with a stated reason, and any value written here that later proves wrong stays visible.

This is the **fourth** frozen pre-registration, following `HOPKAN_V3_HOPFIELD_REDESIGN.md`,
`PREDECLARED_TRANSFER_CALIBRATION.md`, and `PREDECLARED_EPOCH_SWEEP.md`.

---

## 1. Motivation — the headline result has exactly two exposed flanks

The paper rests on one significant positive: **B6_full > A1_KANGRU on selective accuracy at 80%
coverage, Δ = +0.0200, paired Wilcoxon p = 0.0351, n = 96** (`sweep_s2_merged/`, E\* = 5). Every
other axis promised in the strategic reframe (§2 of `MASTER_INDEX.md`) is a null or untested:
calibration is a null, sensor dropout is a null across all four groups, faithfulness has only ever
been tested against a *random* attribution baseline, and personalization has **never been directly
tested at all**.

The §6p audit found two ways a reviewer removes that one positive:

| # | Threat | Evidence |
|---|---|---|
| **T1** | **Multiplicity.** Read as 8 model-vs-control comparisons, Holm-adjusted p = 0.281, BH-FDR = 0.281. Nothing survives. | §6p |
| **T2** | **The ensemble objection.** Averaging the 4 existing seeds' saved probabilities for the plain control gives cov80 = 0.9188 vs single B6 = 0.9200. Ensembling both sides leaves Δ = +0.0148, **p = 0.184 ns**. | §6p |

Both are answerable and both answers are already latent in the work. T1 is answered by the existing
HE4 pre-registration plus more seeds. T2 is answered by **inference cost** and by **personalization**
— an ensemble is ~4× the compute and **structurally cannot** adapt to a wearer's own baseline. This
spec declares, before any data, exactly how those two answers will be tested and what result would
force us to abandon them.

### 1a. Verified cost figures (measured 2026-08-02, `param_counts.json`, `mac_counts.json`)

Confirmed with torch against the real modules, superseding the analytic estimates in §6p:

| | params | MACs / window | vs B6 |
|---|---|---|---|
| A1_KANGRU (control) | 32,321 | 160,000 | 0.88× / 0.95× |
| **B6_full** | **36,835 (1.140× A1)** | **168,576 (1.054× A1)** | 1.00× |
| 4-member A1 ensemble | 129,284 | 640,000 | **3.510× / 3.797×** |

**Caveat declared now:** MACs exclude the non-multiply cost of B-spline basis evaluation in
`KANLinear.b_splines` (comparisons, divisions, Cox–de Boor recursion), which is real work on an MCU
and is **not** captured by any FLOP counter. The on-device measurement in Phase 3 is therefore the
binding number; if measured latency contradicts the MAC ratio, **the measurement wins** and this
section is annotated, not deleted.

---

## 2. Arms — all must appear in the final table; none may be dropped for being unflattering

| ID | Arm | Definition |
|---|---|---|
| **E0** | single A1 (existing) | `sweep_s2_merged`, seeds 0–3, E\* = 5 |
| **E1** | deep ensemble, M = 4 A1 | 4 independently-seeded A1 per LOSO fold, probabilities averaged |
| **E2** | MC-dropout A1, T = 16 | see §2a — **requires a retrained variant** |
| **E3** | single B6 (existing) | `sweep_s2_merged`, seeds 0–3, E\* = 5 |
| **E4** | deep ensemble, M = 4 B6 | symmetry control for E1 |
| **P-shuf** | personalization placebo | subject *i* scored with subject σ(*i*)'s personal memory, σ a fixed-seed derangement |
| **P-zero** | memory-presence control | B6 scored with `personal_keys=None` |

### 2a. E2 requires a retrained variant — declared, not discovered later

`cpdm_hopkan_v3.py` contains **no `nn.Dropout` anywhere**. "Enable dropout at score time" is
therefore not implementable on the existing A1. E2 is defined as a **retrained** variant
**A1-drop**: a single `nn.Dropout(p=0.1)` immediately before `risk_head`, trained identically
(E\* = 5, same optimiser, loss, `pos_weight`, seeds 0–3), scored with dropout active for T = 16
stochastic passes.

**Mandatory companion report:** A1-drop's *single-pass, dropout-off* metrics must be reported
alongside E2. If A1-drop's single-pass cov_acc80 differs from E0 by more than 0.01, the dropout
insertion changed the baseline and **E2 is reported as a different model, not as "A1 with MC-dropout"**.

### 2b. Confidence definitions — fixed now, because this choice decides the comparison

The existing engine derives confidence two ways (`score_stream`): from the uncertainty head when
present (B6), otherwise margin confidence `|p − 0.5| + 0.5` (A1). For the new arms:

- **E1/E4 (a) margin:** `|p̄ − 0.5| + 0.5` on the mean probability.
- **E1/E4 (b) disagreement:** confidence = `−Var_m(p_m)` across members, rank-normalised.
- **E2 (a) margin** on the mean of T passes; **E2 (b)** `−Var_t(p_t)`.

**HP1 is scored against whichever of (a) or (b) is BETTER for the ensemble.** This is deliberately
biased against our own hypothesis: disagreement-based uncertainty is the deep ensemble's canonical
strength, and testing against its weaker form would be a rigged comparison. Both variants are
reported in full regardless.

### 2c. P-shuf construction and its declared asymmetry

For LOSO fold *i*, personal keys are normally built by `build_personal_keys` from subject *i*'s own
first 30 windows (onboarding), encoded by fold *i*'s model. P-shuf instead encodes subject σ(*i*)'s
onboarding windows **with fold *i*'s own model**, where σ is a derangement (σ(i) ≠ i) over the 24
valid LOSO subjects, fixed by seed 1234 and written to `placebo_e5/derangement.json` before scoring.

**Declared asymmetry, and it is conservative against us:** σ(*i*) is a *training* subject for fold
*i*, so the donor's onboarding windows were seen during training while the true subject's were not.
If anything this advantages the donor memory. A B6 > P-shuf result under this handicap is therefore
a *stronger* claim than a symmetric design would give, and a B6 ≈ P-shuf result is correspondingly
*weaker* evidence of no effect. Both readings are stated now so neither can be chosen after seeing
the numbers.

**P-shuf keeps the online trusted update active** (it runs on the donor memory). **P-zero disables
both** the personal memory and its online update, because `score_stream` cannot grow keys from
`None`. P-zero therefore tests "is the personal-memory pathway doing anything at all", not "is the
update doing anything"; B5 vs B6 remains the update-isolating comparison.

---

## 3. Hypotheses and decision rules — numeric thresholds declared before data

| ID | Prediction | If it fails |
|---|---|---|
| **HP1** | B6 is **non-inferior to E1** on `cov_acc80` within a margin of **0.01** (i.e. E1 − B6 < 0.01, one-sided) | Report it. The paper becomes *"a memory that approaches a deep ensemble's selective accuracy at ~¼ the inference cost, and additionally personalizes and explains."* Still publishable, still honest. **Do not drop the arm.** |
| **HP2** | **B6 > P-shuf** on `cov_acc80`, paired Wilcoxon **p < 0.05** | **Major negative result, reported as prominently as the headline.** The memory would be helping through capacity, not personhood. The method name (the "P" in CPDM), the §1 contribution list, and the patent claims all require revision. Flag immediately; do not soften. |
| **HP3** | **B6 > P-zero** on `cov_acc80`, **p < 0.05** | The personal-memory pathway contributes nothing; B6 collapses toward B1 and the dual-memory claim is unsupported. |
| **HP4** | With seeds 0–9 (**n = 240**), **B6 > A1** on `cov_acc80` at **p < 0.05**, and ideally surviving **Holm correction** across the 8-model exploratory family | **The headline was a 4-seed artifact.** Demote to "a consistent but not significant advantage", and move the paper's centre of gravity to the coverage-curve effect, the cost argument, and the negatives. |
| **HP5** | E4 > E1 on `cov_acc80`, **p < 0.05** (the memory's advantage survives ensembling both sides) | Expected to fail — §6p already measured p = 0.184 at 4 seeds. Declared so the failure is on record as *predicted*, not discovered. |
| **Guard-1** | E1/E2/E4 must not alter any individual model's weights. **ROC of E0 must be bit-identical** to `sweep_s2_merged` for the shared seeds. | Any difference is a bug; blocks all reporting. |
| **Guard-2** | Running the patched runner with `--ensemble 1` reproduces `sweep_s2_merged/sweep_folds.csv` to **< 1e-9** on all five metrics. | The bug is in the new code, not the engine. This gate has already caught three real bugs. |

**HP2 is the dangerous one and is declared deliberately**, in the same spirit as HE4 in
`PREDECLARED_EPOCH_SWEEP.md`. It is the only experiment that tests the inventive core, and it is the
single most important result for the patent — prior-art challenges turn on whether a claimed
limitation is functionally necessary or merely decorative. We are running it knowing it can
invalidate the name of the method.

### 3a. Seed count is fixed at 10, now

Seeds 0–9. **No seeds will be added after seeing the p-value.** If p sits just above 0.05 at n = 240,
that is the result.

---

## 4. Multiplicity policy — declared in advance

- **Primary endpoint (single, inherited from HE4):** B6_full vs A1_KANGRU on `cov_acc80`. One
  comparison. Reported unadjusted, with the pre-registration cited as the justification.
- **Secondary:** HP1, HP2, HP3, HP5 and the 8-model exploratory family. All reported with
  **Holm-adjusted** p alongside raw p.
- **Post-hoc, permanently labelled as such:** the §6p coverage sweep (Δ = +0.0187 over 50–100%,
  p = 0.0103), the direct B6-vs-ablation tests, and the per-subject sensitivity analysis. These are
  robustness analyses. **The coverage-curve result never becomes the primary endpoint
  retroactively**, no matter how much more persuasive it is.
- The paper must state openly that the grid-wide reading of the primary result does **not** survive
  correction (Holm p = 0.281), and that the defense is pre-registration, not statistics.

---

## 5. Metrics and statistics

Unchanged from spec v2: PR-AUC, ROC-AUC, ECE, Brier, **selective accuracy at 80% coverage**
(`cov_acc80` = accuracy over the most-confident 80% of windows), saturated fraction,
confidently-wrong rate. Paired Wilcoxon at subject level. All new arms scored by the **existing
metric functions, called verbatim** — no reimplementation.

**Cost reporting is mandatory** for every arm in the final table: parameters, MACs/window, and
(after Phase 3) measured on-device latency and energy.

---

## 6. Implementation constraints

- **`cpdm_hopkan_v3.py` must not be touched.** Every prior result stays reproducible. All new
  behaviour goes in `epoch_sweep.py` behind the flags `--ensemble M`, `--mc_dropout T`,
  `--shuffle_personal`, `--zero_personal`.
- Guard-2 (§3) runs **before** any new arm is trusted.
- Every new arm saves per-window predictions (`--save_preds`) so the analysis is auditable and
  re-runnable on CPU.

---

## 7. What we will NOT do

1. No threshold in §3 is relaxed after seeing data.
2. No endpoint is swapped. The primary stays B6-vs-A1 on `cov_acc80`.
3. No seed is dropped, and no seeds are added beyond 0–9 to chase significance.
4. No arm is removed for being unflattering — specifically not E1, E2, or P-shuf.
5. The §6p coverage sweep is never retroactively promoted to primary.
6. If HP2 fails, we do not quietly rename the method and move on. The failure is reported in the
   abstract.
7. No post-hoc tuning of the derangement seed, the dropout rate, T, or M.

---

## 7a. AMENDMENTS — made 2026-08-02 during Phase 0.3, **BEFORE ANY RUN**

Recorded rather than silently applied. Nothing above is edited; these override where stated.
No hypothesis or threshold in §3 is relaxed by any amendment.

### A1 — Guards 1 and 2 as written are UNACHIEVABLE; restated (reason: a reproducibility defect)

While patching the runner we found that the original per-fold seed was

```python
set_seed(seed * 100 + (abs(hash(row + str(E_budget))) % 97))
```

and **Python salts `str` hashes per process** (`PYTHONHASHSEED` is random by default). Verified
empirically: three fresh processes returned 55, 71, 33 for the same input. **The per-fold weight
initialisation of every run to date is therefore not recoverable**, and no amount of care can
bit-reproduce `sweep_s2_merged`. Guard-1 ("ROC of E0 must be bit-identical to the existing
`sweep_s2_merged` values") and Guard-2 ("`--ensemble 1` reproduces `sweep_s2_merged/sweep_folds.csv`
to < 1e-9") both presuppose a reproducibility the project does not have.

**Scope of the damage — deliberately stated in full:**
- No published number is *wrong*. The seed is a nuisance parameter; all reported results are means
  over 4 seeds × 24 subjects, and the protocol, splits, and metrics are unaffected.
- What is lost is **exact fold-level re-execution**. The paper's reproducibility checklist must say
  this plainly rather than implying bitwise reproducibility.
- The §6p `fortify_probe.py` gate (1.1e-16) is **unaffected** — it recomputes metrics from *saved
  predictions* and never retrains.

**Restated guards (this is what `gate_v3.py` enforces):**
- **Guard-1′** — the patched runner with `--ensemble 1` must reproduce a **verbatim copy of the
  original fold loop**, both executed in the same process under a pinned `PYTHONHASHSEED`, to
  **< 1e-9** on all five metrics. This isolates the *code change*, which is what the guard was
  actually for. ✅ **PASSED at 0.000e+00** for A1_KANGRU and B6_full (the latter exercising the
  slow online-update scoring path).
- **Guard-2′** — the placebo flags must perturb the predictions of models that have a personal
  memory, and must be **exactly inert** for models that do not. ✅ **PASSED**.
- **Guard-3′ (new)** — the derangement must be fixed-point-free, bijective, and reproducible.
  ✅ **PASSED**.

**Forward fix:** seeding now uses SHA-256 (`--seed_scheme stable`, the default), which is stable
across processes, and `manifest.json` records the scheme and `PYTHONHASHSEED`. A `legacy` scheme is
retained **only** so the gate can compare against the old code. **Consequence to disclose in the
paper:** seeds 0–3 in `sweep_s2_merged` were drawn under the old salted scheme and seeds 4–9
(Phase 1.1) under the stable one, so the merged 10-seed set mixes two initialisation draws. This is
statistically immaterial — all are random inits — but it is stated rather than hidden.

### A2 — HP1 is scored against three confidence variants, not two (reason: fairness to the baseline)

§2b declared two ensemble confidence variants, (a) margin on the mean probability and (b)
member disagreement. Implementation added a third, **native_mean** — the mean of members' own
confidences, which for B6 preserves the uncertainty head and for A1 is the margin. Excluding it
could understate the ensemble.

**HP1 is therefore scored against the best of all three for the ensemble arm.** This makes our own
hypothesis strictly harder to satisfy; §7 forbids relaxing a threshold in our favour, and this moves
in the opposite direction. All three are reported for every arm (`cov_acc80_native`,
`cov_acc80_margin`, `cov_acc80_disagree`).

### A3 — an early observation, logged now so it cannot become a post-hoc story

During gate development, on a deliberately under-trained probe (1 epoch, 1 subject — **not
evidence**), swapping subject *i*'s personal memory for a donor's changed the risk logit by only
~1e-3 and the predicted probability by at most 6.4e-3; zeroing the memory entirely moved it by at
most 2.8e-2. If that magnitude persists at E\* = 5 across all subjects and seeds, **HP2 will fail**.

This is recorded **before** the real run so that, whichever way HP2 lands, we cannot later claim we
expected the outcome. It is a single-fold smoke observation at 1/5 of the training budget and
carries no inferential weight.

---

## 8. RESULTS (appended after execution — append only, never edit above this line)

_Nothing yet. Runs are Phase 1.1 (seeds 4–9), 1.2 (ensemble + MC-dropout), 1.3 (placebo)._
