# MASTER INDEX — CPDM-HopKAN project (single source of truth)

_Created 2026-07-15 by consolidating ~30 drifting MD files. **Paste THIS file to resume in a new chat.**_
_When docs conflict, THIS file wins. Older files are kept for history but marked below._

---

## 1. What this project actually is (current truth)

A wearable **physiological-strain early-warning** method and a small hardware/paper/patent effort.
Course project: CS 4511 "Intelligent Computing using ML", III yr / V sem, Chennai Institute of
Technology, student **Vision (Rayhan)**. Stated goal: **a research paper + a patent** on the
**inventive core** below, pursued to the highest reachable venue, but only via reproducible,
leakage-free, honestly-reported, IRB/IP-compliant work.

**Inventive core (fixed):** a **KAN encoder** fused with a **Modern Hopfield associative memory**,
specifically as **CPDM-HopKAN** = Causal, Personalized, Dual-Memory KAN–Hopfield:
- KAN temporal encoder over short causal windows (len-6 sequences, 25 features),
- **dual Hopfield memory**: a global memory + a per-wearer *personal* memory built from the
  wearer's own trusted baseline,
- **gated fusion** of the two memories,
- **trusted online update** of the personal memory,
- **uncertainty / abstention** head (say "unsure" instead of a confident wrong alarm).

**Motivating application:** heat-stroke early warning. **Honesty constraint (do not violate):**
no public labelled exertional-heat-stroke dataset exists, and WESAD is a **stress proxy, not heat**.
So the claim is *"early detection of rising physiological strain,"* with heat stroke as the
motivating extreme — NOT a validated heat-stroke detector.

---

## 2. Why the Hopfield memory exists (the strategic reframe — READ THIS)

The inconvenient V2/V3 finding: a plain **KAN-GRU (no Hopfield)** matches or beats full CPDM-HopKAN
on raw discrimination AUC. If AUC is the only judge, the memory is dead weight and the paper/patent
collapse to "a KAN for time-series," which is not defensible.

**Reframe (the whole strategy):** the Hopfield memory is NOT for raising AUC. It delivers what a
discriminative net structurally cannot — (a) **personalization** from the wearer's own baseline,
(b) **calibrated uncertainty / abstention**, (c) **graceful degradation under sensor dropout**,
(d) an **auditable, faithful evidence trace** per alarm. Judge every result on THOSE axes, plus the
paired test vs the KAN-GRU control — never on raw AUC alone.

---

## 3. Where we are NOW (2026-08-02) — READ THIS FIRST

**All PRE-REGISTERED experiments are complete.** Paper is at **v0.6**
(`CPDM_HopKAN_Paper_Draft_v0.6.docx`, 14pp).
⚠️ **2026-08-02 UPDATE.** A zero-cost audit of the saved predictions (**§6p**) found **two threats
to the headline claim** (multiplicity; a 4-seed ensemble of the plain control nearly matches B6) and
**one free upgrade** (the win is a whole-coverage-curve effect, p=0.0103, not a single point).
**Three cheap runs are now required BEFORE hardware.**
### ➜ **THE PLAN IS §3A. Read §3A first, then §6p for the evidence behind it. Nothing else in this
file is a to-do list.**

| Workstream | Status |
|---|---|
| **Zenodo in-domain grid (primary benchmark)** | ✅ DONE at the corrected budget E\*=5 — `sweep_s2_merged/` (864 folds = 4 seeds × 24 subj × 9 models) |
| **Epoch/budget study** | ✅ DONE — `sweep_s1/` (720 folds); E\*=5 selected by frozen rule |
| **WESAD→Zenodo transfer** | ✅ DONE — `transfer_e5/` (+ `transfer_out/` at the old 60-epoch budget) |
| **Calibration repair (label shift)** | ✅ DONE — failed; `transfer_e5/calibrated/` |
| **Calibration repair (temperature)** | ✅ DONE — partial; `transfer_e5/temperature/`, needs `wesad_e5/` |
| **Faithfulness at E\*=5** | ✅ DONE — `faith_e5/`, improved vs 60 ep |
| **Figures** | ✅ `figs_e5/` (9 figs). `zenodo_v3_figs/`, `cpdm_v3_figs/` = SUPERSEDED |
| **Paper §1–§6, §8, §9** | ✅ full prose + citations |
| **Paper §7 hardware** | 🔶 build package ready, components in hand, **nothing built yet** — now load-bearing (§3A Phase 3) |
| **v3 pre-registration** (ensemble + personalization) | ✅ **FROZEN 2026-08-02** — `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` (HP1–HP5 + 2 guards) |
| **Cost verification (Phase 0.1)** | ✅ DONE — `param_counts.json`, `mac_counts.json`; B6 = 1.140× A1 params, 1.054× MACs; 4× ensemble = 3.80× B6 |
| **Seed extension 4→10 (HP4)** | ⬜ Phase 1.1 — ~35 min GPU, no new code needed |
| **Ensemble + MC-dropout baseline (HP1)** | ⬜ Phase 1.2 — answers the strongest objection |
| **Personalization placebo (HP2/HP3)** | ⬜ Phase 1.3 — **untested inventive core; critical for the patent** |
| **Non-neural baseline / faithfulness-vs-A1 / lead time** | ⬜ Phase 2 |
| **Course review deck** | ⬜ NOT STARTED — needs `figs_e5/fig_paired_delta.png` + `fig_epoch_sweep.png` |
| **IP / patent** | 🔶 `INVENTION_DISCLOSURE.md` draft; **university IP office + counsel before ANY disclosure** |
| **IRB** | 🔶 draft only; blocks all human data beyond builder self-test |

### THE HEADLINE RESULT (canonical, E\*=5, n=96 paired)
**B6_full vs A1 KAN-GRU control, selective accuracy @80% coverage: 0.9200 vs 0.9000,
Δ = +0.0200, paired Wilcoxon p = 0.0351.** B6 is the **only** model in the 9-model grid that
significantly beats the control on any axis. ROC parity (Δ = −0.0072, p = 0.51) ⇒ no discrimination
cost.
**The completeness claim is now TESTED (§6p), not assumed:** B6 beats B1/B4/B3/B2 directly
(p = 0.003–0.036) but **B6 − B5 is +0.0143, p = 0.115 ns** — so the correct wording is *"the full
stack beats every ablation, significantly for 4 of 5; the uncertainty head alone does not reach
significance."* Do not write "every ablation loses it" unqualified.
⚠️ **This p = 0.0351 does NOT survive Holm/BH correction across the 8-model family (adj. p = 0.281).**
The defense is that HE4 pre-registered it as the single primary endpoint — that must be *stated* in
the paper, and Phase 1.1 exists to move it off the boundary.

### THE THREE HONEST NEGATIVES (all pre-registered, none removed)
1. **Calibration is a null** — ECE 0.1437 (B6) vs 0.1458 (control), indistinguishable.
2. **Transfer collapses** — ECE 0.14 → 0.45. Resists label-shift correction *even with an oracle
   target prior* (oracle recovers only 18% of excess), survives the budget fix, and persists after
   temperature removes saturation entirely (67% → 0.2% of predictions at the rails, ECE improves
   just 0.015). **Saturation and calibration decouple ⇒ the failure is representational.**
3. **Our own 60-epoch protocol was over-trained** — cost 0.06–0.07 ROC and drove ~90% of predictions
   to the rails. Found by testing our own published numbers. Fixing it made the headline *stronger*
   (+0.0082 → +0.0200).

### Immediate next actions
**→ FOLLOW §3A BELOW. It is the complete, ordered, no-deviation plan from here to submission.**

### Key gotchas a new chat MUST know
- `cov_acc80` = **accuracy over the most-confident 80% of windows**, NOT coverage at 80% accuracy.
  (I had this backwards once; corrected 2026-08-01.)
- Any post-hoc analysis code must reproduce the engine **exactly** — always run that gate first.
  `transfer_calibrate.py` and `fit_temperature.py` both do; both had bugs caught this way.
- Three pre-registrations are FROZEN: `HOPKAN_V3_HOPFIELD_REDESIGN.md`,
  `PREDECLARED_TRANSFER_CALIBRATION.md`, `PREDECLARED_EPOCH_SWEEP.md`. Results are appended, never
  edited. Do not relax a threshold after seeing data. **A fourth is due in Phase 0.2.**
- **The primary endpoint is `cov_acc80`, B6_full vs A1_KANGRU, pre-registered as HE4.** The §6p
  coverage-sweep result (p=0.0103) is **post-hoc** and must stay labelled post-hoc — it is a
  robustness analysis, never retroactively the primary endpoint.
- **`epoch_sweep.py` already has a `--rows` flag** — the seed extension (Phase 1.1) needs no new
  code. Only the ensemble/MC-dropout/placebo arms do.
- WESAD is a **saturated** control (ROC ~0.99), not evidence for the memory. Zenodo is primary.
- System name = **StrainSentry** ("HeatGuard" is taken). Method name CPDM-HopKAN unchanged.

## 3A. THE EXECUTION PLAN — from here to the peak
_Written 2026-08-02 after the §6p audit. **This is the path. Do not reorder, do not skip, do not
substitute.** Every step states WHY it exists, the EXACT command, what to HAND BACK, the
ACCEPTANCE CRITERION, and what to do IF IT FAILS. A step with no acceptance criterion is not done._

### 3A.0 The strategic picture — read this once, it explains the whole order

The paper currently rests on **one** significant result (B6 > A1 on selective accuracy) with
**p = 0.0351 at n = 96**. Everything else is a null or a negative. That is a single point of
failure, and the §6p audit found two ways a reviewer can knock it over:

1. **Multiplicity** — read as 8 comparisons, Holm/BH push p to 0.281.
2. **The ensemble objection** — averaging 4 seeds of the plain control gives cov80 = 0.9188 vs
   single B6 = 0.9200. "Your memory buys what four copies of your baseline buy for free."

Both are answerable, and the answers are *already latent in the work* — they just have not been
measured or written down. The plan below closes them in the cheapest possible order:

- **Threat 1 is answered by pre-registration + more seeds.** HE4 in `PREDECLARED_EPOCH_SWEEP.md`
  already names B6-vs-A1 as the single primary hypothesis. That defense must be *stated*, and the
  p-value must be moved off the 0.05 boundary by running more seeds. Cheap.
- **Threat 2 is answered by cost, and by personalization.** Analytic counts (§3A.1) say
  **B6 = 36,835 params vs A1 = 32,321 (1.14×), while a 4-member A1 ensemble is 129,284 (3.51× B6)
  and ~3.9× the MACs per window.** So B6 reaches ensemble-grade selective accuracy at roughly a
  quarter of the inference budget — and on a coin-cell wearable, inference budget *is* the design
  constraint. Second, an ensemble **structurally cannot personalize** to a wearer's own baseline;
  the placebo test (§3A.5) is what proves our personalization is real rather than decorative.

**Consequence — the hardware chapter got promoted.** §7 is no longer a nice-to-have appendix. The
measured on-device latency/energy of B6 vs a 4× ensemble **is the rebuttal to the strongest
objection against the paper**. Build it with that number as the goal, not just as a demo.

**And the honest bound, stated up front:** if the seed extension moves p the wrong way, or the
placebo shows personalization does nothing, the claim shrinks and we report that. This project's
value is its discipline. Do not trade that for a stronger-sounding sentence.

---

### PHASE 0 — free, no GPU, do this first (one Claude session)

#### 0.1 Verify the parameter and FLOP counts
**Why:** the entire compute-matched rebuttal to Threat 2 rests on these numbers. They are currently
**analytic estimates computed without torch** and must be confirmed against the real modules.

**Run on any machine with torch (30 seconds):**
```python
import torch, json
from cpdm_hopkan_v3 import make_model
out={}
for r in ["A0_GRU","A1_KANGRU","A2_FlatMLP","B1_globalonly","B2_personalonly",
          "B3_dual_fixedgate","B4_dual_gated","B5_dual_update","B6_full"]:
    m=make_model(r,25,6)
    out[r]=dict(params=sum(p.numel() for p in m.parameters()),
                buffers=sum(b.numel() for b in m.buffers()))
print(json.dumps(out,indent=2)); json.dump(out,open("param_counts.json","w"),indent=2)
```
**Hand back:** `param_counts.json`.
**Acceptance:** A1 ≈ 32,321 and B6 ≈ 36,835 (±2%), so B6/A1 ≈ 1.14×.
**If it fails:** if B6 turns out to be ≫1.5× A1, the compute-matched argument weakens and Phase 1.2
must be re-scoped to compare against a *parameter-matched* wider A1 instead of a 4× ensemble. Tell
Claude the real numbers before writing anything.

#### 0.2 Write the v3 pre-registration — **FROZEN BEFORE ANY RUN**
**Why:** three frozen pre-registrations are what make this project credible. Phase 1 introduces
three new hypotheses; running them unregistered would break the pattern precisely where scrutiny
will be highest. This is non-negotiable and it is the reason 0.2 comes before 1.1.

**Deliverable:** `PREDECLARED_ENSEMBLE_PERSONALIZATION.md`, matching the structure of
`PREDECLARED_EPOCH_SWEEP.md`. It must contain:
- **Arms:** E0 single A1 (existing) · E1 deep ensemble of M=4 independently-seeded A1 ·
  E2 MC-dropout A1 (T=16 passes) · E3 single B6 (existing) · E4 ensemble of M=4 B6 ·
  **P-shuf** = B6 with subject *i* given subject *j*'s personal memory (derangement, fixed seed) ·
  **P-zero** = B6 with the personal memory zeroed at score time.
- **Hypotheses with numeric thresholds, declared before data:**
  - **HP1** — B6 ≥ E1 on cov_acc80 within a 0.01 non-inferiority margin. *(The real question:
    does the memory match an ensemble at ~¼ the cost?)*
  - **HP2** — B6 > P-shuf on cov_acc80, paired Wilcoxon p < 0.05. **This is the personalization
    test and it is the dangerous one** — if the wearer's *own* baseline is worth no more than a
    stranger's, the "P" in CPDM is not doing work and must be reported as such, prominently.
  - **HP3** — B6 > P-zero, p < 0.05 (memory presence matters at all).
  - **HP4** — with seeds 0–9 (n = 240), B6 > A1 on cov_acc80 holds at p < 0.05 **and** survives
    Holm correction across the 8-model exploratory family.
  - **Guard** — E1/E2/E4 must not change any single model's weights; ROC of E0 must be bit-identical
    to the existing `sweep_s2_merged` values for the shared seeds.
- **Multiplicity policy, declared in advance:** B6-vs-A1 on `cov_acc80` is the single **primary**
  endpoint (inherited from HE4). Everything else is secondary and reported with Holm-adjusted p.
  The coverage sweep of §6p is declared **post-hoc** and will be labelled as such forever.
- **§ "What we will NOT do":** no threshold relaxed after seeing data; no endpoint swapped; no seed
  dropped; no arm removed for being unflattering; the §6p coverage-curve result never becomes the
  primary endpoint retroactively.

**Acceptance:** the file exists, is committed, and its hypotheses/thresholds are never edited again.

#### 0.3 Patch the runner for the new arms
**Why:** `epoch_sweep.py` already supports `--rows`, so **step 1.1 needs no code at all**. Only 1.2
and 1.3 need new code.
- Add `--ensemble M` (train M independently-seeded copies of a row, average probabilities and
  confidences at score time, then run the *existing* metric functions verbatim).
- Add `--mc_dropout T` (enable dropout at score time, T passes, mean prob, confidence from mean).
- Add `--shuffle_personal` (derangement of subject→personal-memory assignment, fixed seed) and
  `--zero_personal`.
- **Hard rule:** do not touch `cpdm_hopkan_v3.py`. Every prior result must stay reproducible.
- **Validation gate before use** (the rule that has already caught three real bugs): run the new
  script with `--ensemble 1` and confirm it reproduces `sweep_s2_merged/sweep_folds.csv` to < 1e-9
  on all five metrics. If it does not reproduce, the bug is in the new code, not the engine.

#### 0.4 Zero-compute writing fixes (can be done in the same session)
1. Add a **multiplicity paragraph** to §5.3 — state that HE4 pre-registered B6-vs-A1 as the single
   primary endpoint, give Holm-adjusted values for the exploratory family, and concede openly that
   the grid-wide reading does not survive correction.
2. Add the **coverage sweep** (§6p table) to §5.3 as an explicitly-labelled **post-hoc** robustness
   analysis, with the mechanistic reading: the advantage lives in confidence ordering and vanishes
   at 100% coverage, which is what a real selective-prediction effect should look like.
3. Add **per-subject sensitivity**: 51/96 folds better, 14/24 subjects positive, Δ +0.0200 → +0.0136
   with the top-2 subjects removed.
4. Add the **direct B6-vs-ablation tests** (4 of 5 significant; B6−B5 ns) to §5.3 — this converts
   "every ablation loses it" from an assumption into a tested claim, with its caveat.
5. Add the **null sensor-dropout paired tests** to §5.4 (all four groups ns) — an honest negative
   that is currently missing.

---

### PHASE 1 — the three blocking runs (~2.5–3 h GPU total, all at E\*=5)

> Run in this order. 1.1 is the cheapest and most valuable. Do not start 1.2 before 0.2 is frozen.

#### 1.1 Seed extension 4 → 10 on A1 + B6 only ⏱ ~30–40 min
**Why:** moves the primary p-value off the 0.05 boundary and directly buys headroom against the
multiplicity objection. Needs **no new code**.
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./sweep_s2_seeds4to9 --epochs 5 --seeds 4 5 6 7 8 9 \
    --rows A1_KANGRU B6_full --save_preds
```
**Hand back:** the whole `sweep_s2_seeds4to9/` folder.
**Acceptance (HP4):** merged over seeds 0–9 (n = 240), B6 − A1 on `cov_acc80` is positive with
p < 0.05, and ideally survives Holm across the 8-model family.
**If it fails:** if p rises above 0.05 with more seeds, **the headline was a 4-seed artifact.** Say
so, demote the claim to "a consistent but not significant advantage," and pivot the paper's centre
of gravity onto the coverage-curve effect + the cost argument + the negatives. Do not add seeds
until it turns significant — the seed count is fixed at 10 by this document, now, before the run.

#### 1.2 Ensemble + MC-dropout baselines ⏱ ~60–75 min
**Why:** this is the objection that would sink the paper at a good venue. Answer it ourselves.
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./ens_e5 --epochs 5 --seeds 0 1 2 3 --rows A1_KANGRU B6_full \
    --ensemble 4 --mc_dropout 16 --save_preds
```
**Hand back:** `ens_e5/`.
**Acceptance (HP1):** B6 is non-inferior to the 4-member A1 ensemble within 0.01 on `cov_acc80`,
**and** the verified cost table shows B6 at ≲ ⅓ the ensemble's MACs and parameters.
**If B6 loses outright to the ensemble:** report it. The paper then becomes "a memory that matches
a deep ensemble's selective accuracy at a quarter the inference cost, and additionally personalizes
and explains" — still publishable, still honest, and the hardware measurement carries more weight,
not less. **Do not drop this arm.**

#### 1.3 Personalization placebo ⏱ ~30–40 min
**Why:** the "P" in CPDM-HopKAN is the inventive core and it has **never been directly tested**.
This is the single most important experiment for the *patent* — it is the evidence that the
"personal memory" limitation is functionally necessary rather than decorative. Prior art
challenges are won and lost on exactly that.
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./placebo_e5 --epochs 5 --seeds 0 1 2 3 --rows B6_full \
    --shuffle_personal --save_preds
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./zeromem_e5 --epochs 5 --seeds 0 1 2 3 --rows B6_full \
    --zero_personal --save_preds
```
**Hand back:** `placebo_e5/` and `zeromem_e5/`.
**Acceptance (HP2/HP3):** B6 > P-shuf, p < 0.05.
**If HP2 fails:** this is a **major negative result** and gets reported as prominently as the
headline — the memory helps, but not because it is *personal*. The method name and the patent
claims would both need revising. Flag it to Claude immediately; do not paper over it.

#### 1.4 Analysis (sandbox, no GPU)
Merge seeds 0–9, re-run `fortify_probe.py` on the enlarged set, score HP1–HP4 + Guard, append
results to the frozen spec (append only, never edit), and produce a **scorecard table** exactly like
the spec-v2 scorecard in §6k.

---

### PHASE 2 — Tier-2 strengtheners (cheap, high reviewer-value)

#### 2.1 Non-neural baseline ⏱ CPU, ~20 min
**Why:** every wearables-ML reviewer asks "did you try gradient boosting?" A0/A1/A2 are all neural,
so the question is currently unanswered. Run LOSO gradient boosting + L2 logistic regression on the
flattened 25×6 features, same splits, same metrics including `cov_acc80` (use predicted probability
as confidence). **Acceptance:** simply report it. **If a tree model wins on ROC**, that is an
important honest finding and it does *not* threaten the selective-accuracy claim — say both.

#### 2.2 Faithfulness B6 vs A1 ⏱ ~20 min GPU
**Why:** §5.5 currently compares B6 only against a *random* attribution baseline. "Auditable
evidence trace" is claimed as an advantage **of the memory**, which requires beating the control,
not beating noise. Run the existing `--faithfulness` path for `A1_KANGRU` and add a paired
del/ins comparison. **If A1 is equally faithful**, drop faithfulness from the contribution list and
keep it as a descriptive property.

#### 2.3 Lead time — or soften the framing ⏱ CPU
**Why:** the paper is framed as *early* warning and contains **no timing result** (verified: only
retired HeatGuard files mention lead time). Either compute time-from-onset-to-first-sustained-alarm
on the Zenodo label transitions, or remove "early" from the claims. **Do not leave it unsupported.**

---

### PHASE 3 — Hardware (§7) — now load-bearing, not decorative

Order, per `HARDWARE_PLAN.md` + `hardware/BENCH_TEST_PROTOCOL.md`:
1. **Breadboard first — NOT the PCB.** The PCB design is unvalidated; a respin costs weeks.
2. I²C scan → expect **0x44 / 0x48 / 0x57 / 0x68**. Any missing address = wiring or pull-up issue,
   fix before flashing.
3. Flash `hardware/heatguard_firmware_v2.ino`.
4. Run `hardware/BENCH_TEST_PROTOCOL.md` end to end.
5. **THE CRITICAL NEW MEASUREMENT — this is what answers Threat 2.** Measure, on-device:
   **(a)** inference latency per window for B6; **(b)** latency for a single A1;
   **(c)** latency for a 4-member A1 ensemble; **(d)** energy per inference for each (mA × ms);
   **(e)** flash and RAM footprint for each. Report as a table. **Expected from §3A.1:
   B6 ≈ 1.03× a single A1, and the 4× ensemble ≈ 3.9× B6.** If the measurement contradicts that,
   the measurement wins and §5/§7 both get rewritten.
6. Also capture: sampling-rate table, battery life, an EDA-dropout trace, and a photo of the rig.
7. **No human data beyond the builder's own safe self-test until IRB approval.** This is a hard
   stop, not a formality.

**Hand back all of it** → §7 gets written from real numbers, and §1 gains the cost sentence.

---

### PHASE 4 — Paper to v1.0
1. Fold in Phase 0.4 writing fixes, Phase 1 results, Phase 2 results, Phase 3 hardware table.
2. Rewrite the **abstract** so the claim is precisely: *the memory matches a deep ensemble's
   selective accuracy at ~¼ the inference cost, personalizes in a way an ensemble cannot, and does
   so with three honest negatives (calibration null, transfer collapse, our own protocol was a
   confound).*
3. Update the **contribution list** — remove any contribution Phase 1/2 failed to support.
4. Regenerate figures from the merged 10-seed grid; add a **coverage-curve figure** (it is the most
   persuasive single plot available) and a **cost-vs-selective-accuracy scatter** (B6 vs ensemble vs
   MC-dropout) — that scatter is the figure that wins the ensemble argument visually.
5. Final honesty pass: every number traceable to a CSV; every negative still present; every
   post-hoc analysis labelled post-hoc.
6. Rebuild `.docx`, render to PDF, read it end to end before anyone else does.

### PHASE 5 — Course review deck
Blocked on one input from Ray: **slide count, audience, and duration.** Build from `figs_e5/` +
the new coverage-curve and cost figures. Lead with the honest-negatives framing — it is the most
distinctive thing about this project and it reads as maturity, not weakness.

### PHASE 6 — IP and disclosure — **HARD GATE**
**No preprint, no arXiv, no public repo, no conference submission, no LinkedIn post, until the
university IP office and counsel have cleared it.** Public disclosure before filing can destroy
patentability in most jurisdictions. Bring them: `INVENTION_DISCLOSURE.md`, `PRIOR_ART_SCAN.md`
(note the MDPI *Sensors* 2026;26(8):2556 overlap on the hardware BOM), and — crucially — the
**Phase 1.3 placebo result**, which is the empirical evidence that the personalization limitation
is functionally necessary. Only after clearance: choose venue and submit.

---

### 3A.9 Copy-paste opener for the new chat
> Read `MASTER_INDEX.md` in this folder, especially **§3A (the execution plan)** and **§6p (the
> pre-hardware audit)**. All pre-registered experiments are complete; the paper is at v0.6. We are
> at **Phase 0** of §3A. Start with **0.1 (verify parameter counts)** and **0.2 (write
> `PREDECLARED_ENSEMBLE_PERSONALIZATION.md`, frozen before any run)**. Do not deviate from the plan
> order, do not relax a threshold after seeing data, and run the reproduce-the-engine validation
> gate before trusting any new analysis code.

### 3A.10 Progress tracker — tick these as they land
```
PHASE 0  [x] 0.1 param counts verified   [x] 0.2 v3 pre-reg FROZEN
         [x] 0.3 runner patched + gate passed   [x] 0.4 writing fixes (+ reproducibility disclosure)
         ** PHASE 0 COMPLETE. Run sheet = COLAB_PHASE1_RUN.md (6 commands, ~3h) **
PHASE 1  [ ] 1.1 seeds 4-9 (HP4)   [ ] 1.2 ensemble + MC-dropout (HP1)
         [ ] 1.3 placebo (HP2/HP3)   [ ] 1.4 analysis + scorecard appended
PHASE 2  [ ] 2.1 non-neural baseline   [ ] 2.2 faithfulness vs A1   [ ] 2.3 lead time
PHASE 3  [ ] breadboard  [ ] I2C scan  [ ] firmware  [ ] bench protocol
         [ ] **cost table B6 vs 4x ensemble**  [ ] battery + dropout trace + photo
PHASE 4  [ ] paper v1.0   [ ] figures regenerated   [ ] final honesty pass
PHASE 5  [ ] deck
PHASE 6  [ ] IP office cleared   [ ] venue chosen   [ ] submitted
```

---

## 4. File map — what's CURRENT vs SUPERSEDED vs HISTORICAL

### ✅ CURRENT — the live engine, data, results, run guides
- `cpdm_hopkan_v3.py` — **the experiment engine** (KAN + dual Hopfield + gate + update + abstention;
  A0–A2, B1–B6 ablation rows; LOSO; C1–C6 metrics). PATCHED (logit faithfulness + numpy2 trapezoid).
- `cpdm_hopkan_v3.ipynb` — Colab version of the engine.
- `analyze_v3_results.py` — CSVs → figures + `cpdm_v3_figs/RESULTS_NARRATIVE.md`.
- `merge_zenodo_seeds.py` — torch-free merge of seed-by-seed runs (validated).
- `build_features_and_sequences.py` / `build_zenodo_features.py` / `verify_feature_groups.py` — feature pipeline.
- Data: `wesad_v2_features.csv`, `zenodo_v2_features.csv`, `zenodo_v2_causal_sequences_len6.npz`.
- WESAD results: `cpdm_v3_folds.csv`, `cpdm_v3_summary.csv`, `cpdm_v3_paired.csv`,
  `cpdm_v3_faithfulness.csv`, `cpdm_v3_predictions.csv`, `cpdm_v3_figs/`.
- Run guides: `LAB_MACHINE_RUN_GUIDE.docx` (lab RTX, current plan), `COLAB_ZENODO_RUN.docx/.md`
  (Colab fallback), `ZENODO_V3_RUN_STATE.md` (live Zenodo state).
- Spec of record: `HOPKAN_V3_HOPFIELD_REDESIGN.md` (predeclared V3 hypothesis — frozen).
- **Audit (2026-08-02):** `fortify_probe.py` (post-hoc analysis of saved predictions; passes the
  reproduce-the-engine gate at 1.1e-16) + `FORTIFY_PROBE_RESULTS.txt` (its output). See §6p.
- **To be created in Phase 0:** `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` (4th frozen pre-reg),
  `param_counts.json`.
- Paper/IP/ethics drafts: `PAPER_DRAFT.md`, `INVENTION_DISCLOSURE.md`, `PRIOR_ART_SCAN.md`,
  `RELATED_WORK_V3.md`, `HARDWARE_PLAN.md`, `IRB_PILOT_PROTOCOL_DRAFT.md`.
- Deliverables: `CPDM_HopKAN_Review_v3.pptx`, `HeatGuard_HopKAN_Proposal_VenueAgnostic.docx`
  (proposal of record).

### 🟡 SUPERSEDED — same lineage, older; keep for history, don't act on
- `CPDM_V3_INDEX.md`, `CPDM_V3_README.md`, `MORNING_RUNBOOK.md`, `COLAB_RUN_STEPS.md`,
  `COLAB_ZENODO_STEPS.md` (Phase-1 build; features now done), `CODEX_HANDOFF.md` (long handoff;
  context absorbed here), `PHASED_PLAN.md`, `HOPKAN_V2_MASTER_PLAN.md`,
  `HOPKAN_V2_EXPERIMENT_PLAN.md`, `INVENTION_AND_PAPER_STRATEGY.md`, `WESAD_RESULTS_INTERPRETATION.md`
  (rules still valid; numbers here are canonical).
- `PROGRESS_LOG.md` — most detailed historical log; superseded by §3 above going forward.

### ⚪ HISTORICAL — earlier project generations (pre-heat / pre-CPDM); archival only
- `MASTER_NOTES.md`, `PAPER_PROPOSAL.md` (self-marked SUPERSEDED), `RELATED_WORK.md`
  (v1; use `RELATED_WORK_V3.md`), `HeatGuard_UNDERSTAND_FROM_ZERO.md` (Review-1 explainer),
  `PROGRESS.md`, `PROJECT_PROGRESS.md`, `Project_Ideas_and_Progress.md` (original
  **Hopfield-for-fraud/anomaly** direction — abandoned for heat/strain).
- Old artifacts: `HeatGuard_*` CSVs / `.pkl` / `.ipynb` / Review-1 PPTX / IEEE abstract —
  pre-V3; the "HeatGuard" *system* name is retired (see flags).
- `CLAUDE.md`, `AGENTS.md` — the standing "keep an MD log" instruction (not project content).

---

## 5. ⚠️ Contradictions & drift to be aware of
1. **Two project folders.** `MORNING_RUNBOOK.md` calls the active folder
   `...\Desktop\ML PBL V2`; we are working in `...\Documents\Claude\Projects\ML PBL`. The engine
   exists in both. **This (Documents\ML PBL) is the one Claude edits.** Reconcile or pick one.
2. **"HeatGuard" name is retired** (taken by MDPI Sensors 2026;26(8):2556 — which also overlaps our
   hardware BOM, see `PRIOR_ART_SCAN.md` §E). **RESOLVED: system name = `StrainSentry`** (method name
   **CPDM-HopKAN** unchanged; alternate name PulseSentinel). Propagate StrainSentry into the paper/deck/disclosure.
3. **Origin drift.** Project began as *Modern Hopfield for fraud/anomaly detection* (June docs),
   pivoted to heat/strain. Ignore the fraud framing in the HISTORICAL files.
4. **V2 one-class framing failed** — stored-memory HopKAN scored *below* Isolation Forest/OCSVM on
   the 25-feature table (`PROGRESS_LOG.md`). That's why V3 abandoned pure one-class and reframed the
   memory around calibration/abstention/dropout/faithfulness (§2). Don't revive the one-class claim.
5. **WESAD ≠ heat, and WESAD is saturated.** Repeated everywhere for good reason — keep the caveat
   in every writeup, and don't claim a WESAD "win" for the memory (§3).
6. **PR-AUC is not the headline on Zenodo** (positive prevalence ~80% → PR-AUC saturates). Report
   ROC, ECE/Brier, abstention, sensor-dropout, faithfulness.

---

## 6. Chronological work log (§6a–§6p)
> ⚠️ **This section is a HISTORICAL LOG, not a to-do list.** Its numbered "next actions" below are
> from **2026-07-18 and are obsolete** — every one of them is done (see §3). **For what to do next,
> use §3A only.** Read §6a–§6p for *how each result was obtained and what was already tried and
> rejected* — that context prevents repeating dead ends (label-shift correction, pure one-class
> framing, the 60-epoch protocol).

### 6-legacy. (obsolete 2026-07-18 action list, kept for the record)
1. Run + analyze **WESAD→Zenodo transfer** test (`cpdm_transfer.py`) — **UNBLOCKED 2026-08-01**
   (see §6c). Needs GPU: upload `cpdm_hopkan_v3.py`, `cpdm_transfer.py`, both npz to Colab/lab and run.
   Zenodo 5-seed grid itself is DONE (see §3 correction below).
2. Write the Zenodo B6 headline + paired table + figs into `PAPER_DRAFT.md` / `CPDM_HopKAN_Paper_Draft_v0.2.docx`.
3. IP: university IP office + counsel before any public disclosure/preprint.
4. Hardware: physically build (order parts, I²C scan, flash firmware v2, run bench-test protocol) —
   pending IRB approval for any human data beyond the builder's own safe self-test.

### 6a. Correction to §3 table (2026-07-18, from `ZENODO_V3_RUN_STATE.md`)
Zenodo is **DONE**, not partial: 4 seeds × 24 LOSO subjects × 9 models = 864 folds, merged +
analyzed. Headline: **B6_full is the only significant win vs the A1 KAN-GRU control**
(coverage@80%-acc Δ=+0.0082, p=0.0115); no AUC regret (ROC 0.81–0.85, not saturated); B1
global-only significantly worse on every axis. Two open items remain: the transfer test (blocked)
and writing these numbers into the paper.

### 6c. Transfer-test blocker CLEARED (2026-08-01)
The WESAD len-6 npz did not need a Colab/lab rebuild after all — `wesad_v2_features.csv`
(2755 windows, 15 subjects, exact 25-feature column order) was already on disk, and
`build_sequences()` is pure numpy/pandas. Wrote **`rebuild_wesad_npz.py`** (reuses the
contiguity + label-of-last-window logic verbatim) and regenerated
**`wesad_v2_causal_sequences_len6.npz`** in the sandbox:
- `X_seq (2605, 6, 25) float32`, `y (2605,) int64` labels `{1:1686, 2:919}`, 15 LOSO subjects, 0 NaNs.
- Keys/dtypes verified identical to the Zenodo npz → `cpdm_transfer.py` loader will accept it.

**Run command (Colab T4 or lab RTX; upload `cpdm_hopkan_v3.py` + `cpdm_transfer.py` + both npz):**
```
python cpdm_transfer.py --source_npz wesad_v2_causal_sequences_len6.npz \
    --target_npz zenodo_v2_causal_sequences_len6.npz \
    --out ./transfer_out --seeds 0 1 2 3 4 --epochs 60
```
Outputs `transfer_summary.csv` + `transfer_paired.csv` (Wilcoxon vs A1 control) → hand back here
for merge/analysis. **This is the distribution-shift test where the memory should earn its keep** —
judge on cov@80-acc / ECE / dropout / faithfulness, not raw AUC (§2).

Remaining open item after this: write the Zenodo B6 headline + paired table + figs into
`PAPER_DRAFT.md` / `CPDM_HopKAN_Paper_Draft_v0.2.docx` (can be done in parallel, no GPU needed).

### 6d. Paper results section WRITTEN (2026-08-01)
`PAPER_DRAFT.md` bumped **v0.1 → v0.2**. Filled from `zenodo_v3_merged/` (864 folds):
- **Abstract** rewritten with real numbers (PR 0.968 vs 0.967; cov@80 0.9344 vs 0.9262, p=0.012;
  faithfulness del 0.294 vs 0.592, ins 0.848 vs 0.584, both p<1e-15). StrainSentry name applied.
- **§4.1** now names Zenodo as the *primary* benchmark (9295 seq / 33 subj / 24 valid LOSO) and
  WESAD as the saturated source-domain control.
- **§5 fully written**: Table 1 (9-model grid + CIs), Table 2 (paired Δ + Wilcoxon p), then
  5.1 discrimination (no cost, not saturated) · 5.2 calibration = **null, reported as such** ·
  5.3 abstention = **the one significant win** · 5.4 sensor dropout (EDA matters, TEMP redundant —
  framed as a feature-set property, not a model claim) · 5.5 faithfulness + the two engine bugs ·
  5.6 WESAD saturated control · 5.7 five honest negatives (incl. B1 global-only significantly worse
  than no memory, and the single-seed reversal) · 5.8 takeaway.
- **§1 contribution 2, §6, §9** updated so no section still claims a calibration win.
- Computed fresh in-sandbox: faithfulness Wilcoxon p-values (n=96 model×seed evals) — del p=8.2e-17,
  ins p=2.0e-16; scipy installed.
- Still `[[fill]]`: §6 transfer results (run in flight), §7 hardware. Next doc task = port v0.2 into
  `CPDM_HopKAN_Paper_Draft_v0.2.docx`.

### 6e. TRANSFER TEST DONE — hypothesis FALSIFIED (2026-08-01)
`cpdm_transfer.py` ran on GPU (5 seeds, 60 ep). **The predeclared V3 prediction — that B6's
coverage advantage would widen under shift — is FALSIFIED.**
- B6_full cov@80 = 0.5017, **5th of 9**, below the A1 control (0.5359).
- **B1_globalonly (worst in-domain) is BEST under transfer** (0.5448). Ablation order reverses.
- **A2_FlatMLP (simplest) has best ROC (0.8381) and best ECE (0.4568).**
- Ranking survives (ROC 0.75–0.84) but **calibration collapses: ECE 0.115 → 0.457–0.574**,
  cov@80 0.93 → 0.42–0.54.
- ⚠️ STILL NEEDED: `transfer_paired.csv` for significance. With n=24 the 0.04 coverage spread may
  be noise — do NOT claim a B1 win until tested.

**Decision (Ray, 2026-08-01): do BOTH — report the negative result prominently AND attempt a
pre-registered fix.**

**Diagnosis + self-correction (important):** first read was "ECE ≈ prior gap (0.4487) ⇒ pure label
shift." A simulation check **refuted** that: under correctly simulated pure label shift
(π 0.353→0.802) a source-calibrated model gives mean posterior 0.645 and ECE **0.155** — ~⅓ of
observed. So there is **covariate shift / representation failure on top of label shift**, and
prior correction alone may not repair it. Logged in the spec rather than quietly dropped.

**New files:**
- `PREDECLARED_TRANSFER_CALIBRATION.md` — **FROZEN spec** written before any corrected run:
  diagnostic D0, methods M0 none / M1 oracle prior (upper bound) / M2 EM prior (label-free,
  primary) / M3 onboarding-anchored, hypotheses H1–H4 (H4 = "B6 still expected NULL"), decision
  rules, and a hard ROC-invariance bug-check. §6 "what we will NOT do" blocks post-hoc tuning.
- `transfer_calibrate.py` — post-hoc, torch-free, sandbox-runnable. **Self-validated:** EM recovers
  a simulated prior to 0.8002 (truth 0.80), ECE 0.155→0.003, max |ΔROC| = 0.0 exactly.
- `cpdm_transfer.py` **patched**: new `--save_preds` flag dumps `transfer_predictions.csv`
  (model, seed, subject, split[score|onboard], prob, logit, conf, y) — needed for post-hoc repair.
  Syntax verified; engine untouched.

**ACTION FOR RAY:** re-run transfer once with predictions saved (same cost as before):
`!python cpdm_transfer.py --source_npz wesad_v2_causal_sequences_len6.npz --target_npz zenodo_v2_causal_sequences_len6.npz --out ./transfer_out --seeds 0 1 2 3 4 --epochs 60 --save_preds`
then hand back the whole `transfer_out/` folder → I run D0 + M0–M3 in the sandbox (no GPU).

**Paper:** §6 fully rewritten as a negative result (6.1 falsification, 6.2 "ranking transfers,
probabilities do not", 6.3 which-shift + pre-registered correction, 6.4 heat future work).

### 6f. CALIBRATION REPAIR RUN — fix FAILED, diagnosis found (2026-08-01)
`transfer_out/` (with `--save_preds`) received; D0 + M0–M3 run in sandbox → `transfer_out/calibrated/`.

**Validation gate first — and it caught a real bug.** My `transfer_calibrate.py` metrics did not
reproduce the engine. Root cause: I had reimplemented `risk_coverage_accuracy` **backwards**. The
engine's `cov_acc80` = **accuracy over the most-confident 80% of windows**, NOT coverage at 80%
accuracy. Replaced all metrics with verbatim engine copies → M0 now matches the GPU run to
**0.000000 on all 5 metrics**. **`PAPER_DRAFT.md` §5 wording was wrong because of this and has been
corrected** (Table 1/2 headers, §5.3, abstract, §4.4, §9). Also: M0 must use the stored `prob`
column, not `sig(logit)` — saturated probs lose ordering when round-tripped through clipped logits.

**D0 = branch 2. The label-shift hypothesis is REJECTED.**
- **89.1%** of all target predictions are < 0.01 or > 0.99 (saturated); only 3–10% in 0.1–0.9.
- **35.6–51.5% of windows are CONFIDENTLY WRONG** (p>0.99 & y=0, or p<0.01 & y=1).
- logit ≈ −16.1; the +2.00 prior shift → −14.1 → p = 7e-7. Additive correction is powerless.
- Same root cause as the §5.5 faithfulness NaN bug: **sigmoid saturation from 60 epochs, no early
  stopping.** In-domain it was masked (confident *and* right); under shift it is catastrophic.

**All four methods (mean ECE over 9 models):** none 0.4836 · **onboard_anchor 0.4199** ·
em_prior 0.4839 · oracle 0.4552.
- **H1 FAIL** (M2 ΔECE = +0.0004, target was −0.20). **H2 FAIL.**
- **Even the ORACLE (knows true target prevalence) recovers only 0.028** → decisive ceiling.
- **H3/H4 HOLD**: B6 significantly *worse* than control (Δ=−0.0270, p=0.0017).
- ROC identical across M1/M2/M3 (max|ΔROC| = 0.0) → corrections provably monotone.
- Per the frozen §2b rule: **NO REPAIR CLAIM MADE.**

**Transfer significance (n=120):** B6 significantly worse than A1 on selective acc (p=0.0017), ECE
(p=0.0059), ROC (p=0.0004). A0/B1/B3/B5 also significantly worse. **A2_FlatMLP is the only model
statistically tied with control on selective acc (p=0.93) and significantly better on ROC
(p=0.0018).** So the earlier "B1 wins under transfer" read was wrong — B1 is significantly worse
than control; A2 (simplest) is the real standout.

**Paper §6 fully written** (6.1 falsification + significance, 6.2 ranking-vs-probabilities,
6.3 which-shift, 6.3.1 D0 saturation table, 6.3.2 all four methods + H1–H4 outcomes,
6.3.3 future work explicitly NOT claimed, 6.4 heat).

**NEXT (open):**
1. Temperature scaling (divides logits → *can* unsaturate) — needs a **v2 pre-registration** before
   running; deliberately not done inside this study.
2. Consider an early-stopping / fewer-epochs ablation to attack saturation at its source.
3. Port `PAPER_DRAFT.md` v0.2 → `CPDM_HopKAN_Paper_Draft_v0.2.docx`.
4. §7 hardware still `[[fill]]`.

### 6g. SATURATION-REPAIR STUDY PREPARED (2026-08-01) — v2 pre-reg + code + docx

**Rationale:** two independent signals say the **60-epoch budget is itself the defect** —
(a) Zenodo ROC ~0.91 @2ep → ~0.83 @60ep; (b) faithfulness NaN from saturation; (c) 89.1% saturated
+ 36–52% confidently-wrong under transfer. Attack the cause, not the symptom.

**New files (all validated in sandbox):**
- **`PREDECLARED_EPOCH_SWEEP.md`** — FROZEN spec v2. Staged design (Stage 1 sweep on 2 models →
  E*, Stage 2 confirmatory 9-model grid, Stage 3 temperature). Arms **P0–P4**. Hypotheses
  **HE1–HE5** + ROC-invariance guard. §7 "what we will NOT do".
  ⚠️ **HE4 is declared deliberately dangerous:** if the §5.3 B6 win does NOT survive better
  training, that is a major negative result and gets reported as prominently as the original claim.
  E* is chosen by **inner-validation only** (smallest E within 1 SE of min val-ECE — biased toward
  *less* over-training). Test metrics never used for selection.
- **`epoch_sweep.py`** — Stage 1 + 2 runner. Mirrors `train_model` exactly (same optimiser/loss/
  pos_weight/uncertainty term) and only adds probing + early stopping; **engine untouched, all
  prior results stay reproducible.** Records new `saturated_frac` + `conf_wrong_frac` per fold.
  Verified: subject-level inner split has **zero subject leakage**; E* rule provably never picks a
  budget larger than the argmin.
- **`fit_temperature.py`** — Stage 3, CPU. T fitted on **source labels only** (target labels never
  touched). Verified on synthetic over-confident data: **ECE 0.0688 → 0.0078, saturation
  0.467 → 0.106, ROC identical to 10 dp.** Temperature *divides* logits (unsaturates); the v1 prior
  shift only *adds* (re-centres) — which is why v1 failed and this may not.
- **`CPDM_HopKAN_Paper_Draft_v0.2.docx`** — paper ported from `PAPER_DRAFT.md` via pandoc, TOC +
  headings + both result tables. Rendered to PDF and visually checked (10 pages, tables correct).

**ACTION FOR RAY — Stage 1 (~1.5–2 h GPU). Upload `cpdm_hopkan_v3.py`, `epoch_sweep.py`, the Zenodo npz:**
`!python epoch_sweep.py --stage 1 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_s1`
→ prints **E\***; hand back `sweep_s1/`. Then Stage 2 at that E*:
`!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_s2 --epochs <E*> --seeds 0 1 2 3 --save_preds`
Optional arm P2: same but `--early_stop` instead of `--epochs`.

**Cost:** Stage 1 ≈ 1.5–2 h · Stage 2 ≈ 1.5 h · Stage 3 minutes on CPU. **≈ 4 h GPU total.**

### 6h. STAGE 1 DONE — OVER-TRAINING HYPOTHESIS CONFIRMED (2026-08-01)
`sweep_s1/` in (720 folds = 3 seeds × 24 subj × 5 budgets × 2 models). **E\* = 5** by the binding
inner-val rule (eligible set = {5}; inner-val ECE *and* ROC both monotonically favour E=5, so the
selection is unambiguous — my earlier worry that ECE would pick a large budget was based on a
seed-0 test-side eyeball and was wrong).

**Headline: the 60-epoch protocol was over-training. Training 12× less is significantly better.**
| Model | metric | E=5 | E=60 | Δ | p |
|---|---|---|---|---|---|
| A1 | ROC | 0.8928 | 0.8237 | **+0.0690** | 3.2e-04 |
| B6 | ROC | 0.8883 | 0.8315 | **+0.0568** | 3.3e-03 |
| A1 | saturation | 0.5125 | 0.9016 | **−0.3891** | 2.4e-13 |
| B6 | saturation | 0.5236 | 0.9050 | **−0.3813** | 2.5e-13 |
| both | ECE / Acc@80cov | — | — | small | **ns** (0.11–0.61) |

→ **+0.06–0.07 ROC and half the saturation, at no significant cost.** Every §5/§6 number in the
paper was measured on an over-trained model. HE1 **PASS** (0.8905 ≥ 0.86). HE2 borderline in-domain
(0.518 vs the 0.50 line) — the binding test is transfer, in Stage 2.

**HE4 (the dangerous one) is MIXED — B6 Δ Acc@80cov vs A1, n=72:**
E=5 **+0.0164 (p=0.081 ns)** · E=10 +0.0139 (p=0.0093 ✓) · E=20 +0.0102 (p=0.0445 ✓) ·
E=40 +0.0170 (p=0.0004 ✓) · E=60 +0.0077 (p=0.092 ns).
Positive at every budget, significant at 10/20/40, **ns at E\*=5** (largest-but-one effect size →
looks like variance, not absence). ⚠️ The original §5.3 headline (60 ep) is **also ns here** —
Stage 1 isn't a direct replication (20% of training subjects withheld for inner val), but the
result is **borderline and needs Stage 2's larger n**. **E\* was NOT moved to 40 to buy
significance** — the rule is binding.

**⚠️ Disclosed methodological discrepancy:** inner-val ECE and test ECE move in *opposite*
directions with epochs. Causes: (1) inner-val uses a plain forward pass, test uses `score_stream`
with personal memory — different estimators; (2) at ~80% prevalence, in-domain ECE *rewards*
saturation. Reportable finding in its own right: **in-domain ECE is a poor selection criterion
under prevalence imbalance.** A saturation-aware criterion → v3 pre-reg, not a post-hoc edit.

**ACTION FOR RAY — Stage 2 (full 9-model grid at E\*=5, ~4× cheaper than the old runs):**
`!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_s2 --epochs 5 --seeds 0 1 2 3 --save_preds`
then optionally arm P2:
`!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_es --early_stop --seeds 0 1 2 3 --save_preds`
and the transfer re-run at E\*=5:
`!python cpdm_transfer.py --source_npz wesad_v2_causal_sequences_len6.npz --target_npz zenodo_v2_causal_sequences_len6.npz --out ./transfer_e5 --seeds 0 1 2 3 4 --epochs 5 --save_preds`
Zip all three back → I run HE2/HE3/HE4 + Stage 3 temperature in the sandbox.

### 6i. STAGE 2 DONE — HEADLINE RESULT SAVED AND STRENGTHENED (2026-08-01)
`sweep_s2_seed0..3/` + `transfer_e5/` in; merged to `sweep_s2_merged/` (864 folds = 4 seeds × 24
subj × 9 models, all at E\*=5).

**✅ HE4 PASSES — and the memory effect roughly DOUBLES.**
**B6_full Δ Acc@80cov vs A1 control = +0.0200, p=0.0351 (n=96)** — vs +0.0082, p=0.0115 at 60
epochs. **B6 is again the ONLY model that significantly beats the control.** ROC parity holds
(Δ=−0.0072, p=0.51). Ablation ordering preserved: B5 +0.0056 ns, B4/B2 ≈0, B1 −0.0041 ns,
A2 −0.0059 ns. **The paper's central claim survives a properly-trained control and gets stronger.**

**✅ HE1 PASSES.** In-domain ROC at E\*=5: A0 0.9139, A2 0.9081, A1 control 0.8966 (vs 0.8258 at
60 ep). In-domain saturation ~0.50 (vs ~0.90).

**❌ HE2 and HE3 FAIL — transfer is NOT fixed.**
| transfer | E=60 | E=5 | target |
|---|---|---|---|
| saturated | 0.8905 | 0.6714 | <0.50 FAIL |
| conf-wrong | 0.4219 | 0.3095 | improved |
| mean ECE | 0.4836 | 0.4510 (−0.033) | ≤−0.15 FAIL |
| mean ROC | 0.7812 | 0.7656 | no gain |

**→ The two failures have DIFFERENT causes.** Over-training was the in-domain defect (fixed:
+0.06–0.07 ROC, half the saturation, stronger memory result). The **cross-domain collapse is a
separate unsolved problem** that survived BOTH the v1 prior correction and the v2 training-budget
fix. No repair claimed. Also notable: under transfer B6 is significantly *worse* than control
(−0.0232, p=0.0056) while **B4_dual_gated is significantly better (+0.0215, p=0.0106)** — different
ablations win in- vs out-of-domain, worth reporting.

**⚠️ Stage 3 (temperature) BLOCKED — implementation gap, disclosed in spec §6c.** `fit_temperature.py`
needs held-out SOURCE-domain *labelled* predictions; `cpdm_transfer.py --save_preds` only saves
target-side rows (onboard rows have y=−1). Fitting T on Zenodo target predictions = target-label
leakage, forbidden by spec §7.
**Unblocking run (cheap):**
`!python epoch_sweep.py --stage 2 --npz wesad_v2_causal_sequences_len6.npz --out ./wesad_e5 --epochs 5 --seeds 0 1 2 3 --save_preds`
then locally: `python fit_temperature.py --source_preds wesad_e5/sweep_predictions.csv --target_preds transfer_e5/transfer_predictions.csv --source_prior 0.3528 --out transfer_e5/temperature`
Prior expectation weak (67% still saturated ⇒ most damage structural).

**NEXT:** (1) run the WESAD E=5 job above → Stage 3; (2) **rewrite paper §5 with the E\*=5 grid as
canonical** (60-epoch table retained and labelled "over-trained protocol", per spec §7);
(3) rewrite §6 with the two-distinct-causes framing; (4) rebuild the docx.

### 6j. PAPER REWRITTEN TO v0.3 (2026-08-01)
`PAPER_DRAFT.md` v0.2 → **v0.3**; `CPDM_HopKAN_Paper_Draft_v0.3.docx` built (9 pages, TOC, tables
verified by PDF render).
- **§5 rewritten with E\*=5 as the canonical protocol.** Table 1 = 864-fold grid + bootstrap CIs +
  new `saturated` column; Table 2 = paired Δ (n=96). New **§5.6** documents the training-budget
  correction and shows the headline **strengthens** (+0.0082 → +0.0200). §5.8 honest negatives now
  has 7 entries incl. "our own protocol was a confound". 60-epoch numbers retained, labelled
  over-trained (spec §7 forbids silent replacement).
- **§6 rewritten as "an unsolved failure, characterised"**: 6.1 falsification + the ablation-order
  reversal (B4 significantly *better* out-of-domain, B6 significantly worse); 6.2 ranking-transfers-
  probabilities-don't table; 6.3 both candidate causes tested + rejected (label shift w/ oracle
  bound; over-training); 6.4 two distinct failures, one fixed one open, **no repair claimed**;
  6.5 what we deliberately did NOT do.
- **Abstract** rewritten (new numbers + all three negatives stated up front). **§9 conclusion**
  rewritten. **§4.6** added documenting the budget-selection rule. **Reproducibility checklist**
  now lists all three frozen pre-registrations and the three validation gates.
- ⚠️ **§5.5 faithfulness has NOT been re-run at E\*=5** (numbers are from the 60-epoch protocol) —
  flagged inline as pending. Saturation is ~halved at E\*=5 so the audit should be cleaner.

**STILL OPEN:** (1) `wesad_e5` run → Stage 3 temperature (§6.5 `[[pending]]`); (2) faithfulness
re-run at E\*=5; (3) §7 hardware; (4) figures regenerated from `sweep_s2_merged/`.

### 6k. STAGE 3 DONE — temperature unsaturates but does NOT repair transfer (2026-08-02)
`wesad_e5/` in (4 seeds × 15 subj × 9 models, 74,880 pred rows) → unblocked Stage 3.
**T fitted on SOURCE labels only; target labels never touched.** Fitted **T = 2.62–4.42 (mean ≈3.0)**
→ trained logits are ~3× too large; overconfidence is systematic and survives the epoch fix.

| arm (all at E\*=5) | saturated | mean ECE |
|---|---|---|
| none | 0.6714 | 0.4338 |
| M2 EM prior (shift) | — | 0.4445 |
| M3 onboarding-anchored (shift) | — | 0.4209 |
| M1 **oracle** prior (shift) | — | 0.3715 |
| **P3 temperature** | **0.0014** | 0.3972 |
| **P4 temperature + prior** | 0.0018 | **0.3590** |

- **Saturation ELIMINATED: 67% → 0.14%.** Exactly what v1 §2a predicted an additive shift could
  never do. Diagnosis (scale, not location) **confirmed**.
- **P4 beats even the ORACLE prior shift** (0.3590 vs 0.3715) using zero target labels — scale and
  location corrections compose.
- **GUARD PASS: max |ΔROC| = 0.00e+00 exactly** across all 9 models.
- **HE5 FAILS**: P3 − M2 = −0.047 vs pre-registered ≥0.10 threshold. Reported, threshold NOT relaxed.
- **Still broken:** ECE 0.359 ≈ 2.5× in-domain (0.144). No repair claimed.

**⚠️ Disclosed: pooling mismatch.** `fit_temperature.py` pools subjects before ECE; the engine and
`transfer_calibrate.py` average per subject → P1 "none" reads 0.4338 (pooled) vs 0.4510
(per-subject) on identical predictions. P-arms internally consistent, M-arms internally consistent,
but cross-family comparisons only made where the gap ≫ 0.017. Logged, not silently patched.

**Spec v2 final scorecard: HE1 PASS · HE2 FAIL (retraining) / achieved post-hoc by temperature ·
HE3 FAIL · HE4 PASS · HE5 FAIL · Guard PASS.** Two of five pass.

**Paper → v0.4** (`CPDM_HopKAN_Paper_Draft_v0.4.docx`, 10pp, render-checked): new §6.5 temperature
table + the "scale not location" framing; §6.4 now carries **three** negative bounds (oracle prior
worth ~nothing; budget fix removes only ⅕ of excess saturation; **even zero saturation leaves ECE at
2.5×** ⇒ the failure is not reducible to the output layer); abstract updated.

**REMAINING:** (1) faithfulness re-run at E\*=5 (§5.5 still 60-epoch numbers); (2) §7 hardware;
(3) regenerate figures from `sweep_s2_merged/`; (4) fix the per-subject pooling in
`fit_temperature.py`.

### 6l. POOLING BUG FIXED — it REVERSED a claim (2026-08-02)
`fit_temperature.py` rewritten to average **per subject** (was pooling all subjects per model).
**Validation gate added and passed:** its uncorrected arm now reproduces `transfer_calibrate.py`
to **4.5e-5**. Corrected numbers (all per-subject, now directly comparable):

| arm | mean ECE | Δ vs none |
|---|---|---|
| none | 0.4510 | — |
| M2 EM prior | 0.4445 | −0.0065 |
| **P3 temperature** | 0.4360 | −0.0150 |
| M3 onboard-anchored | 0.4209 | −0.0301 |
| **P4 temp + prior** | 0.4178 | −0.0333 |
| **M1 ORACLE prior** | **0.3715** | **−0.0795** |

**⚠️ CLAIM WITHDRAWN.** The buggy pooled run said "P4 beats even the oracle" (P4 −0.075 vs oracle
−0.062). **False.** Correctly aggregated, the **oracle is the best correction by 2.4×**
(−0.0795 vs −0.0333). The bug had inflated temperature's benefit ~2×. Paper §6.5 and spec §6d both
corrected; the wrong values are recorded in the spec for the record.

**New, stronger finding from the corrected run — SATURATION AND CALIBRATION DECOUPLE.**
Temperature drives saturation 0.669 → **0.002** yet improves ECE by only **0.015**. Eliminating
overconfidence at the output does NOT restore calibrated probabilities ⇒ the transfer failure is
**representational**, not output-layer. This is now the §6.5 headline. HE5 fails harder than before
(−0.0085 vs the ≥0.10 threshold).

### 6m. FIGURES REGENERATED at E*=5 → `figs_e5/` (2026-08-02)
9 figures from `sweep_s2_merged/` (864 folds) + `sweep_s1/` + the corrected transfer arms.
`zenodo_v3_figs/` is now **SUPERSEDED** (over-trained 60-epoch protocol) — keep for history only.
- `fig_selective_accuracy.png` — the headline metric, B6 highlighted
- `fig_paired_delta.png` — **best figure in the set**: sorted Δ vs control with p-values; visually
  obvious that B6 is the only significant bar
- `fig_epoch_sweep.png` — ROC falls / saturation climbs with epochs, E\*=5 marked
- `fig_transfer_corrections.png` — all 6 arms vs the in-domain ECE line; shows every bar far above it
- plus `fig_roc_auc`, `fig_pr_auc`, `fig_ece`, `fig_brier`, `fig_saturation`
All bootstrap-CI error bars, colour-coded (red = B6_full, blue = A1 control, yellow = oracle).

### 6n. FAITHFULNESS RE-RUN AT E*=5 — IMPROVED. EXPERIMENTS COMPLETE (2026-08-02)
`faith_e5/` in (B6_full, 4 seeds × 24 subj = 96 evaluations, `--faithfulness` flag added to
`epoch_sweep.py`).

| method | deletion-AUC ↓ | insertion-AUC ↑ |
|---|---|---|
| **grad × input** | **0.2319 ± 0.155** | **0.9154 ± 0.068** |
| random | 0.6111 ± 0.068 | 0.5887 ± 0.074 |
| p | **1.8e-17** | **1.8e-17** |

**Both directions IMPROVE vs the 60-epoch protocol** (was del 0.294 / ins 0.848), **zero NaNs**, and
insertion SD drops 0.191 → 0.068 — less saturated models give more stable attributions. §5.5 now
reports E\*=5 numbers; the last inconsistency in the paper is closed.

**→ ALL EXPERIMENTAL SECTIONS COMPLETE.** Paper **v0.5** (`CPDM_HopKAN_Paper_Draft_v0.5.docx`,
11pp, render-checked). New "Figures" section points at `figs_e5/` and marks `zenodo_v3_figs/` +
`cpdm_v3_figs/` as superseded.

**REMAINING (non-experimental):** (1) §7 hardware — needs Ray's input on what is actually built;
(2) §1–§3 are still bullet outlines and need prose; (3) deck update for the course review;
(4) IP/university-counsel step before any public disclosure.

### 6o. §1–§3 WRITTEN AS PROSE → paper v0.6 (2026-08-02)
`CPDM_HopKAN_Paper_Draft_v0.6.docx`, 14pp, render-checked. ~5,400 words.
- **§1 Introduction** — reframed around the gap: *sensing is solved, deployment is not.* Names the
  three requirements (personalization / calibrated uncertainty / auditable evidence) that AUC does
  not measure. States the falsified hypothesis and all three negatives **up front**, including
  "our own protocol was a confound". 5 contributions.
- **§2 Related Work** — four threads with real `\cite{}` keys from `references.bib`: heat-strain
  prediction (moran1998psi, buller2008classifier, yaldiz2023ehs, buller2022gait,
  heatguard_mdpi2026), KANs (liu2024kan, kanad2024), Hopfield/memory (ramsauer2021hopfield,
  gong2019memae, moriai2025reclag), calibration (guo2017calibration), datasets (schmidt2018wesad,
  gil2025wearabledataset, makowski2021neurokit2). Explicit gap statement: KAN encoders and Hopfield
  memory **have not been fused**. Our transfer result framed as a cautionary case *for* the
  temperature-scaling literature.
- **§3 Method** — 3.1 problem setup w/ onboarding+embargo as leakage control · 3.2 KAN encoder ·
  3.3 dual memory w/ retrieval energy · 3.4 gate (+ which ablation isolates it) · 3.5 trusted
  update (+ why the admission gate is conservative) · 3.6 uncertainty/abstention tied to the
  headline metric · 3.7 objective + **training budget as a nested-validated hyperparameter** ·
  3.8 architecture figure.

**REMAINING:** §7 hardware evidence (build in progress — Ray has all components), deck for course
review, IP/counsel before disclosure.

### 6p. PRE-HARDWARE FORTIFICATION AUDIT (2026-08-02) — 2 THREATS FOUND, 1 HEADLINE UPGRADE

Ray asked: *"any experiment left to run to fortify our claim before hardware?"* Ran a zero-cost
CPU audit on the saved per-window predictions (`sweep_s2_seed0..3/sweep_predictions.csv`,
264,564 rows). Code: **`fortify_probe.py`**; full output: **`FORTIFY_PROBE_RESULTS.txt`**.
**Validation gate PASSED first:** recomputed `cov_acc80` reproduces the engine to **1.1e-16**.

**Answer: yes — the model experiments are done, but the *claim* is not yet defensible. Two
threats must be closed before hardware; one free result makes the headline substantially better.**

#### ✅ UPGRADE — the win is a coverage-curve effect, not a cherry-picked point
| coverage | B6_full | A1 control | Δ | p |
|---|---|---|---|---|
| 50% | 0.9780 | 0.9568 | **+0.0212** | **0.0006** |
| 60% | 0.9643 | 0.9394 | **+0.0249** | **0.0002** |
| 70% | 0.9437 | 0.9205 | **+0.0231** | **0.0026** |
| **80% (pre-registered)** | 0.9200 | 0.9000 | **+0.0200** | **0.0355** |
| 90% | 0.8925 | 0.8749 | +0.0176 | 0.057 ns |
| 100% (= plain accuracy) | 0.8511 | 0.8455 | +0.0056 | 0.90 ns |

Mean over 50–100% (AURC-style single statistic): **Δ = +0.0187, p = 0.0103**.
**The shape is mechanistically exactly right**: the advantage is largest where confidence
ordering matters most and vanishes at 100% coverage where selective prediction is meaningless.
That is the signature of a *real* selective-prediction benefit, not a lucky operating point.
⚠️ This is **post-hoc** — §5.3 must keep the pre-registered 80% point as primary and report the
sweep as a labelled post-hoc robustness analysis. Do NOT silently swap the endpoint.

#### ✅ NEW — "the complete memory is required" is now actually TESTED (was assumed)
Every ablation had only ever been tested vs A1. Direct B6-vs-ablation paired tests:
B6−B1 +0.0240 (p=0.0032 ✓) · B6−B4 +0.0197 (p=0.0102 ✓) · B6−B3 +0.0202 (p=0.0256 ✓) ·
B6−B2 +0.0197 (p=0.0360 ✓) · **B6−B5 +0.0143 (p=0.115 ns)**.
→ 4 of 5 significant. Honest caveat: the *uncertainty head alone* (B6 vs B5) is not individually
significant. Claim must read "the full stack beats every ablation, significantly for 4 of 5."

#### 🚨 THREAT 1 — multiplicity wipes out the 80% point if the grid is read as 8 comparisons
Holm-adjusted p = **0.281**, BH-FDR = **0.281**. Nothing survives.
**Defense exists and must be written into the paper:** `PREDECLARED_EPOCH_SWEEP.md` **HE4** names
*B6 > A1 on selective accuracy* as a single pre-registered primary hypothesis — the other 7 models
are ablation context, not a fishing family. **But the word "multiplicity" appears nowhere in any
project doc.** A reviewer will raise this; we must raise it first, state the pre-registration
defense, and report adjusted p for the exploratory family.

#### 🚨 THREAT 2 — a 4-seed ensemble of the plain control nearly matches B6 (the reviewer's kill shot)
Averaging the 4 seeds' saved probabilities:
- **ensembled A1 cov80 = 0.9188** vs **single B6 = 0.9200** → the memory's entire advantage is
  reproducible by naively ensembling 4 copies of the baseline.
- ensembled B6 vs ensembled A1: Δ = +0.0148, **p = 0.184 (ns)** — the gap does not survive
  ensembling both sides.
**This does not kill the paper, but it changes the argument — and the cost numbers rescue it.**
Analytic parameter/MAC counts (computed 2026-08-02; **verify with torch, §3A.0.1**):

| | params | MACs / window |
|---|---|---|
| A1_KANGRU (control) | 32,321 | ~160 k |
| **B6_full** | **36,835 (1.14× A1)** | **~166 k (1.03× A1)** |
| 4-member A1 ensemble | 129,284 (**3.51× B6**) | ~640 k (**3.87× B6**) |

→ **B6 reaches ensemble-grade selective accuracy for ~14% more parameters and ~3% more compute than
a single control, where the ensemble needs ~4×.** On a coin-cell wearable, inference budget *is* the
design constraint, so this is a real and defensible contribution — but it has to be **measured on
the actual device** and written down, not left for a reviewer to find. **This promotes §7 hardware
from a demo chapter to the rebuttal of the paper's strongest objection.**
Second, independent defense: an ensemble **structurally cannot personalize** to a wearer's own
baseline. The §3A.5 placebo test is what turns that from rhetoric into evidence.
(Caveat: the ensemble probe above is approximate — same LOSO splits, probabilities averaged
post-hoc. A properly independently-seeded deep ensemble + MC-dropout baseline is the real test —
Phase 1.2.)

#### ⚠️ No second axis of significance — sensor dropout is a dead end
B6 vs A1 on all four dropout groups: PPG_HRV p=0.63 · EDA p=0.58 · TEMP p=0.080 · MOVE p=0.44 —
**all ns**. Of §2's four promised axes: calibration = null, dropout = null, faithfulness = tested
only vs *random* (never vs the control), personalization = never directly tested. **The paper rests
on one axis.** That is the structural fragility.

#### ⚠️ Per-subject fragility (report honestly)
51/96 folds better · 30 worse · 15 tied. 14/24 subjects positive. Best S13 +0.0990, worst f06
−0.0432. Dropping the top-2 subjects: Δ +0.0200 → **+0.0136** (~32% of the effect sits in 2 of 24
subjects). Not fatal; must be disclosed.

#### PRIORITIZED PLAN — what to run before hardware
**TIER 1 (blocking; all cheap at E\*=5):**
1. **Seeds 4 → 10 on A1 + B6 only.** Directly attacks the borderline p and the multiplicity
   exposure. ~2 models × 6 seeds × 24 subj ≈ 30–40 min GPU. Highest value per minute.
   `epoch_sweep.py --stage 2 --epochs 5 --seeds 4 5 6 7 8 9 --save_preds` (restrict rows to A1/B6).
2. **Deep-ensemble + MC-dropout baselines** on A1, scored on the same selective metric, with an
   explicit **inference-cost-matched** table. Needs a **v3 pre-registration first** (project rule).
3. **Shuffled-personal-memory placebo** — give subject *i* subject *j*'s personal memory. The only
   test that isolates *personalization* from "extra capacity". Substantiates the inventive core for
   the **patent** as well as the paper (evidence the "personal" limitation is functionally
   necessary, not decorative).

**TIER 2 (cheap, strengthens):**
4. Non-neural baseline (gradient boosting / logistic regression on the 25 features, same LOSO,
   same metric). Standard reviewer demand in wearable ML; currently A0/A1/A2 are all neural.
5. Faithfulness **B6 vs A1** (currently only B6 vs random) — makes the "auditable evidence" claim
   comparative instead of absolute.
6. **Lead-time / detection-latency** — the paper is framed as *early* warning but contains no
   timing result. Either produce one or soften the framing.

**NOT worth it now:** second in-domain dataset; further transfer repair (correctly characterised as
unsolved).

**Writing fixes (no compute):** add a multiplicity paragraph; add the coverage sweep as labelled
post-hoc; add the per-subject sensitivity; state the compute-matched argument in §1 and §7.

### 6q. PHASE 0.1 + 0.2 DONE — cost claim VERIFIED, 4th pre-registration FROZEN (2026-08-02)

**0.1 — parameter and MAC counts confirmed with torch against the real modules.**
Installed CPU torch + sklearn in the sandbox and ran the §3A.0.1 snippet plus a
`FlopCounterMode` MAC pass. Outputs: **`param_counts.json`**, **`mac_counts.json`**.

| | params | MACs / window |
|---|---|---|
| A0_GRU | 27,009 | 127,744 |
| **A1_KANGRU (control)** | **32,321** | **160,000** |
| A2_FlatMLP | 20,129 | 19,904 |
| B1_globalonly | 34,497 | 164,224 |
| B2_personalonly | 32,449 | 162,176 |
| B3_dual_fixedgate | 34,625 | 166,400 |
| B4_dual_gated / B5_dual_update | 35,714 | 167,472 |
| **B6_full** | **36,835 (1.140× A1)** | **168,576 (1.054× A1)** |
| 4-member A1 ensemble | 129,284 (**3.510× B6**) | 640,000 (**3.797× B6**) |

**ACCEPTANCE PASSED exactly** — the §6p analytic estimates were right: A1 = 32,321 and
B6 = 36,835 hit their predicted values to the digit; B6/A1 = 1.140× (predicted 1.14×). The MAC
estimate was slightly optimistic (B6/A1 measured 1.054× vs ~1.03× estimated; 4× ensemble 3.797×
vs ~3.87× estimated) but the argument is unchanged and if anything the ensemble ratio is now a
*measured* 3.8×, not an estimate. **The compute-matched rebuttal to Threat 2 stands.** No
re-scoping of Phase 1.2 needed.
⚠️ **Declared caveat:** MACs do **not** capture the non-multiply cost of B-spline basis evaluation
in `KANLinear.b_splines` (Cox–de Boor recursion, comparisons, divisions) — real work on an MCU that
no FLOP counter sees. **The Phase 3 on-device latency measurement is the binding number**, and if
it contradicts the MAC ratio, the measurement wins.

**0.2 — `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` written and FROZEN** (4th pre-registration).
Arms E0–E4 + P-shuf + P-zero; hypotheses **HP1–HP5** with numeric thresholds; Guard-1 (weights
unchanged / E0 ROC bit-identical) and Guard-2 (`--ensemble 1` reproduces `sweep_s2_merged` to
< 1e-9); an explicit multiplicity policy; §7 "what we will NOT do".

**Three spec decisions that were made deliberately rather than left to implementation:**
1. **E2 needs a retrained model.** `cpdm_hopkan_v3.py` has **no `nn.Dropout` anywhere**, so
   "enable dropout at score time" is not implementable on the existing A1. E2 is now defined as a
   retrained **A1-drop** variant (`Dropout(0.1)` before `risk_head`), and its single-pass
   dropout-off metrics must be reported next to E2 — if they differ from E0 by > 0.01 on
   `cov_acc80`, E2 is reported as a *different model*, not as "A1 with MC-dropout".
2. **HP1 is scored against the ensemble's BEST confidence variant** — margin on the mean
   probability *or* member-disagreement variance, whichever favours the ensemble. Disagreement is
   the deep ensemble's canonical strength; testing against its weaker form would rig the comparison
   in our favour.
3. **P-shuf's asymmetry is declared up front and is conservative against us.** The donor subject
   σ(*i*) is a *training* subject for fold *i*, so the donor's onboarding windows were seen during
   training while the true subject's were not — which advantages the donor. So B6 > P-shuf under
   this handicap is a *stronger* claim, and B6 ≈ P-shuf is *weaker* evidence of no effect. Both
   readings are on record before the run so neither can be chosen afterwards.
   Also declared: P-zero disables the personal memory **and** its online update (`score_stream`
   cannot grow keys from `None`), so B5-vs-B6 remains the update-isolating comparison.

**NEXT: Phase 0.3** — patch `epoch_sweep.py` with `--ensemble`, `--mc_dropout`,
`--shuffle_personal`, `--zero_personal`; run Guard-2 before trusting any output. Then Phase 0.4
(zero-compute writing fixes). Phase 1.1 needs no code and can run as soon as Ray has GPU time.

### 6r. PHASE 0.3 DONE — runner patched, gates PASS, and a reproducibility defect found (2026-08-02)

`epoch_sweep.py` patched with the four spec-v3 arms; **`cpdm_hopkan_v3.py` untouched** (the
MC-dropout variant wraps `risk_head` on the *instance* only). New file **`gate_v3.py`** +
`gate_v3_report.json`.

**New flags:** `--ensemble M` · `--mc_dropout T` · `--shuffle_personal` · `--zero_personal`
(+ `--seed_scheme {stable,legacy}` and `--limit_subjects` for the gate). Arms are written out under
decorated model names (`A1_KANGRU__ens4`, `B6_full__pshuf`, …) so `summarize()` and
`paired_vs_control()` keep working unchanged and the control row stays literally `A1_KANGRU`.

#### 🚨 THE SEEDING DEFECT — found while patching, disclosed in full
The original per-fold seed was `set_seed(seed*100 + abs(hash(row + str(E_budget))) % 97)`, and
**Python salts `str` hashes per process**. Verified: three fresh processes gave **55, 71, 33** for
the same input. **So the per-fold weight init of every run to date is unrecoverable and
`sweep_s2_merged` cannot be bit-reproduced.**
- **No published number is wrong.** The seed is a nuisance parameter and every result is a mean over
  4 seeds × 24 subjects; protocol, splits and metrics are unaffected.
- **What is lost is exact fold-level re-execution**, and the paper's reproducibility checklist must
  say so instead of implying bitwise reproducibility. **Phase 0.4 writing-fix item added.**
- **`fortify_probe.py`'s 1.1e-16 gate is unaffected** — it recomputes metrics from *saved
  predictions* and never retrains. Same for `transfer_calibrate.py` / `fit_temperature.py`.
- **Fixed forward:** seeding now uses SHA-256 (`--seed_scheme stable`, default), stable across
  processes; `manifest.json` records the scheme and `PYTHONHASHSEED`. Disclose that seeds 0–3 used
  the old salted draw and seeds 4–9 will use the stable one — immaterial (all random inits), stated
  anyway.

This also made the spec's Guard-1/Guard-2 unachievable as literally written, so they were
**restated before any run** in `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` §7a (amendment A1), not
quietly dropped.

#### Gate results — all PASS
| Gate | Check | Result |
|---|---|---|
| **A (Guard-1′)** | patched `--ensemble 1` vs a **verbatim copy of the original fold loop**, same process, pinned `PYTHONHASHSEED` | **0.000e+00** on all 5 metrics, for **A1_KANGRU and B6_full** (B6 exercises the slow online-update path) |
| **B (Guard-2′)** | placebo flags perturb models **with** personal memory, exactly inert for those **without** | B6: P-zero 1.0e-02, P-shuf 2.2e-03 · A1: 0.0 / 0.0 ✅ |
| **C (Guard-3′)** | derangement fixed-point-free, bijective, reproducible | ✅ |

**⚠️ Gate B caught a bad gate, not a bad patch.** Its first version compared `cov_acc80` and
returned **0.000e+00 for both placebo arms on B6** — which reads exactly like unwired flags. Direct
probing showed the probabilities *were* moving (up to 2.8e-2); `cov_acc80` is a thresholded accuracy
over the top-80% most-confident windows and is simply too coarse to see it. **The gate now compares
per-window probabilities.** Lesson worth keeping: a validation gate built on the headline metric can
be blind to the thing it is meant to police.

**Arm behaviour verified:** `n_members` recorded; `cov_acc80_disagree` is NaN at M=1 and finite at
M>1; the three confidence variants differ as expected (for A1, native ≡ margin by construction);
`--mc_dropout` emits both `A1_KANGRU__mcdrop{T}` **and** the spec-§2a companion
`A1_KANGRU__drop_single` (dropout-off single pass) so we can tell whether inserting dropout moved
the baseline.

**Amendments logged pre-run in spec §7a:** A1 (guards restated + seeding fix), A2 (HP1 scored
against the **best of three** ensemble confidence variants — strictly harder on us), A3 (a 1-epoch
smoke observation that the personal memory moves the logit by only ~1e-3, logged now so that
whichever way HP2 lands we cannot claim we expected it).

**NEXT: Phase 0.4** (zero-compute writing fixes, now with the reproducibility disclosure added as a
6th item), then Phase 1.1 — which needs no further code.

### 6s. PHASE 0.4 DONE — paper v0.6 → v0.7; PHASE 1 RUN SHEET ISSUED (2026-08-02)

**`PAPER_DRAFT.md` → v0.7.** All five §3A.0.4 writing fixes landed, plus a sixth forced by the
Phase-0.3 seeding discovery:
1. **§5.3.1 multiplicity** — states openly that Holm/BH push the family-wide p to **0.281 and that
   nothing survives correction**, then gives the pre-registration defense (HE4 named B6-vs-A1 as a
   single primary hypothesis before the run) and concedes the effect sits near the threshold.
2. **§5.3.2 coverage sweep** — the full 50–100% table + the AURC-style Δ = +0.0187, p = 0.0103,
   **explicitly labelled post-hoc** and framed as corroboration, never as the endpoint.
3. **§5.3.3 B6-vs-ablation** — converts "every ablation loses it" from an assumption into a tested
   claim: **4 of 5 significant, B6−B5 ns**. Wording corrected in §5.8 too.
4. **§5.3.4 per-subject sensitivity** — 51/96 folds, 14/24 subjects, Δ +0.0200 → **+0.0136** without
   the top-2 subjects.
5. **§5.4 sensor-dropout null** — all four paired tests ns (p 0.080–0.63), plus the honest framing
   that **two of the four promised axes (calibration, dropout) return nulls**. Added as §5.8 item 4b.
6. **NEW — "Limits of reproducibility"** in the checklist: the `hash()` salting defect, exactly what
   is and is not recoverable, and why the post-hoc gates are unaffected. Also adds the 4th
   pre-registration and the `gate_v3.py` gate to the checklist.

**`COLAB_PHASE1_RUN.md` written** — the ordered run sheet for Ray's GPU session. **Two deviations
from §3A, both deliberate:**
- **NEW step 1.0** (`base_s0to3_stable/`, ~25 min): re-runs seeds 0–3 for A1+B6 under stable
  seeding. Consequence of the seeding defect — it puts every Phase-1 comparison inside one seeding
  scheme and lets HP4 use a clean **all-stable seeds 0–9** merge instead of mixing schemes.
  `sweep_s2_merged` is retained unchanged as the published record.
- **The §3A.1.2 combined command was wrong.** `--ensemble 4 --mc_dropout 16` in one run would train
  4 members and then silently sample only the first, since MC-dropout samples a single model T
  times. They are separate arms; the runner now **refuses the combination with an assertion**, and
  the sheet splits them into 1.2b and 1.2c.

**NEXT:** Ray runs the six commands → hand back `phase1_outputs.zip` → Phase 1.4 analysis
(merge seeds, score HP1–HP5 + guards, append to spec §8, build the scorecard).

### 6b. Deck updates (log)
- **2026-07-20:** Appended 6 slides to `HeatGuard_PBL_Review1_v2.pptx` (after the old "Work
  Progress" slide, before Literature Survey) summarizing everything done since Review 1: the
  CPDM-HopKAN re-architecture, the WESAD + Zenodo ablation grid, the two engine-bug fixes, the
  hardware build package, the WESAD/Zenodo/faithfulness+dropout results (with figures from
  `cpdm_v3_figs/` and `zenodo_v3_figs/`), the honesty/naming (StrainSentry) note, and next steps.
  Cloned the deck's own template slides (text slide 8 / chart slide 11) via python-pptx so
  fonts/colors/frames match exactly — no existing slide content was changed.
