# PROGRESS LOG — HeatGuard / HopKAN (ML PBL)

> Running record of work done with Claude, so progress survives if a session ends or token limits are hit. Newest entries at top.

---

## 2026-11-19 (update): Matched to the PPEECS sample file Ray uploaded

Ray uploaded PPEECS_Sample_File.docx/.pdf (identical to the sample on the journal site). Compared paragraph by paragraph and aligned the manuscript: bold title, bold superscript star on the corresponding-author line, keyword spacing, figure placed inside the PP Figure/Table Caption paragraph with the caption (as in the sample), equation spacing, Acknowledgement and References headings, and a continuous section break before References as in the sample. Still 8 pages. Files in `Periodica Polytechnica Submission/` replaced.

---

## 2026-11-19: Manuscript rebuilt for Periodica Polytechnica EECS (ready to submit)

**Decision:** Ray chose Periodica Polytechnica Electrical Engineering and Computer Science (BME Budapest, Scopus, free, diamond OA).

**Folder:** `Periodica Polytechnica Submission/`
- `CPDM-HopKAN_Periodica_Manuscript.docx` built on the official PP Word template (PP styles, single-column title block, 2-column body, journal header). 8 pages, which is the research article limit.
- `CPDM-HopKAN_Periodica_Manuscript_preview.pdf` is a LibreOffice render for checking only. For the real upload, open the DOCX in Word and Save as PDF, because Word draws the equations correctly (upright SiLU, BCE, ECE, bold vectors).
- `Fig01-03` as PNG (600 dpi, 83.5 mm column width) and vector PDF, redrawn from the result files with 8 pt lettering. Old Fig. 2 (paired bar chart) dropped because Table 3 holds the same numbers.
- `AI_Use_Declaration.docx` is a separate declaration. The manuscript itself never mentions AI use (editor's instruction relayed by Ray).
- `_build_scripts/` holds content.py, build.py and make_figs.py to rebuild. `_to_delete/` holds scratch images (delete by hand).

**Changes made:**
- New title: "A Personalized Dual-Memory Kolmogorov-Arnold-Hopfield Network for Confidence-Aware Early Warning of Physiological Strain from Wrist Wearables".
- Authors: Monish S (1, corresponding, monishs.act2024@citchennai.net), Rayhan Hameed (2), Yuvan Shankar (1). Affiliation 1: Dept. of ECE (ACT), Chennai Institute of Technology, Sarathy Nagar, Kundrathur, Chennai 600069. Affiliation 2: Data Science and Applications, Indian Institute of Technology Madras, Chennai 600036.
- ORCIDs for the submission form (not printed in PDF per journal rule): Monish S 0009-0002-3419-8150, Rayhan Hameed 0009-0001-7323-1059, Yuvan Shankar 0009-0000-4128-2161.
- Abstract rewritten (249 words, no citations). Introduction, related work, contributions and Discussion rewritten and tightened.
- All 6 equations and inline symbols are native Word equations. American spelling (journal rule). No em or en dashes, no semicolons.
- References converted to PP numbered style, all authors listed, DOIs as links, checked against Crossref and arXiv. Fixes: Bouchama pages, NeuroKit2 pages (1689-1696, was 1706), KAN-AD now cited as ICML 2025. Lancet Countdown 2023 (114 authors) replaced by the ILO 2019 heat stress report. Gedam review and Minderer calibration paper dropped to meet the page limit (27 references now).
- Tables now 3 (configurations, in-domain results, paired tests). Faithfulness, budget and transfer correction numbers moved into the text and figures.
- Metadata scrubbed (author, company, revision ids).

**Still for Ray to check before upload:** CIT postal address line, Monish's full name (journal asks for non-abbreviated names, "Monish S" kept as given), and the AI declaration wording.

---

## 2026-11-03 (update 3): Ray asked about PubMed

PubMed is an index of biomedical journals, not a journal. Checked PubMed-indexed options that fit the topic:

| Journal | Indexing | Cost | Speed | Verdict |
|---|---|---|---|---|
| Journal of Thermal Biology (Elsevier) | PubMed/MEDLINE, Q2 | Free on the standard (non open access) route | Submission to acceptance median 136 days (IQR 94 to 204) from PubMed records | Best PubMed fit (heat strain is core scope) but lands around mid March 2027 at best |
| Indian Journal of Occupational and Environmental Medicine (Medknow) | PubMed, Scopus Q3 | Not confirmed | About 12 months to publish | Too slow, and expects human occupational study data |
| Journal of Medical Signals and Sensors (Medknow) | PubMed, Scopus, WoS | APC USD 400 to 700 | Not checked | Over budget |

Conclusion given to Ray: no PubMed journal meets free, fast and 31 Jan together. If PubMed matters, Journal of Thermal Biology is the one. For a robotics master's application, Scopus or Springer carries as much weight. Still waiting for Ray's choice.

---

## 2026-11-03 (update 2): Full choice list given to Ray (resume value plus speed)

Ray asked for a list to choose from: as early as possible, good for the resume, free or at most Rs 4,000.

| Rank | Journal | Publisher | Indexing | Cost | Speed (journal's own figures) |
|---|---|---|---|---|---|
| 1 | Periodica Polytechnica EECS | Budapest Univ. of Technology and Economics | Scopus | Free (diamond) | About 4 months to Online First |
| 2 | JESIT, Journal of Electrical Systems and Information Technology | SpringerOpen / Electronics Research Institute, Egypt | DOAJ, Google Scholar, EBSCO (Scopus not confirmed on its page) | Free (Egyptian government agreement) | First decision 8 days median, acceptance 125 days median (2023) |
| 3 | JTIT, Journal of Telecommunications and Information Technology | National Institute of Telecommunications, Poland | Scopus, INSPEC | Free | Not published |
| 4 | SN Computer Science | Springer Nature | Scopus | Free on the non open access route | First decision 41 days median, but full process often many months |
| 5 | ELTIKOM | Politeknik Negeri Banjarmasin, Indonesia | SINTA 2, DOAJ | Free for non-Indonesian authors | Review 1 to 3 months, issues June and December |
| 6 | BAJECE | DergiPark, Turkey | TR Dizin | Fee not confirmed | First decision 23 days, publication about 124 days |

Excluded on cost: JCTA (USD 350), JNTETI (USD 200).

Honest note given to Ray: only ELTIKOM is realistically able to accept by 31 Jan 2027. The Scopus and Springer options are likely to land in February or March 2027. An acceptance letter can still go on the resume as "accepted, in press".

Claude's pick: Periodica Polytechnica EECS for resume value. ELTIKOM if the 31 Jan date is a hard requirement. Waiting for Ray's choice.

---

## 2026-11-03 (update): Constraints tightened, revised venue plan

**Ray's new constraints:** free, or at most Rs 4,000. Wants the paper out (accepted or published) by 31 Jan 2027. Any indexing is acceptable.

**What changed:** JCTA (USD 350) and JNTETI (USD 200 for non-Indonesian authors) are now out on cost. Periodica Polytechnica EECS (about 4 months to Online First) and BAJECE (about 124 days to publication) are free but would likely publish around March 2027, after the deadline.

**Revised shortlist:**

| Journal | Indexing | Cost to us | Speed | Notes |
|---|---|---|---|---|
| ELTIKOM, Jurnal Teknik Elektro, Teknologi Informasi dan Komputer (Politeknik Negeri Banjarmasin, Indonesia) | SINTA 2 (valid to 2028), DOAJ, Google Scholar, Garuda | Free for authors outside Indonesia (APC charged only to Indonesian institutions from Vol 10 No 1, 2026) | Review aims for 1 to 3 months. Issues in June and December only. | English only. AI, ML and signal processing in scope. Wearables not named but fits computer science and applied technology. |
| Periodica Polytechnica EECS | Scopus | Free | About 4 months to Online First | Fallback if ELTIKOM's December issue is full. Better indexing, slightly late. |
| BAJECE, Balkan Journal of Electrical and Computer Engineering (DergiPark) | TR Dizin | Fee not confirmed (check Price Policy page) | First decision about 23 days, publication about 124 days | 12 page limit. AI and biomedical in scope. |
| TechRxiv or arXiv preprint | Not peer reviewed, but gets a DOI | Free | A few days | Optional safety net so a citable DOI exists before 31 Jan. Check the chosen journal's preprint policy first. |

**Plan proposed by Claude:**
1. Email the ELTIKOM editor today to ask whether Vol 10 No 2 (December 2026) can still take a paper.
2. If yes, reformat to the ELTIKOM template and submit this week.
3. If no, submit to Periodica Polytechnica EECS instead.
4. Optionally post a preprint in parallel.

**Waiting on Ray:** the ITEGAM rejection reason, and a yes or no on this plan.

---

## 2026-11-03: ITEGAM-JETIA REJECTED the paper. Choosing a new journal

**Status:** Ray reports the ITEGAM-JETIA submission (31 Oct 2026) was rejected. The rejection email was not found in the CIT Gmail inbox, so the stated reason is not yet logged. Ask Ray for it.

**Ray's constraints for the next venue:** any indexing is acceptable, fastest possible decision, total cost under Rs 10,000 (about USD 110 to 115).

**Shortlist researched on 3 Nov 2026 (fees and times taken from journal websites):**

| Journal | Indexing | Cost to us | Speed | Fit |
|---|---|---|---|---|
| Periodica Polytechnica EECS (BME Budapest) | Scopus (CiteScore 2.1) | Free (diamond OA) | Online First in about 4 months on average | Has a "Mobile Software, IoT and Wearable Devices" section and a medical signal section. Best fit. |
| JTIT, Journal of Telecommunications and Information Technology (Poland) | Scopus, INSPEC | Free | Not stated | ML and signal processing listed. Fit for an ECE (ACT) team. |
| JCTA, Journal of Computing Theories and Applications (Indonesia) | Scopus Q3, SINTA 2 | USD 350 APC for non-Indonesian authors (intro USD 100 offer ended 1 Aug 2026). Over budget unless a waiver is granted. | First decision in 2 to 3 days (2024 and 2025 figures) | ML, signal processing, IoT in scope. |
| IJSCI (where the aerogel review was published) | Google Scholar level, not Scopus | Low | Days | Fast but weak for this paper. |

**Claude's recommendation:** Periodica Polytechnica EECS first (free, Scopus, explicit wearables section). If speed matters more than indexing, ask JCTA for an APC waiver before submitting. Avoid journals that promise publication within hours of payment.

**Before resubmitting:** read the rejection reason, adjust the cover letter away from "industrial applications" framing, and reformat to the new journal template. Only one journal at a time (no simultaneous submission).

---

## 2026-10-31 / 01 Nov: CPDM-HopKAN paper SUBMITTED to ITEGAM-JETIA

**Status:** Submitted on the ITEGAM-JETIA (Journal of Engineering and Technology for Industrial Applications) platform on 31 Oct 2026. Awaiting editorial decision.

- **Journal:** ITEGAM-JETIA (https://itegam-jetia.org/journal/index.php/jetia/en). Scopus (Q4), DOAJ, Google Scholar. No publication fee (ITEGAM funds all articles). Double-blind review. Reported average about 8 weeks to publication.
- **Title:** CPDM-HopKAN: A Personalised Dual-Memory Kolmogorov-Arnold-Hopfield Model for Selective Early Warning of Physiological Strain from Wrist Wearables
- **Authors:** Monish S (ORCID 0009-0002-3419-8150), Rayhan Hameed (corresponding, rayhanhameed.act2024@citchennai.net, ORCID 0009-0001-7323-1059), Yuvan Shankar (ORCID 0009-0000-4128-2161). All ECE (ACT), CIT.
- **Files uploaded** (folder `ITEGAM Submission/`): CPDM-HopKAN Manuscript.docx (blind, Article Text), CPDM-HopKAN Title Page.docx (Other), Cover Letter.docx (Other), Supplementary Material.docx (Research Results), Figure 1-4.png (Research Results). References.txt pasted in the metadata field. The older folder `ITEGAM_JETIA_Submission/` is superseded.
- **Numbers:** every value in the paper was re-checked against sweep_s2_merged, sweep_s1, transfer_e5, faith_e5 and wesad_e5 logs.
- **Honesty fixes made vs draft v0.6** (from reading cpdm_hopkan_v3.py): gate output does not enter the risk logit (described as auxiliary), only B6 has a confidence head (gain may come from the head, stated as limitation), WESAD shows B6 slightly worse on ECE and selective accuracy (now reported), p = 0.035 not corrected for 8 comparisons (stated), temperature features are skin only, hardware section dropped.
- **Style:** UK English, digits for counts, no dashes or semicolons, Wikipedia AI-writing-signs checked, all hidden metadata removed.
- **If reviewers ask for more:** best extra experiment is a KAN-GRU + confidence head (no memory) ablation on Colab.

---

## Session — 2026-07-11: V2 HOPKAN MEMORY ABLATION COMPLETE ⚠️

- On the frozen 25-feature V2 table, stored-memory HopKAN improved to PR-AUC **0.598 ± 0.209**, ROC-AUC **0.759 ± 0.165**; the 32-prototype memory was worse at **0.518 ± 0.229 / 0.635 ± 0.225**.
- Both variants remain below the properly nested V2 Isolation Forest (**0.805 ± 0.210 / 0.873 ± 0.140**) and One-Class SVM (**0.788 ± 0.218 / 0.843 ± 0.159**).
- Decision: reject prototype-memory tuning. The next method must address flat cross-subject one-class modeling through causal temporal context and onboarding calibration, or explicitly become a supervised/semi-supervised stress classifier. These are separate claims and must not be mixed.

---

## Session — 2026-07-11: INVENTION / PUBLICATION STRATEGY OPENED

- User authorised a broader, high-ambition research route while preserving the KAN encoder + Modern Hopfield memory core.
- Prior-art scan found existing patents for generic wearable heat-stress sensing, machine-learning risk alerts, estimated core temperature, and heat-stroke prediction. Generic claims are therefore not a viable novelty position.
- Added `INVENTION_AND_PAPER_STRATEGY.md`, proposing CPDM-HopKAN: causal KAN encoding, global and personal Hopfield memories, context/quality-conditioned fusion, trusted update control, uncertainty-aware abstention, and a separately declared risk-forecasting head.
- This is a candidate invention direction only. Formal patentability, freedom-to-operate, ownership, and filing timing must be handled with institutional IP/patent counsel.

---

## Session — 2026-07-11: RESEARCH INTEGRITY BOUNDARY

- User expressed willingness to do anything necessary for success. The project will be pursued ambitiously but only through reproducible, honest, safe, consent/ethics-compliant, and lawful methods.
- Explicitly excluded: test-label leakage, fabricated/hidden results, unsafe human heat exposure, deceptive medical claims, and circumvention of patent or IP rules. These safeguards are essential for publishability and defensible IP.

---

## Session — 2026-07-11: CPDM-HOPKAN IMPLEMENTATION STARTED

- Starting the candidate causal personalized dual-memory HopKAN path.
- First task: create leakage-safe causal sequences from frozen V2 features—six contiguous 10-second-stride windows, final-window label, and reset across excluded-label gaps.

**Causal data update:** Completed successfully: 2,605 sequences of shape 6×25, with 1,686 baseline and 919 stress final-window labels across 15 subjects. The sequence archive is saved in Colab as `wesad_v2_causal_sequences_len6.npz`. Next: CPDM-HopKAN temporal dual-memory prototype.

**CPDM environment update:** PyTorch 2.11.0 CPU confirmed in Colab. Begin with one held-out S2 pilot to verify architecture and leakage controls before executing full subject-held-out evaluation.

**CPDM S2 pilot audit:** Initial output was PR-AUC 0.9988 / ROC-AUC 0.9991, but it is not reportable yet because adjacent sequences overlap. A five-sequence post-onboarding embargo is required to prevent shared raw windows between calibration and scoring. Rerun S2 after this correction before any full LOSO claim.

**CPDM S2 embargo result:** With 30 onboarding and 5 embargoed overlap sequences excluded, S2 remains PR-AUC **0.9988** / ROC-AUC **0.9990** on 131 scored sequences. Treat this only as a code/protocol pilot. Next mandatory test: 15-subject outer-LOSO against an equally supervised/onboarded plain GRU control.

**CPDM full temporal benchmark:** Completed 15 outer subject-held-out folds in 7.1 minutes. CPDM-HopKAN achieved PR-AUC **0.995 ± 0.012**, ROC-AUC **0.994 ± 0.017**; matched temporal GRU achieved **0.982 ± 0.036 / 0.984 ± 0.030**. This is promising but remains one seed on a time-structured stress proxy. Next: component ablations, 5 seeds, statistics, stronger controls, and heat-relevant validation.

**CPDM component ablation (2026-07-12):** Completed 15 folds in 12.9 minutes. GRU only = **0.985 ± 0.032 / 0.985 ± 0.033**; KAN-GRU without Hopfield = **0.993 ± 0.016 / 0.992 ± 0.023**; global-memory HopKAN = **0.975 ± 0.052 / 0.986 ± 0.024**; full CPDM-HopKAN = **0.991 ± 0.015 / 0.988 ± 0.021** (PR-AUC / ROC-AUC). Honest conclusion: temporal KAN is supported in this one-seed proxy benchmark, but the present Hopfield-memory formulation is not a performance gain. Preserve the dual-memory idea for a redesign targeting safe personalization, uncertainty, or sensor-dropout robustness. Before next experiment: download/import the two CPDM CSVs, run 5-seed KAN-GRU vs CPDM statistics, add strong controls, then predeclare a Hopfield redesign.

**CPDM S2 corrected pilot:** With the 30-sequence onboarding and five-sequence embargo, S2 remains PR-AUC **0.9988** and ROC-AUC **0.9990** on 131 scored sequences. It is a feasibility signal only. Next: full fixed-configuration all-subject comparison against a matched temporal GRU without KAN/Hopfield memory.

---

## Session — 2026-07-11: MULTI-SEED ABLATION COMPLETE ✅ (synthetic only)

- Set up the missing local JAX CPU runtime and confirmed `HeatGuard_hopkan.py` runs unchanged.
- Added `HeatGuard_hopkan_ablation.py` and ran 5 independently noised synthetic sessions, each across: HopKAN stored-pattern memory, HopKAN learned slots, KAN centroid, MLP stored-pattern memory, and MLP centroid.
- Saved raw per-seed measurements in `HeatGuard_ablation_raw.csv`, a mean ± SD table in `HeatGuard_ablation_summary.csv`, and `HeatGuard_ablation_pr_auc.png`.
- Important correction: associative memory outperformed centroid scoring, but the learned-slot variant had the highest mean PR-AUC (0.452 ± 0.328). The old single-seed statement that learned slots fail is superseded and must not be used.
- Next work: deletion/insertion faithfulness test for the existing gradient×input explanation; then the WESAD Colab runner.

---

## Session — 2026-07-11: ATTRIBUTION FAITHFULNESS AUDIT COMPLETE ✅ (synthetic only)

- Extended `HeatGuard_hopkan.py` with deletion/insertion testing for gradient×input attribution, using 12 high-scoring danger windows and 40 random feature orderings per window.
- Results: gradient×input deletion AUC **0.533** vs random **0.883** (lower is better); gradient×input insertion AUC **0.974** vs random **0.878** (higher is better).
- Created `HeatGuard_faithfulness_results.csv` and `HeatGuard_faithfulness_curves.png`.
- This establishes a controlled faithfulness result for the synthetic prototype only; it does not validate explanations on humans or clinical data.
- Next work: a WESAD real-data runner that the user can execute in Google Colab, because the present environment cannot reach dataset hosts.

---

## Session — 2026-07-11: WESAD REAL-DATA PIPELINE — BASELINES COMPLETE ✅

- User downloaded the full 2.43 GB WESAD raw release in Colab via KaggleHub; extracted wrist-only BVP, EDA, TEMP, and acceleration-magnitude features in 60-second windows with 10-second stride.
- The real-data table contains 2,755 windows from 15 subjects: 1,761 baseline and 994 stress. WESAD is used as a physiological stress/anomaly proxy, not as heat-stroke ground truth.
- Leakage-resistant leave-one-subject-out protocol: train one-class models only on baseline windows from 14 people and test on both labels of the unseen person.
- Results: Isolation Forest PR-AUC **0.752 ± 0.181**, ROC-AUC **0.835 ± 0.133**; One-Class SVM PR-AUC **0.707 ± 0.211**, ROC-AUC **0.724 ± 0.224**.
- Next: execute HopKAN under exactly the same LOSO split, then report the comparison honestly—including subject variability.

---

## Session — 2026-07-11: WESAD REAL-DATA HOPKAN COLD-START TEST COMPLETE ⚠️

- Ran HopKAN (KAN encoder + stored normal-pattern Hopfield energy) using the exact same leakage-resistant LOSO split as the baselines: train on baseline windows from 14 subjects only, test on baseline and stress in the unseen subject.
- Result: HopKAN PR-AUC **0.551 ± 0.246**, ROC-AUC **0.663 ± 0.234**. It underperformed Isolation Forest (0.752 ± 0.181 / 0.835 ± 0.133) and One-Class SVM (0.707 ± 0.211 / 0.724 ± 0.224).
- This is a valid negative result, not a failure to conceal. It shows the current prototype is sensitive to cross-person physiological shift. The corruption-based β calibration selected 32 in 14/15 folds, so it also needs scrutiny.
- Reporting rule: do **not** claim real-data HopKAN superiority. Present this as a cold-start limitation; evaluate a separately labelled personalized-baseline calibration setting next, because the intended wearable can learn its wearer’s normal state.

---

## Session — 2026-07-11: WESAD PERSONALIZED-BASELINE TEST COMPLETE ⚠️

- Ran a separately labelled deployment-style protocol: calibrate each method on the first 70% of the same person’s baseline windows, then test on the remaining baseline and stress windows.
- Results: HopKAN PR-AUC **0.851 ± 0.147**, ROC-AUC **0.814 ± 0.190**; Isolation Forest **0.939 ± 0.070 / 0.911 ± 0.111**; One-Class SVM **0.993 ± 0.020 / 0.990 ± 0.032**.
- Personal calibration improves all methods, but HopKAN remains below both conventional baselines. WESAD’s sequential condition blocks can confound time/context with stress; report this as a feasibility/proxy result only.
- Added `WESAD_RESULTS_INTERPRETATION.md` with exact protocols, tables, allowed claims, prohibited claims, and the Colab artifacts that must be downloaded before runtime reset.

---

## Session — 2026-07-11: REAL-DATA EVIDENCE PACKAGE VERIFIED ✅

- User uploaded the Colab result archive; extracted its four CSVs into `WESAD_RESULTS/` in this project.
- Checked the raw fold values against every reported summary: 2,755 WESAD feature windows, 30 conventional LOSO results, 15 HopKAN LOSO results, and 45 personalized results.
- Completed the claim audit and marked the evidence pipeline complete in `PHASED_PLAN.md`.
- Single source for reporting: `WESAD_RESULTS_INTERPRETATION.md`. It explicitly prohibits unsupported claims of real-data HopKAN superiority, heat-stroke detection, diagnosis, clinical accuracy, or prospective lead time.

---

## Session — 2026-07-11: REQUEST TO IMPROVE REAL-DATA HOPKAN

- User asked what can be done because the current HopKAN prototype trails conventional baselines on WESAD.
- Proposed valid improvement path: preserve the completed benchmark, strengthen wrist physiology features (HR/HRV, EDA tonic/phasic, movement-aware quality), add a train-only personalized-baseline adapter, repair the beta-calibration procedure that saturated at 32 in 14/15 LOSO folds, and then predefine/run the revised ablations under the same LOSO evaluation.
- Guardrail: no result may be selectively tuned on held-out subject labels or presented as a replacement for the verified baseline benchmark.

---

## Session — 2026-07-11: HOPKAN V2 RESEARCH PROGRAM STARTED

- User authorised a full, rigorous improvement program and is willing to undertake substantial work.
- Added `HOPKAN_V2_MASTER_PLAN.md`: frozen V1 rules, raw physiological feature engineering, personal baseline adaptation, prototype/hybrid memory, causal temporal encoder, nested LOSO evaluation, robustness/faithfulness tests, heat-relevant validation, and hardware evidence.
- First execution task: build a versioned WESAD wrist feature engine that extracts HR/HRV, EDA tonic/phasic dynamics, temperature change, and movement/signal-quality features. All baselines will be rerun with the same features.

**V2 environment update:** NeuroKit2 0.2.13 installed successfully in Colab. Next step is a single-subject S2 raw-signal feature pilot and quality audit before all-subject extraction.

**V2 S2 pilot update:** 176 windows and 25 raw-physiology features extracted with zero missingness. The repeated EDA low-sampling-rate warning is expected for 4 Hz Empatica EDA and will be suppressed for full processing; it does not indicate lost features.

**V2 full feature table update:** All 15 subjects processed in 16m28s. The frozen V2 table contains 2,755 windows and 25 features (10 PPG/HRV, 7 EDA, 4 temperature, 4 movement) with zero missingness. Saved in Colab as `wesad_v2_wrist_features.csv` plus a feature manifest. Next: nested LOSO baseline benchmark, then V2 HopKAN only after the feature benchmark is fixed.

**V2 nested baseline update:** Fully nested subject-held-out tuning on frozen V2 features yielded Isolation Forest PR-AUC **0.805 ± 0.210**, ROC-AUC **0.873 ± 0.140**, and One-Class SVM **0.788 ± 0.218 / 0.843 ± 0.159**. The V2 HopKAN prototype-memory comparison is now predeclared; no outer held-out labels may influence it.

---

## Session — 2026-07-08: HOPKAN MODEL BUILT + BENCHMARKED ✅ (Rung B done, synthetic data)

User said "start the work, begin the model" — the actual HopKAN model now exists, trains, and beats the baselines on detection quality.

**RESULTS (synthetic session, same data/protocol as `HeatGuard_pipeline.py`):**

| model | PR-AUC | ROC-AUC | alarm | lead time |
|---|---|---|---|---|
| **HopKAN** | **0.505** | **0.976** | 2330s | **18.2 min early** |
| IsolationForest | 0.085 | 0.701 | 2310s | 18.5 min early |
| OneClassSVM | 0.148 | 0.838 | 1880s | 25.6 min early |

**Talking point:** HopKAN's detection quality crushes the baselines (PR-AUC 3–6×, ROC-AUC 0.976) with comparable lead time. OC-SVM's longer lead comes with far worse precision (more false-alarm-prone scores). And HopKAN is interpretable — attribution figure shows *why* it fired (top driver at alarm: `EDA_std`, the erratic-sweating signal — matches the physiology story).

**What was built — `HeatGuard_hopkan.py` (JAX, CPU, Colab-ready; ~40s runtime):**
- KAN encoder: 2 layers (16→24→8), real B-spline edges (Cox–de Boor, grid 5, order 3) + SiLU base path (efficient-KAN style).
- Modern Hopfield memory: training uses 32 learnable slots (softmax retrieval, β=4) to shape the encoder; anti-collapse variance hinge + attention-entropy penalty.
- **Inference memory = the 140 encoded normal training windows themselves** (Ramsauer-style stored patterns). Anomaly score = Hopfield energy: `-(1/β)·logsumexp(β·z·Z_storeᵀ)`.
- **β calibration recipe (normal-data-only):** make synthetic negatives by corrupting held-out normal windows (noise + per-feature shuffle), pick β maximizing normal-vs-corruption AUC → **β = 1**. (This is the "calibration recipe" contribution from the proposal, working.)
- One-class training on first 30 min (normal only), leakage-controlled; same alarm logic (99th-pct threshold from normal + persistence 4) and metrics as baselines.

**Design lesson captured (for the paper's ablation!):** first attempt scored with retrieval-mismatch against free-floating learned memories + β picked by "tightest normal spread" → ROC 0.365 (worse than chance; anomalies retrieved *better* than normals). Fix = stored-pattern memory + energy score + corruption-calibrated β → ROC 0.976. This is a genuine, citable negative result for the ablation study.

**Files added/updated in ML PBL folder:**
- `HeatGuard_hopkan.py` — the model (single source of truth)
- `HeatGuard_hopkan_results.csv` — the table above
- `HeatGuard_result_hopkan_leadtime.png` — headline figure (HopKAN vs baselines, lead-time arrow)
- `HeatGuard_result_hopkan_interpret.png` — "why it fired" attribution bar chart
- `HeatGuard_hopkan_model.pkl` — trained weights + Z_store + scaler + β

**Environment note (sandbox):** PyTorch CPU wheels unavailable (proxy blocks download.pytorch.org; PyPI torch needs ~3GB CUDA libs) → implemented in **JAX** (works fine on CPU, preinstalled on Colab). If porting to torch later, the math is 1:1.

(User asked to stay on Claude Fable 5; model routing isn't controllable from chat — mitigation is this log: paste it into any new chat to continue losslessly.)

**Next steps:**
- Swap synthetic → real data (PhysioNet stress/exercise, AutoTherm) → real lead-time/PR-AUC numbers.
- Multi-seed runs + proper ablation table (KAN-only, Hopfield-only, MLP encoder, learned-slot vs stored-pattern memory).
- Faithfulness test for the attributions (deletion/insertion curves) — the interpretability claim needs this.
- Update abstract's results sentence once

---

## Session — 2026-06-27 (part 2): abstract updated to user's edited version

User pasted their own edited abstract + corrected front matter. Regenerated the IEEE abstract doc to match (saved as **`HeatGuard_IEEE_Abstract_v2.docx`** because the original was open/locked in Word):
- **Authors:** Rayhan Hameed1 (24AC0044), Monish S2 (24AC0033), and Rajasree R3 (guide, no roll no.).
- **Affiliation:** Department of Electronics and Communication (Advanced Communication Technology), Chennai Institute of Technology, Chennai, India. (Changed from earlier CSE/placeholder.)
- **Corresponding Author:** filled as Rayhan Hameed (rayhanhameed5@gmail.com) - user can change.
- **Abstract body:** user's verbatim edited wording (smart quotes applied); Index Terms unchanged; title + page-1 footnote kept.
- Rebuilt, validated, visually QA'd - clean single page.

**Resolved (same session):** user closed Word; original `HeatGuard_IEEE_Abstract.docx` overwritten with the v2 content and the v2 + lock files removed. Single file of record.

**Optional polish offered (not applied):** "potentially very preventable" -> "largely preventable"; "...found that the early-warning lead time ... was the headline metric" -> "...with early-warning lead time ... as the headline metric"; drop "some" before "rule-based".

---

## Session — 2026-06-27: IEEE-format abstract drafted for the professor

User asked for a detailed abstract in **IEEE format** to show the professor. Confirmed via questions: full IEEE first-page block, **honest proposal-stage** framing, **Word .docx** deliverable.

- Re-read `PAPER_PROPOSAL.md`, `RELATED_WORK.md`, `PROGRESS_LOG.md`, and the venue-agnostic proposal `.docx` to ground the abstract in the locked story + the §4 contributions.
- **Novelty web-check:** KAN anomaly detection (KAN-AD) and KAN+VAE hybrids exist, but **no published KAN + Modern Hopfield associative-memory fusion** → the "first fusion" claim holds (phrased "to the authors' knowledge").
- Wrote a ~250-word IEEE abstract: problem (core temp is invasive) → one-class "learn-normal" framing → **HopKAN** (KAN encoder + Hopfield memory) → calibration recipe + faithfulness-tested interpretability → evaluation protocol (early-warning **lead time**, leakage-controlled, vs. rule/IsoForest/OC-SVM/autoencoder) → honest note that only a **simulated-data** pipeline confirms feasibility so far; live ₹2,000 open-hardware demo planned.
- IEEE **Index Terms** line (9 keywords, alphabetical).
- Title/author block: Monish S (24AC0033), Rayhaan Hammed (24AC0044), CSE, `[Institution Name]` placeholder; page-1 footnote marks it a CS 4511 PBL study and a screening aid, **not** a medical device.
- Built + visually QA'd **`HeatGuard_IEEE_Abstract.docx`** (Times New Roman, centered title, bold justified abstract, italic index terms). Validated; renders cleanly on one page.

**User to fill before sending:** `[Institution Name]`, `[City]`, Monish's email, and a mentor/advisor line if the professor wants one. Decide whether to keep the long title or shorten it.

**Next:** swap synthetic data for PhysioNet/AutoTherm → real lead-time / PR-AUC numbers, then update the abstract's results sentence; grow the proposal into the full LaTeX manuscript.

---

## Session — 2026-06-22 (part 3): filled the 3 method slides in the deck

User uploaded an updated deck (`HeatGuard_PBL_Review1-053a7d91.pptx`, now 13 slides) and asked to add 3 slides explaining (1) Hopfield, (2) KAN, (3) the fusion. The deck **already had empty placeholder slides** titled HNN (6), KAN (7), HOPKAN (8) — so I filled those rather than create duplicates.

- Cloned the deck's own body-text style (slide 3 textbox) so fonts/spacing/footer/header all match the template exactly.
- **Slide 6 → "Modern Hopfield Network (HNN)"**: associative memory; classic vs modern (Ramsauer 2020); β dial; mismatch = anomaly score; learns from normal only.
- **Slide 7 → "Kolmogorov–Arnold Network (KAN)"**: MLP vs KAN; spline curve on every edge; interpretable; encodes sensor windows transparently.
- **Slide 8 → "HopKAN — KAN + Hopfield Fusion"**: pipeline; differentiable joint training; β calibration; explainability; one-line summary.
- Visually QA'd slides 6–8 (rendered to images) — all fit cleanly, no overflow, template preserved.
- Saved as **`HeatGuard_PBL_Review1_v2.pptx`** in the ML PBL folder (kept the upload untouched).
- Note: footers still say "Review 0" and "[Review Date]" — user to fill the date; "Review 0" vs "Review 1" wording is the user's call.

---

## Session — 2026-06-22 (part 2): built demonstrable "progress" artifacts for Review 1

User wanted to show *actual progress*, not just slides. Built and verified:

1. **`HeatGuard_Starter_Notebook.ipynb`** — runnable Colab notebook, the Week-1 pipeline end-to-end on **synthetic** physiological data (no downloads needed; swap one cell for real PhysioNet/AutoTherm later):
   - simulate signals → 60s sliding windows (mean/std/slope) → PSI danger labels (Moran 1998) → baselines trained on NORMAL only (**Isolation Forest, One-Class SVM**) → anomaly scores → smoothed alarm (threshold from normal + persistence) → **lead time** + PR-AUC/ROC-AUC → plots → HopKAN (Week-2) scaffold.
   - **Verified it runs top-to-bottom** (all 9 code cells execute). Results: Isolation Forest warns **18.5 min early**, One-Class SVM 25.6 min early, before the PSI danger crossing at minute 57. (PR-AUC low by design → that's why lead time is the headline metric — noted in the notebook.)
   - Plain-script copy: `HeatGuard_pipeline.py`; results table: `HeatGuard_baseline_results.csv`.
2. **Result figures** (also good for the deck): `HeatGuard_result_signals_PSI.png`, `HeatGuard_result_leadtime.png` (the lead-time headline plot).
3. **Diagrams for the deck:** `HeatGuard_diagram_architecture.png` (HopKAN method pipeline) and `HeatGuard_diagram_wiring.png` (ESP32 + sensors wiring).

**Talking point for the panel:** "Baselines (Rung A of my ladder) already run and give ~18 min early warning on simulated data; next I swap in the KAN+Hopfield engine and the real datasets." This shows momentum + that the metric pipeline works.

**Note:** synthetic data is a *scaffold to prove the pipeline*, not a result claim — say this honestly. Real numbers come once PhysioNet/AutoTherm are loaded.

---

## Session — 2026-06-22 (Review 1 / "0th review" prep)

**Context:** Review is tomorrow. User already has the PPT (`HeatGuard_PBL_Review1.pptx`) and proposal (`HeatGuard_HopKAN_Proposal_VenueAgnostic.docx`) plus `MASTER_NOTES.md`. User asked for a *separate, from-zero understanding document* — "imagine I don't know anything."

**Done this session:**
1. Read all three uploaded files (master notes, venue-agnostic proposal, Review 1 slides) end to end.
2. Created **`HeatGuard_UNDERSTAND_FROM_ZERO.md`** — a complete beginner's explainer:
   - 30-sec pitch · HeatGuard-vs-HopKAN distinction · heat-stroke problem · anomaly detection ("learn normal, flag weird") · Hopfield network · KAN · the HopKAN fusion · key terms (calibration, lead time, faithfulness, ablation, PSI, etc.) · honest novelty story · datasets · hardware + demo · likely viva Q&A · 5-thing cheat sheet · pre-review admin checklist.
3. Created this `PROGRESS_LOG.md`.

**Deliverables in `ML PBL` folder:**
- `HeatGuard_UNDERSTAND_FROM_ZERO.md` ← NEW (the study guide)
- `PROGRESS_LOG.md` ← NEW (this file)
- `HeatGuard_PBL_Review1.pptx` (existing, user-made)
- `HeatGuard_HopKAN_Proposal_VenueAgnostic.docx` (existing, user-made)
- `MASTER_NOTES.md` (existing)

**Still open / user to-do before review:**
- Fill `[Mentor Name]` on title slide and `[Review Date]` in footers of the PPT.
- Confirm team list on slides: Monish S (24AC0033), Rayhaan Hammed (24AC0044).
- Re-read the cheat sheet + Q&A in the understanding doc.

**Project state recap (the locked story):**
- **HeatGuard** = cheap wearable heat-stroke early-warning band. **HopKAN** = the AI engine = KAN encoder + Modern Hopfield memory.
- Method = one-class anomaly detection ("learn normal, flag deviation").
- Novelty = first KAN+Hopfield fusion (anywhere) + a calibration recipe for Hopfield anomaly detection.
- Headline metric = early-warning **lead time**. Differentiator = interpretability (proven by faithfulness).
- Honest framing: anomaly-detection-for-heat-stroke already exists (Yaldiz 2023 = baseline); commercial devices exist (be open/cheap/interpretable instead); screening aid, NOT a diagnosis.
- Datasets: PhysioNet stress/exercise (primary) + AutoTherm thermal (secondary); real heat use shown on hardware.

**Suggested next steps (future sessions):**
- Build the starter Colab notebook (load datasets, compute PSI labels, run Isolation Forest + autoencoder baselines).
- Draft ESP32 firmware + wiring diagram.
- Grow the proposal into the full LaTeX master manuscript.
- Build a ranked, dated venue map.
