# Heat-Relevance Dataset Scouting — Workstream D

Last updated: 2026-07-12. Goal: find public data that lets CPDM-HopKAN make a *heat-relevant*
claim, since WESAD only validates the wearable-anomaly machinery (stress proxy, no heat label).

## The honest constraint
A true exertional-heat-stroke (EHS) dataset with labeled collapse events is essentially not public
(the strongest one — US Army Rangers, 3 EHS cases — is not confirmed public). So the realistic path
is a **graded strain ladder**: use public *exercise-in-heat / exertion* wearable data, derive a
**defensible continuous strain target** (PSI-style), and frame the claim as
"early detection of rising physiological strain," with EHS as the motivating extreme — not a
validated EHS detector. This is publishable and honest; an EHS-accuracy claim is not.

## Ranked candidate datasets (public, wrist-wearable, Empatica-family = transfers from WESAD)

### 1. Wearable Device Dataset from Induced Stress and Structured Exercise  ★ best next step
- Zenodo: https://zenodo.org/records/13993658  (also on PhysioNet and CONICET Digital)
- 36 healthy volunteers, **Empatica E4** (EDA, BVP→HR/HRV, skin TEMP, 3-axis ACC) — *same sensor
  family and feature pipeline as our WESAD V2 extractor, so our NeuroKit2 code transfers almost
  as-is.* Conditions: STRESS, AEROBIC exercise, ANAEROBIC exercise.
- Why it matters: AEROBIC/ANAEROBIC exercise raises HR + skin temp = a real exertion-strain
  gradient, not just cognitive stress. Lets us test cross-dataset transfer and a graded-strain
  target with the identical wrist modality.
- Action: download in Colab, run the SAME V2 feature + causal-sequence pipeline, evaluate
  CPDM-HopKAN cross-dataset (train WESAD → test this, and LOSO within it).

### 2. "Wearable Physiological Signals under Acute Stress and Exercise Conditions"
- Nature Scientific Data 2025: https://www.nature.com/articles/s41597-025-04845-9
- Public exercise + stress physiological set; second transfer/generalization dataset.

### 3. Core-temperature-from-HR as a STRAIN-LABEL generator (not a dataset, a labeling tool)
- Buller/US Army ECTemp-style HR→core-temp Kalman model; multiple validated HR→Tc algorithms
  (systematic review PMC9572283; elite-athlete algorithm PMC9256956).
- Use it to compute a **PSI ladder** on any exercise dataset:
  PSI = 5·(Tc_t − Tc_0)/(39.5 − Tc_0) + 5·(HR_t − HR_0)/(180 − HR_0), clipped [0,10].
  Bands: 0–3 low, 4–6 moderate, 7–8 high, 9–10 critical. Label "elevated strain" = PSI ≥ 7.
  This is the SAME PSI the project's synthetic pipeline already used — consistent story.

### 4. Occupational heat-strain references (labels/thresholds, mostly not open microdata)
- CDC/NIOSH PSI sustainability study: https://stacks.cdc.gov/view/cdc/248547
- Real-time heat-strain classifier from HR + skin temp: https://pubmed.ncbi.nlm.nih.gov/18946156/
- Use for threshold justification and the strain-band definition, not as training data.

## Recommended plan (in order)
1. **Transfer test on dataset #1** (Zenodo 13993658): rerun V2 features + causal sequences, then
   CPDM-HopKAN LOSO + WESAD→exercise cross-dataset. This is the strongest near-term heat-relevant
   evidence we can get from public data. (Colab cell drafted in MORNING_RUNBOOK.md.)
2. **Derive the PSI strain ladder** using an HR→core-temp estimator, and evaluate the model on a
   graded target (regression to PSI + "elevated-strain" detection), not just binary stress.
3. **Report as strain detection**, keep EHS as motivation. State the gap to prospective EHS
   validation as future work requiring an IRB-approved heat-exposure protocol.
4. **Hardware pilot** (HARDWARE_PLAN.md) provides device feasibility + a small, safe,
   ethics-approved self-logging demo — never heat-to-symptoms exposure.

## Hard ethical line (protects publishability)
No dataset or pilot may involve exposing people to heat until strain/collapse. Any new human data
requires IRB/ethics approval and a safe, supervised, stop-early protocol. Heat-to-symptom data is
both unpublishable and unlawful without oversight, so it cannot serve the goal.

## Sources
- Zenodo stress+exercise wearable dataset: https://zenodo.org/records/13993658
- Nature Sci Data 2025 stress+exercise: https://www.nature.com/articles/s41597-025-04845-9
- Core-temp-from-HR systematic review: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9572283/
- Elite-athlete HR→core-temp algorithm: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9256956/
- Real-time heat-strain classifier (HR+skinT): https://pubmed.ncbi.nlm.nih.gov/18946156/
- CDC/NIOSH PSI study: https://stacks.cdc.gov/view/cdc/248547
- WESAD (current dataset): UCI Machine Learning Repository / Kaggle mirror orvile/wesad-...
