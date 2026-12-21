# Project Report (Exam) — Progress Log

_Started 2026-09-24. Paste this file into a new chat to resume._

## Task
Build the PBL project report for the exam in the exact format of `PROJECT_REPORT_FORMAT.docx`
(CIT / Anna University format: title page, bonafide certificate, acknowledgement, institution +
department vision/mission, POs, PSOs, PEOs, abstract, TOC, list of tables/figures/abbreviations,
Chapters 1–7, references, PO/PSO attainment table).

## Students
- Rayhan Hameed (24AC0044)
- Monish S (24AC0032)
- Department of Electronics and Communication (Advanced Communication Technology)

## Project content source
`ML PBL` folder: CPDM-HopKAN / HeatGuard wearable physiological-strain early-warning.
Main sources: MASTER_INDEX.md, PAPER_DRAFT.md, CPDM_HopKAN_Paper_Draft_v0.6.docx, figs_e5/, hardware/.

## Template notes
- A4, Times New Roman, body 13.5 pt, 1.5 spacing, justified; red text in template = fields to replace.
- Template dept is VLSI; ours is ECE (ACT) → faculty names + dept vision/mission/PEO/PSO must change.
- Hardware status per files: components in hand, not yet built/tested (as of Aug 2026).

## Open questions for Ray
- Faculty names (HOD, Program Coordinator, Year Coordinator, Supervisor)
- ECE (ACT) dept vision / mission / PEOs / PSOs
- Final title / system name
- Hardware built or not

## Log
- 2026-09-24: Read template (28 pp) and project folder. Asked Ray the open questions above.
- 2026-09-24: Ray's answers: title = HeatGuard ("HEATGUARD: WEARABLE EARLY WARNING OF PHYSIOLOGICAL STRAIN
  USING A DUAL-MEMORY KAN-HOPFIELD NETWORK"); hardware = built and tested (photos/readings to come);
  faculty = placeholders; dept pages = from last year's doc.
- Ray sent REPORT.docx (his Nov-2025 internship report). Took from it: EC(ACT) dept vision + DM1-DM5,
  HOD Dr. P. Ezhilarasi, Program Coordinator Mrs. A. Tamilselvi, Dr. R. Rajasree (also PBL mentor per
  HeatGuard_PBL_Review1.pptx). Year Coordinator still unknown -> red placeholder.
- Flag for Ray: review deck lists Monish as 24AC0033, Ray said 24AC0032 (report uses 24AC0032).
- Flag for Ray: deck hardware list (MLX90614, BME688) differs from firmware v2 (MAX30205, SHT31). Report
  follows firmware v2 until he confirms which parts were built.
- Plan: python-docx build, own diagrams (matplotlib), results figs from figs_e5/, hardware results as red
  placeholders until Ray sends photos + measured numbers.
- 2026-09-24 (v1 DONE): HeatGuard_Project_Report.docx + .pdf saved in this folder. 54 pages
  (14 front matter i-xiv, 40 main). Built with python-docx; build scripts kept in the cloud session
  (lib.py, build.py, chapters.py, figs.py, pages.py, make.sh). Page numbers in TOC/lists auto-computed.
  Structure follows PROJECT_REPORT_FORMAT: title, bonafide, acknowledgement, institution + EC(ACT) dept
  vision/mission (text boxes), POs, PSOs, PEOs, abstract, TOC, lists, Ch1-7, 31 references, PO/PSO attainment.
  Results use the E*=5 canonical numbers (864 folds, B6 0.920 vs A1 0.900, p=0.035) + all honest negatives.
- RED placeholders still to fill in Word: Year Coordinator name; supervisor designation; Table 3.2 parts
  note (MLX90614/BME688 vs MAX30205/SHT31); Figures 5.1, 5.2 (hardware photos), 6.9 (logged trace);
  Table 6.8 measured bench values; viva date line left blank on purpose.
- Next pass (waiting on Ray): hardware photos + bench numbers, confirm sensor parts, Year Coordinator
  name, Monish reg no (24AC0032 vs 24AC0033 in deck), supervisor designation.

## 2026-09-26: Understanding session (discussion in chat)
- Ray asked for a from-scratch-to-in-depth explanation of the project. Explained in chat in 7 levels:
  L0 one-line pitch; L1 the problem (heat strain, window to act, why thresholds fail); L2 end-to-end flow
  (sensors -> 60 s windows -> 25 features -> 6-window sequence -> model -> alert/abstain); L3 each block with
  analogies (KAN, GRU, global + personal Hopfield memory, gate, trusted update, uncertainty head);
  L4 the maths (KAN edge, Hopfield energy/softmax retrieval, loss with uncertainty term, selective accuracy);
  L5 how we tested (LOSO 864 folds, onboarding/embargo, 9 ablations, epoch sweep, transfer, faithfulness);
  L6 results + honest negatives; L7 likely examiner questions with answers.
- Also done by now: final report printed (55 pp), PBL deck v2 (14 slides), maths handout PDF (3 pp).
- 2026-09-26: ACTUAL HARDWARE (Ray): MAX30102 (SpO2/PPG, 0x57), MLX90614 (IR skin temp, 0x5A), BME688 (air T/RH/
  pressure/gas, 0x76/0x77), Grove GSR (analog GPIO4). NO MPU-6050 -> no motion sensor.
  Decision: on the band the 4 motion features are filled with training-set means (same as the sensor-dropout test;
  measured cost of losing motion = PR-AUC -0.010 to -0.015). BME688 is not a model input; used for context/heat index.
  Future: add IMU back or retrain a 21-feature model; feed BME688 ambient data into the model.
  Updated report (tables 3.2, 4.3, figs 4.1/4.4/4.5, sections 4.3, 4.13, 5.6, 5.7, 6.12, refs 29-31), deck v2
  (slides 4, 13) and maths handout. All saved in this folder. Report still 55 pages.

## 2026-09-26 — Explained KAN curve pieces (SiLU, B-splines, coefficients)
- User asked what SiLU, B1..B8 and c1..c8 are.
- Explained: SiLU(x) = x * sigmoid(x), smooth version of ReLU; gives each curve a default shape, weight w scales/flips it.
- B-splines: 8 fixed bell-shaped bumps on [-3, 3] (5 intervals + 3 for cubic), always sum to 1, only 4 non-zero at any x; fixed, not learned.
- c1..c8: learned heights of the bumps; changing them bends the curve locally (like sliders on an equaliser).
- Worked number example at x = 1.2 given in chat.

## 2026-09-26 — Front pages from FRONT_3_PAGES - REPORT.docx
- User sent a new front-pages template (cover + inner title page, CIT logo, PBL of Intelligent Computing Using Machine Learning).
- Replaced title with HeatGuard title and names with RAYHAN HAMEED (24AC0044), MONISH S (24AC0033); all other text, logo and formatting kept.
- Removed one blank line before "Submitted by" on each page so the longer title does not spill onto an extra blank page.
- Output: HeatGuard_Front_3_Pages.docx / .pdf
- 2026-09-26: Attached user's bonafide certificate page (154t134t341t.docx) as page 3 of HeatGuard_Front_3_Pages. Added as its own section so its original margins are kept; content unchanged. File is now exactly 3 pages.
- 2026-09-26: Front 3 pages re-aligned to the main report's margins (left 1.5", right/top/bottom 1"). Trimmed a few blank lines so each page still fits on one sheet; Internal/External Examiner line now uses a right tab so it sits flush with the right margin.

## 2026-09-26 — Full report with new front pages
- Replaced the old title page + bonafide in HeatGuard_Project_Report_FINAL with the 3 new front pages (cover, title, bonafide from HeatGuard_Front_3_Pages).
- Front pages kept as their own section (no page number shown); roman numbering resumes at iii on Acknowledgement so every TOC entry (Abstract viii, Lists xii/xiii/xiv, Chapter 1 = 1) still matches.
- Output: HeatGuard_Project_Report_PRINT.docx / .pdf (56 pages). HeatGuard_Project_Report_FINAL left untouched as backup.
- 2026-09-26 12:10: User sent FRONT_3_PAGES - REPORT 2.docx (template with 1" margins all round, 3 pages incl. its own bonafide layout). Filled it with HeatGuard title, names, bonafide text, HOD Dr. P. Ezhilarasi (Associate Professor) and Supervisor Dr. R. Rajasree (Assistant Professor). Merged into PRINT report as its own section with the template's 1" margins; rest of report keeps 1.5" left margin. Page numbers and TOC unchanged (Ack = iii, Ch.1 = 1). 56 pages.
- 2026-09-26 13:27: Gave 5-min simple explanation of KAN, Hopfield, GRU, beta for presentation (in chat).
- 2026-09-26 13:32: Gave likely viva questions + one-line answers (data, sensors, no IMU, p-value, weaknesses, why not CNN/LSTM, deployment).
