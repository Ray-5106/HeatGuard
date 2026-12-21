# HeatGuard — EDII-TN IVP Proposal + Voucher A Deck — Work Log

Started: 2026-09-28 19:30 IST

## Task
- Fill IVP_Template.docx (EDII-TN Innovation Voucher Programme proposal) for HeatGuard
- Fill new_presentation_templateVoucher_A.pptx for HeatGuard
- Design style: match iKwath (Kwatha_Modified) deck
- Source: ML PBL folder

## Progress
- [ ] Read templates + iKwath reference
- [ ] Gather HeatGuard facts from folder
- [ ] Build IVP docx
- [ ] Build Voucher A pptx
- [ ] Verify (render, check facts)
- [ ] Deliver to folder

## Notes / decisions
- 19:45 Read both templates. IVP docx = 15 question headings + "Project Milestone / Activity". Voucher A deck = 8 slides (title, novelty, problem, solution, budget table, competitive advantage, social/env impact, pictures), 13.33x7.5 in.
- iKwath style captured: white slides, Times New Roman Bold, navy title, outlined rounded "pill" section labels over rounded outline boxes, numbered circle badges, icon rows, tick/cross matrix, coloured footer band with italic tagline + slide no.
- Sources used: Viksit Bharat proposal content (problem stats, method, results, team), HARDWARE_PLAN + BOM, PROJECT_REPORT_PROGRESS (actual built hardware = ESP32-S3 + MAX30102 + MLX90614 + BME688 + Grove GSR, no IMU), INVENTION_DISCLOSURE (N1-N7), PBL deck v2 images.
- Decision: HeatGuard palette = ember orange (matches Voucher template orange) + navy; iKwath layout language kept.
- Budget draft (to confirm): total Rs 3,30,000; IVP 90% = 2,97,000; applicant 10% = 33,000.
  R&D 45k | Market research 15k | Materials 40k | Fabrication 90k | Testing 60k | Feasibility 15k | IPR 45k | Other 20k
- Open items for Ray: knowledge partner name (assumed CIT / CIT incubation cell), company name (assumed Team HeatGuard, CIT), photo of built band (placeholder on slide 8), vendor quotes for budget lines.
- 20:15 DECK DONE: HeatGuard_IVP_VoucherA.pptx (8 slides, same order/titles as Voucher A template; iKwath-style layout; ember/navy palette). Built with pptxgenjs in cloud session (build_deck.js). Validated + visually checked.
  Slides: 1 title, 2 novelty (6 new elements + architecture + today vs HeatGuard), 3 problem (4 problems, TN stats 88/61/15/5%, strain window), 4 solution (6-step flow, band v1 wiring, Normal/Alert/Unsure, parts), 5 budget table in Voucher A format + chart, 6 comparison matrix + validated results + limits, 7 social/env impact + SDGs 3/8/9/10/13 + users, 8 pictures (console, wiring, architecture, UX, results, worker).
  Note: no photo of the built band exists in the folder; slide 8 uses console screenshot + diagrams. Add band photo if available.
- Next: IVP docx.
- 20:45 DOCX DONE: HeatGuard_IVP_Project_Details.docx (+ .pdf), 7 pages, built on the IVP template (python-docx). All 15 template questions answered and numbered; typo "advantagee" fixed; figures (band wiring, architecture); tables for hardware, competitors, price, total cost, timeline; Project Milestone / Activity page = Voucher A table + line-item breakdown (sums checked: 3,30,000).
  Fixed a hidden section break inside the template's "Project Milestone / Activity" heading that pushed content to a new page.
- Timeline assumes sanction by 1 Nov 2026: M1 provisional patent + ethics + PCB design (30 Nov 2026); M2 band v2 (31 Dec 2026); M3 on-device model (31 Jan 2027); M4-M5 pilot 20-30 volunteers (31 Mar 2027); M6 design freeze + complete patent spec (30 Apr 2027).
- Also saved deck PDF: HeatGuard_IVP_VoucherA.pdf

## Status: BOTH DOCUMENTS DELIVERED
## To confirm before submission
1. Knowledge partner name (used: Chennai Institute of Technology (CIT), Chennai)
2. Applicant/company line (used: Rayhan Hameed, Team HeatGuard, CIT)
3. Budget figures -> replace with vendor quotations
4. Sanction/start date (timeline assumes 1 Nov 2026)
5. Photo of the built band for slide 8 (none in folder)
6. Phase-2 outdoor-work pilot partner (stated as "to be approached", none claimed)

## 2026-09-28 20:30 — Budget rework (Ray)
- Ray: applicant side = Rs 7,000 already spent on prototype + Rs 5,000 more. Nothing else.
- So applicant 12,000 = 10% -> total project Rs 1,20,000, IVP Rs 1,08,000 (90%).
- Heads (total / IVP / applicant): R&D 12,000/12,000/- | Market 5,000/5,000/- | Materials 10,000/5,000/5,000 | Fabrication 45,000/38,000/7,000 | Testing 20,000/20,000/- | Feasibility 4,000/4,000/- | IPR 20,000/20,000/- | Other 4,000/4,000/-
- Assumption: the 5k goes to Materials (sensor evaluation set), the 7k sits in Fabrication (band v1 built).
- Pilot bands cut 12 -> 6 (rotated across 20-30 volunteers); WBGT meter replaced by temp/humidity reference meter; 1 chest-strap HR monitor instead of 2.
- Deck: edited Ray's own uploaded version (his edits kept: mentor line removed, "BAND" title). Only slide 5 changed (table, chart, "what each line buys", tagline). Saved as HeatGuard_IVP_VoucherA_v2.pptx (+pdf); original left untouched.
- Docx rebuilt with same numbers: Q14 total cost, Voucher A table, line-item breakdown, "12 pilot units" -> 6 in scope/benefits/timeline.
- Open: check with EDII whether the 7k already spent (before sanction) counts as applicant contribution.
