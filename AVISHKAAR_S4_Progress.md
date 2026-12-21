# AVISHKAAR Season 4 Hackathon: Progress Log

**Started:** Sat 07 Nov 2026, 19:08 IST
**Participant:** Prithika (ECE ACT, CIT Chennai)

---

## 1. Event details (verified from Unstop listing via search, 07 Nov 2026)

- **Organiser:** Aditya Institute of Technology and Management (AITAM), Tekkali, Andhra Pradesh
- **Mode:** Offline (grand finale at AITAM)
- **Prize pool:** ₹3,00,000
- **Team size:** 2 to 4, all members from the **same college**
- **Eligible years:** I, II, III, IV
- **Registration fee:** listed as free on aggregator sites (confirm on Unstop)
- **Themes:** Digital Empowerment for Rural Communities, Urban Mobility and Traffic Management, Agriculture and Food Technology, Medical and Health, Waste Management and Recycling, Renewable/Sustainable Energy Solutions, Tourism and Travel, Student Innovation

### Timeline
| Phase | What | Dates |
|---|---|---|
| 1 | Team registration on Unstop | 06 Oct to **07 Nov 2026, 06:29 PM CUT (about 11:59 PM IST)** |
| 2 | Idea submission: abstract + 1-minute video pitch | 14 Nov to 19 Nov 2026 (closes about 11:59 PM IST on 19 Nov) |
| 3 | Evaluation by academic and industry experts | After 19 Nov |
| 4 | Mentoring for top 100 teams, weekly sessions (count towards final score) | After shortlisting |
| 5 | Grand finale at AITAM, Tekkali | Possibly 26 Dec 2026 (one aggregator, not confirmed) |

**Judging focus:** unmet need, innovation, technical soundness, feasibility, real-world impact.

**Note:** A separate *Virtual* track (₹50K, online, register by 14 Nov) also exists. Do not confuse the two.

---

## 2. Urgent action
- [ ] Register team on Unstop before about 11:59 PM IST tonight (07 Nov). Only about 4.5 hours left at time of logging.

---

## 3. Discussion log

### 07 Nov 2026, 19:08 IST
- User shared the event brief.
- Claude flagged the registration deadline (tonight) and the abstract + 1-minute video requirement for 14 to 19 Nov.
- Claude mapped existing projects to themes (see chat). Strongest candidates:
  - Waste Management: AquaBot
  - Agriculture and Food: FreshGuard
  - Medical and Health: FlowGuard / breath detector / non-invasive haemoglobin / iKWATH
  - Renewable Energy: RF energy harvesting
  - Rural / Sustainable: VARUNA SiltSurveyor
- Pending user decision: team members and which project/theme to submit.

### 07 Nov 2026, 19:24 IST
- User connected the "ML PBL" folder (on Rayhan's laptop) and said "I want to put this". The folder holds **HeatGuard**, not the motor predictive-maintenance PBL.
- **HeatGuard:** a personalised wrist band (ESP32, PPG, EDA, skin and ambient temperature, accelerometer) that gives early warning of heat strain for outdoor workers and athletes. The AI engine is **CPDM-HopKAN** (KAN encoder + global and personal Modern Hopfield memories, abstains when unsure, explainable alerts).
- **Theme fit:** Medical and Health (primary). Student Innovation as a fallback.
- **Assets already in the folder:**
  - IEEE abstract (`HeatGuard_IEEE_Abstract.docx`)
  - Viksit Bharat design proposal plus content markdown
  - Project report (FINAL / PRINT)
  - PBL review decks
  - Demo / Inference Console HTML
  - Hardware package (firmware v2, BOM about ₹7,000, wiring guide, bench protocol)
  - Ad and product films, all longer than 1 minute: Ad 103 s, Ad_v2 115 s, Ad_v4 104 s, v5 118 s, Product_Film 71 s, Product_Film_VO 89 s
- **Key results from the proposal:**
  - 864 LOSO folds on Zenodo 13993658, 24 subjects
  - PR-AUC 0.9825 vs control 0.9841 (parity)
  - Selective accuracy at 80 percent coverage: 0.92 vs 0.90, Wilcoxon p = 0.0351
  - Faithfulness audit passed
- **Issues flagged to the user:**
  1. **Team size:** the Viksit Bharat team was already 4 (Rayhan lead, Monish S, Yuvan Shankar, Lohith C). Adding Prithika makes 5, over the cap of 4, so the AVISHKAAR roster needs a decision.
  2. **Inconsistent subject count:** the ad script says "forty-eight people" but the proposal says 24 subjects. Fix before reusing the video.
  3. **Overclaim:** the ad's "half an hour before collapse" goes beyond what has been validated (strain detection, not heat stroke). Keep the honest framing.
  4. **Video length:** every existing video runs past 1 minute and needs a 60 s cut.
  5. **Other submissions:** HeatGuard is already in Viksit Bharat and under review at ITEGAM-JETIA (blind review). Check the dual-submission rules. Do not attach the manuscript publicly.
  6. **Finale prototype:** the finale is offline, so a physical band or bench rig is needed by late December. Hardware status needs confirming.

### 07 Nov 2026, 19:26 IST
- **AVISHKAAR team confirmed:** Rayhan, Monish, Darius, Kishore (4 members, all from CIT). Prithika is supporting the team but is not on the roster.
- **Hardware:** user confirms the HeatGuard band has been built successfully. This resolves the finale prototype concern. Use real hardware footage in the 1-minute video.

### 07 Nov 2026, 19:27 IST: Problem statement for the Unstop registration form
Style: UK English, no dashes, no semicolons, written to sound like a student wrote it.

**Title:** HeatGuard: A Personalised Wrist Band for Early Warning of Heat Strain in Outdoor Workers
**Theme:** Medical and Health

**Problem statement (about 150 words):**
Every summer, millions of outdoor workers in India such as construction labourers, farmers, brick kiln workers and delivery riders keep working through temperatures above 40 degrees Celsius. Heat strain builds up slowly over tens of minutes, but the person going through it is usually the last one to notice, because heat dulls self judgement and stopping work often means losing wages. A recent study of outdoor workers in Tamil Nadu found that most of them were exposed to heat above safe limits in summer, and many reported lost productivity and lost wages because of it. The tools available today do not solve this at the level of the individual. Heat advisories cover a whole district, WBGT meters measure the environment rather than the person, and consumer smartwatches compare everyone to a population average, so they either raise false alarms or stay silent without giving a reason. What is missing is a low cost, wearable system that learns each worker's own normal body response, warns them early when their strain is rising, explains why it raised the alert, and admits when it is unsure instead of guessing.

**Short version (about 60 words):**
Outdoor workers in India face rising heat strain that they often notice too late. Heat advisories cover whole districts, WBGT meters measure only the environment, and smartwatches compare everyone to a population average. There is no low cost wearable that learns an individual's own baseline, warns early, explains each alert and admits when it is unsure.

### 07 Nov 2026, 19:28 to 19:45 IST: Submission rules received and abstract built
**Organiser's submission rules (from submission_process.docx):**
- **Abstract format:** Times New Roman. 11 pt body, 14 pt section titles, 24 pt project title. Under 2 pages.
- **Abstract must cover:**
  - Title
  - Problem with pain points and statistics
  - Problem validation
  - Existing solutions and their limitations
  - Solution and uniqueness
  - Technical description and feasibility
  - Prototype images, algorithms, flowcharts or graphs
- **Video:** 1 minute maximum. Must cover team intro, problem and motivation, solution and implementation plan, top 3 novel features, and impact. Upload to YouTube (unlisted is fine) and paste the link in the portal.

**User update:** the v1 prototype exists **on perfboard only**. The abstract says this plainly, and names a custom PCB in a wrist enclosure as the next build.

**Built:** `HeatGuard_AVISHKAAR_S4_Abstract.docx`, exactly 2 pages, all 7 sections, saved in the ML PBL folder.
- **Figure 1:** a new pipeline flowchart.
- **Figure 2:** a new bar chart of accuracy at 80% coverage for all 9 model variants. Data comes from `sweep_s2_merged/sweep_folds.csv` (864 folds). Full model 92.0 vs KAN-GRU control 90.0.
- **Verified statistics used:**
  - NCDC 2024: 48,156 suspected heatstroke cases and 161 confirmed deaths (ThePrint)
  - Surveillance captures only a fraction of cases (PTI / The Week, Jul 2025)
  - ILO 2019: India to lose 5.8% of working hours by 2030, about 34 million full-time jobs
  - Sri Ramachandra Tamil Nadu study: 1,560 workers across 11 districts, 1.4 fold higher productivity-loss risk (The Logical Indian), about 15% lost wages (South First, Jun 2026)
  - Ministry of Labour 2026 advisory on heat monitoring (The Logical Indian)
- **Dropped:** the "88 percent" figure from the Viksit Bharat proposal, because no source could be found.
- **Not used:** `_report_tmp/image4.jpeg` is a Daily Mail graphic (copyrighted).
- **Checks done:** no em dashes, en dashes or semicolons. docx metadata is empty apart from dates.
- **PDF caveat:** the LibreOffice PDF substitutes Liberation Serif for Times New Roman. **Export the final PDF from MS Word** so the real font is embedded.
- **Still to fill in:** full surnames for Darius and Kishore (only first names given). A prototype photo would strengthen the "prototype images" section. There is about 10% free space on page 2, or a figure can be shrunk to fit one.

**1-minute video script (about 140 words):**
| Time | On screen | Voiceover |
|---|---|---|
| 0 to 7 s | All 4 on camera, name captions | "Hi, we're Team HeatGuard from Chennai Institute of Technology. I'm Monish, and this is Rayhan, Darius and Kishore." |
| 7 to 18 s | Workers in heat, stat on screen | "Every summer, millions of outdoor workers in India keep working through 40 degree heat. In 2024, India recorded over 48,000 suspected heatstroke cases. Heat strain builds quietly, and the worker is usually the last to notice." |
| 18 to 32 s | Perfboard prototype close-up, live dashboard | "HeatGuard is a wrist band that learns your body. 5 sensors on an ESP32 read heart rate, sweat, skin and air temperature, and motion. Our first prototype is working on perfboard. Next, we move it onto a custom PCB and run a supervised pilot." |
| 32 to 50 s | 3 feature cards, buzz demo | "3 things make it different. 1, 5 minutes at rest and it learns your own normal. 2, when it isn't sure, it says unsure instead of guessing. 3, every alert tells you why." |
| 50 to 60 s | Team + logo | "Fewer heatstrokes, fewer lost wages, and a band workers actually trust. HeatGuard. Know your limit before the heat does." |

**Footage to shoot:** 4 short team clips, perfboard close-up, wrist-on demo with vibration, a dashboard or inference-console screen recording, and a b-roll heat clip (own footage or royalty-free).

### 07 Nov 2026, 19:36 IST: Claude to make the video
- User asked Claude to create the 1-minute video and will share each member's photo one by one.
- **Voice:** edge-tts (used for the earlier ads) is blocked from both the workspace and the laptop VM. Using **Kokoro TTS** instead (open model, downloaded from GitHub, British male voice `bm_george`, speed 1.05).
- **Voiceover generated:** s1 6.6 s, s2 16.3 s, s3 15.5 s, s4 11.4 s, s5 8.1 s, total 57.8 s. The video lands at about 59.5 s.
- **Final VO script (TTS spelling):**
  - **s1:** "Meet Team Heat Guard, from Chennai Institute of Technology. Monish, Rayhan, Darius, and Kishore."
  - **s2:** "Every summer, millions of outdoor workers in India keep working through forty degree heat. In twenty twenty four, India recorded over forty eight thousand suspected heatstroke cases. Heat strain builds quietly, and the worker is usually the last to notice."
  - **s3:** "Heat Guard is a wrist band that learns your body. Five sensors on an E S P thirty two read heart rate, sweat, temperature and motion. Our first prototype already works on perfboard. Next comes a custom P C B, and a supervised pilot."
  - **s4:** "Three things make it different. One. Five minutes at rest, and it learns your own normal. Two. When it isn't sure, it says unsure, instead of guessing. Three. Every alert tells you why."
  - **s5:** "Fewer heatstrokes, fewer lost wages, and a band that workers actually trust. Heat Guard. Know your limit, before the heat does."
- **Waiting on:** 4 member photos (Monish, Rayhan, Darius, Kishore), perfboard prototype photo(s), and full names for the captions.
- **19:50:** Received Rayhan Hameed's photo (400x400, white background). Saved in the workspace as `vid/photos/rayhan.png`.
- **19:50:** Received Kishore V S's photo (outdoor, tree background). Saved as `vid/photos/kishore.png`. Full name for the abstract: **Kishore V S**.
- **19:50:** Received Monish S's photo (team lead, blazer, outdoor). Saved as `vid/photos/monish.png`. Still waiting on Darius (photo and full name) and the perfboard photo(s).

### 07 Nov 2026, 19:50 to 20:15 IST: All photos in, abstract corrected, video v1 rendered
- Photos received for all 4 members: Monish S (Team Lead), Rayhan Hameed, Darius A, Kishore V S.
- Prototype photos came from `HEATHALO_IVP_Voucher_A_v2_1.pptx`, slide 10. They are small (about 257x211 px).
- **Name decision:** user chose to keep **HeatGuard** for AVISHKAAR, not HeatHalo.
- **Abstract corrected to match the real v1 build** (per the deck):
  - Sensors are ESP32-S3, MAX30102, MLX90614 (IR skin temperature), BME688 (air temperature and humidity), Grove GSR and OLED. There is no accelerometer yet, so it is now listed as v2.
  - Alert is a long double pulse. Unsure is 3 short pulses.
  - Added Figure 3 (prototype photos). Team line now reads "Monish S (Team Lead), Rayhan Hameed, Darius A, Kishore V S".
  - Still exactly 2 pages.
- **Video `HeatGuard_AVISHKAAR_Pitch.mp4`:** 59.4 s, 1920x1080, 30 fps, H.264 + AAC. Kokoro `bm_george` voice at 1.1x with a forced rhotic "Guard" (/ɡˈɑːɹd/), so it no longer sounds like "god". Soft synthesised pad music, ducked under the voice. Metadata stripped.
  - **Scene 1 (team):** 4 circular photos with names, Monish tagged Team Lead.
  - **Scene 2 (problem):** 40 °C+ with thermometer, then a 48,156 counter (NCDC 2024 via ThePrint), then a rising strain curve marked "they notice here".
  - **Scene 3 (solution):** sensor map around the ESP32-S3, then the perfboard prototype photos, then the roadmap (v1 done, v2 custom PCB, pilot).
  - **Scene 4 (features):** 3 cards (learns your normal, says unsure, explains every alert), timed to the voice.
  - **Scene 5 (impact):** fewer heatstrokes, fewer lost wages, a band workers trust, then the end card "Know your limit before the heat does."
- Source files are in the workspace: `vid/render.py`, `vid/vo2.py`, `vid/audio.py`.

### 07 Nov 2026, 20:16 IST: Voice change request
- User wants an **Indian accent**, specifically a **Tamil man speaking English**.
- The offline voice model has only 2 Indian male voices (`hm_omega`, `hm_psi`), and they sound North Indian. No Tamil English voice is available offline, and online voice services are blocked.
- Sent 2 samples (`acc_hm_omega.mp3`, `acc_hm_psi.mp3`).
- Recommended instead: a team member records the voiceover on a phone. That gives a genuine Tamil English voice, and judges respond well to the team's own voice. Claude would clean the audio and re-time the scenes to the recording.
- **Waiting on:** the user's choice.
- **20:20:** Tried AI4Bharat Indic-TTS (Indian English FastPitch model from GitHub, 1.5 GB). The download worked, but the safety check blocked loading the downloaded model file (an untrusted pickle). Abandoned.
- **20:21:** User suggested **ElevenLabs**. It can't be reached from this workspace, and there is no account or API key here. Plan:
  1. The user generates the 5 voice clips on elevenlabs.io (free tier). Pick a male Indian English voice from the Voice Library (search "Tamil" or "South Indian" accent).
  2. Download them as MP3 and drop them in `ML PBL\AVISHKAAR`.
  3. Claude re-times the scenes to the clips and re-renders.
  - Free tier is non-commercial and needs attribution, so credit ElevenLabs in the YouTube description.
- **20:24:** The user signed in to ElevenLabs in the built-in browser (free tier, 10,000 credits). Claude searched the Voice Library for "tamil" and shortlisted 2 male voices:
  - **Modern Karikalan - Tamil, Dynamic:** native Tamil and Tanglish, early 30s, handles English code-switching.
  - **Pravoh - Chennai tamil:** backup.
- Generated **part 1** with Karikalan (2 takes, Generation 1 and 2). **Waiting on:** the user to listen and approve the voice, plus permission to download the clips.

- **20:28 to 20:45:** User said "ok" to Karikalan and to downloading. User then asked for the voice to speak **as Monish S in the first person**, so part 1 became: "Hi, I'm Monish S, team lead of Team HeatGuard, from Chennai Institute of Technology. With me are Rayhan, Darius, and Kishore."
- All 5 parts were generated with the ElevenLabs Karikalan voice (v4 model, about 900 credits used) and downloaded to `C:\Users\rayha\Downloads`. The user connected that folder.
- **File mapping (generation timestamp to part):** 15_02_51 = part 1 (Monish), 14_59_22 = part 2, 15_05_37 = part 3, 15_01_27 = part 4, 15_02_09 = part 5. The 14_56_07 file is the old part 1 and is unused.
- **Raw length was 63.3 s.** Fixed by trimming silences and capping pauses at 0.34 s (gets it to 61.5 s), then speeding up 1.068x with pitch preserved. Sync points were set by hand from the pause map.
- **Video v2 rendered:** `HeatGuard_AVISHKAAR_Pitch.mp4`, **58.6 s**, Tamil English male voice, Monish first-person intro. Monish's photo appears first, then the others as their names are spoken. The Kokoro v1 audio is backed up as `vo_*_kokoro.wav`.
- **To do:** add "Voiceover generated with ElevenLabs" to the YouTube description (free-tier attribution).

- **20:44:** Made a YouTube thumbnail, `HeatGuard_AVISHKAAR_Thumbnail.jpg` (1280x720, 159 KB, same style as the video). It shows the HeatGuard title, the tagline "A wrist band that warns before heat strain hits.", the 4 team photos, the perfboard photo and a "Working prototype" badge.

---

## 4. Decisions made
- 07 Nov: Enter **HeatGuard** under the **Medical and Health** theme
- 07 Nov: Team is **Monish (lead)**, Rayhan, Darius and Kishore
- 07 Nov: Hardware is built, so the pitch can show a working prototype
- 07 Nov: Problem statement drafted for the registration form (see section 3)
- 07 Nov: Prototype is v1 on perfboard. The abstract and video say so honestly.
- 07 Nov: Abstract v1 built (2 pages, Times New Roman). Video script v1 written.
- 07 Nov: Video voice is ElevenLabs "Modern Karikalan - Tamil, Dynamic", speaking as Monish S

## 5. Next steps
- Register team on Unstop tonight (before about 11:59 PM IST): Monish (lead) creates the team, invites Rayhan, Darius and Kishore, and all 3 must accept
- Collect hardware footage: band on the wrist, the buzz alert, the dashboard reacting live (10 to 20 s of clips)
- Find the abstract word limit and format on the Unstop page after registering
- Team to review the abstract and export the PDF from MS Word (so real Times New Roman is embedded)
- Team to watch the video and request any changes (voice, wording, order)
- Optional: higher-resolution originals of the prototype photos would make scene 3 and Figure 3 sharper
- Upload the video to YouTube as Unlisted and test the link in a private window
- 14 to 19 Nov: upload the abstract PDF and the unlisted YouTube link
