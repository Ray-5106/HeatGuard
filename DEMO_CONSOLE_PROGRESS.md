# HeatGuard demo console: progress log

Last updated: 25 Sep 2026, night before the final PBL review.

## Update, 25 Sep 22:30
Redesigned to look like a real product: light clinical app, sidebar of wearers (Priya S. = case A, Karthik R. = case B, Divya M. = case C, "Band on the desk" = OLED manual entry), dark bedside-monitor panel with big coloured vitals, Decision card, "Why it decided this" card, "Inside the model" pipeline row, Session timeline. Same engine and outcomes as before. Old dark version replaced in place.

## Goal
A PC-side screen to show the ML model working during the review, next to the ESP32 band (sensors -> OLED, handled by the hardware teammate). No claim that the model is quantized or running on the ESP32.

## What was built
- `HeatGuard_Demo_Console.html` (in this folder; also published as a Claude artifact "HeatGuard Inference Console").
- Opens in any browser, works offline (fonts fall back to system fonts without internet).
- Four inputs:
  - Test case A, seated at rest -> NORMAL for all 12 windows (p about 0.17, c about 0.98).
  - Test case B, outdoor labour with rising heat -> NORMAL for the first 3 windows, then ALERT (p climbs to 1.00).
  - Test case C, EDA electrode lifts off at 1:10 -> NORMAL, then UNSURE once contact is lost (c drops to about 0.43, below tau 0.55).
  - Band readout: type the values shown on the OLED (HR, SpO2, skin temp, air temp, EDA, motion, contact) and press Score readings.
- Screen sections: wrist signal traces, model pipeline (6x25 feature heatmap, KAN edge curves, GRU cells, global 64-slot and personal 30-slot Hopfield memories with energies, gate), decision ring with p, confidence vs tau, haptic pattern, top-5 feature attributions, and a session timeline.
- Keyboard: 1/2/3/4 pick the input, Space runs or pauses, R resets.

## How the scoring works (for questions)
Runs in the browser on the PC. It follows the HopKAN inference path: 25 features per window, z-scores vs population and vs the wearer's baseline, KAN edge function phi(z) = SiLU + spline bump, Modern Hopfield retrieval (beta 4, softmax attention, energy E, mismatch m) over 64 global and 30 personal slots, gate g, risk p, confidence c, abstain if c < 0.55. The parameters are demonstration values, not the trained Colab weights. The page's footer says this. Trained-model results stay on the results slide.

## Suggested demo script (about 2 minutes)
1. Hardware teammate shows the band booting and live values on the OLED.
2. Switch to "Band readout", type the OLED values of the volunteer, Score readings -> NORMAL.
3. "Everyone here is healthy, so we prepared three test cases": run A, then B (watch ALERT appear), then C (UNSURE when EDA contact is lost; ties to slide 13, step 4).
4. Point to the memory grids: strain slots light up in B; personal memory built at onboarding.

## Next steps / ideas
- Optional: serial bridge (Web Serial or host_logger.py) to feed live band values once calibration exists.
- Optional: load real trained weights exported from Colab.

## Update, 25 Sep 22:40: product film
- `HeatGuard_Product_Film.mp4`: 71 s, 1080p, 30 fps, silent. Built in code (HTML animation rendered frame by frame), same look as the console.
- Scenes: hook (heat strain rises silently) -> problem stats (40 °C, 33-69 min, ≈5 %) -> logo -> the band with 6 sensor callouts -> signals into 6x25 features -> model pipeline (KAN, GRU, memories, gate, p and c) + three questions -> three outcomes (Normal, Alert, Unsure with buzz patterns) -> results (92.0 %, +2.0 pts, faithfulness, negatives reported) -> closing quote and team.
- Source: film.html (open in a browser to see it loop live).
- Higgsfield: no Higgsfield connector in the Claude directory. It can be added as a custom connector at https://mcp.higgsfield.ai (Settings -> Connectors -> Add custom connector). New accounts get free credits. Plan: use it for 2-3 short cinematic B-roll shots (outdoor worker in heat wearing the band) to cut in before the animated film.

## Update, 25 Sep 23:05: film with voiceover
- `HeatGuard_Product_Film_VO.mp4`: 89 s, 1080p, voiceover + soft music bed (heartbeat thumps in the intro, pad chords, music ducks under the voice).
- Voice: Microsoft neural voice "Andrew" (free, via edge-tts). Script in `HeatGuard_Voiceover_Script.txt`. Indian-English alternative voice: en-IN-PrabhatNeural.
- Scenes were stretched to fit the narration. Intro now has a procedural heat sky (sun glow, shimmer, skyline with cranes); outro has a warm glow.
- Higgsfield: connected, but the account has 0 credits (free plan). Generating clips needs credits or the 3-day $0 Plus trial (card required, auto-charges unless cancelled). Not used.
- Silent version kept: `HeatGuard_Product_Film.mp4`.

## Update, 25 Sep 23:15: product AD (replaces the explainer film)
- Reframed as an advertisement. Novelty is no longer 'uncertainty'. Selling points: learns your normal, warns early, tells you why, under ₹7,000.
- Story: Ravi, site worker in Chennai, 41 °C.
- Voice: British, mild (en-GB-RyanNeural). Script: HeatGuard_Ad_Script.txt
- Files: HeatGuard_Ad.mp4 (original music + buzz sounds), HeatGuard_Ad_VoiceOnly.mp4 (voice + no music, for adding your own music).
- Music request: EPIC: The Musical tracks + Netflix intro. Not added by Claude (copyrighted, can't be downloaded here). Option: user drops their own audio files in this folder and Claude mixes them, or adds them in Clipchamp.
- Scene timings (s):
  - 0.0-10.5  Hook: 14:00, 41 °C, Ravi feels fine
  - 10.5-21.1  Problem: strain builds quietly (33-69 min window)
  - 21.1-28.0  Reveal: Meet HeatGuard
  - 28.0-42.2  01 It learns you (5 min baseline; Arun vs Ravi at 110 bpm)
  - 42.2-56.4  02 It warns early (signals + strain chart + buzz)
  - 56.4-67.3  03 It tells you why (phone alert with reasons)
  - 67.3-79.4  Why HeatGuard (comparison table, under ₹7,000)
  - 79.4-85.6  Proof (48 people, 864 test runs, PR-AUC 0.98)
  - 85.6-95.6  Ending: 14:20 buzz, shade, 17:30 heading home
  - 95.6-103.1  End card: Know your limit before the heat does

## Update, 25 Sep 23:35: ad v2 and v3
- Voice replaced: Kokoro TTS (open model, free), British male voice "bm_george". Every line checked by speech recognition (Whisper) against the script. "HeatGuard" pronunciation forced (was heard as "Heat God"), "Ravi" set to Indian pronunciation.
- Script rewritten punchier ("But heat doesn't knock." / "Until now." / "For Arun, that's a warning. For Ravi, that's Tuesday.").
- Score composed in code: clock ticks + heartbeat in the hook, taiko ostinato in the problem, riser + silence + BOOM with brass braam on the reveal, driving drums/arpeggio through the features, stop-time on the buzz, piano ending, final BOOM on the logo.
- v2: HeatGuard_Ad_v2.mp4 (115 s).
- v3: rich colour grade per scene (crimson problem, emerald "learns you", indigo "warns early", amber "why", navy compare, magenta proof), light leaks, zoom-blur and gradient-wipe transitions with whooshes, warm flash on booms. File: HeatGuard_Ad_v3.mp4.
- Source files (container): demo/ad/ad.html, score.py, demo/kk (voice).

## Update, 26 Sep 00:15: ad v4 (current best)
- Voice rebuilt with Chatterbox TTS (open expressive model, free, runs locally), cloned from the British Kokoro voice. Whole scenes are read as one passage (no sentence-by-sentence stitching, no hard cut-offs). Pronunciation checked line by line with Whisper; "HeatGuard" end card and "Arun" regenerated until correct.
- Same v3 visuals (colours, transitions, booms) retimed to the new voice. Score regenerated to match.
- File: HeatGuard_Ad_v4.mp4 (1:44).
- Could not watch YouTube references (no video access); used standard ad-VO direction instead.

## Update, 26 Sep 08:40: ad v5 (exam day)
- User preferred the v1 voice tone (Ryan, en-GB-RyanNeural). v5 = v4 visuals + Ryan voice, read one scene at a time for flow; line sync from the voice engine's word timings.
- Pronunciation fixes: "HeatGuard" written as "Heat-Guard" (plain "Heat Guard" was heard as "He God"), "Smartwatches" as "Smart watches". End card generated together with the tagline, then split.
- Two audio versions, same video:
  - HeatGuard_Ad_v5_Trailer.mp4: trailer score (booms, drums, whooshes).
  - HeatGuard_Ad_v5_Calm.mp4: the calmer v1-style music (soft pads, heartbeat intro, buzz sounds).
