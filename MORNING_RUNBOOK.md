# ☀️ MORNING RUNBOOK — do these in order. Everything is copy-paste.

Last updated: 2026-07-12 (overnight build). Your job in the morning is to RUN things; all the code,
docs, and analysis are already written and smoke-tested. Paste blocks top to bottom.

Project folder (V2, the active one): `C:\Users\rayha\OneDrive\Desktop\ML PBL V2`
The engine also lives in the V1 folder (`...\Documents\Claude\Projects\ML PBL`) — use whichever.

--------------------------------------------------------------------------------
## PART 0 — what got built overnight (no action, just orientation)
- `cpdm_hopkan_v3.py` .......... the V3 experiment engine (KAN + dual Hopfield memory + gate +
  trusted update + uncertainty). Smoke-tested end-to-end. **This is what you run.**
- `cpdm_hopkan_v3.ipynb` ....... Colab version (same code).
- `analyze_v3_results.py` ...... turns the run's CSVs into paper figures + RESULTS_NARRATIVE.md.
- `verify_feature_groups.py` ... checks the sensor-group columns for the dropout test.
- `HOPKAN_V3_HOPFIELD_REDESIGN.md` predeclared plan (what we're proving).
- `PAPER_DRAFT.md` ............. manuscript scaffold, wired to the result files.
- `INVENTION_DISCLOSURE.md` .... patent disclosure draft for the IP office.
- `PRIOR_ART_SCAN.md` .......... novelty + prior art (incl. the name-collision finding).
- `HEAT_DATASET_SCOUTING.md` ... the public heat-relevant datasets + next dataset to run.
- `HARDWARE_PLAN.md` + `heatguard_firmware_esp32.ino` .. the wearable + firmware skeleton.
- `CPDM_V3_README.md` .......... reference for the engine.

--------------------------------------------------------------------------------
## PART 1 — RTX 4050 run (recommended). Open PowerShell in the project folder.

# 1a. one-time environment (CUDA build of torch for your GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scikit-learn scipy matplotlib

# 1b. put the data file next to the script:
#     wesad_v2_causal_sequences_len6.npz   (the causal-sequence file you already have)
#     If you also have wesad_v2_wrist_features.csv and the manifest, copy them here too.

# 1c. SMOKE TEST first (no data needed; ~1 min). Confirms your torch/CUDA works.
python cpdm_hopkan_v3.py --smoke --out .\smoke_out
#   -> first log line should say [device=cuda]. If it says cpu, CUDA torch isn't installed.

# 1d. THE REAL RUN — full predeclared grid, 9 models x 5 seeds x 15 subjects.
python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out .\cpdm_v3_out --seeds 0 1 2 3 4 --epochs 60
#   Expect ~30-90 min on an RTX 4050. Writes 5 files into .\cpdm_v3_out\

# (Optional) faster first look — key rows, 3 seeds:
python cpdm_hopkan_v3.py --npz wesad_v2_causal_sequences_len6.npz --out .\cpdm_v3_quick --seeds 0 1 2 --epochs 40 --rows A1_KANGRU B1_globalonly B2_personalonly B4_dual_gated B6_full

--------------------------------------------------------------------------------
## PART 2 — turn the run into paper figures + narrative
python verify_feature_groups.py --features wesad_v2_wrist_features.csv
#   (or: python verify_feature_groups.py --manifest wesad_v2_feature_manifest.csv)
#   Confirms the sensor-dropout column slices. If it says NOT CONTIGUOUS, tell me.

python analyze_v3_results.py --dir .\cpdm_v3_out --out .\cpdm_v3_figs
#   Writes fig_*.png + RESULTS_NARRATIVE.md into .\cpdm_v3_figs\

--------------------------------------------------------------------------------
## PART 3 — Colab alternative (if you'd rather use Colab GPU)
Open `cpdm_hopkan_v3.ipynb`, set Runtime -> GPU, run all cells, upload the npz when asked,
download the 5 output CSVs at the end.

--------------------------------------------------------------------------------
## PART 4 — (bonus, high value) second public dataset for heat relevance
This adds a real exercise/strain dataset (Empatica E4 = same sensors as WESAD). In a Colab cell:

!pip -q install zenodo_get neurokit2
!zenodo_get 13993658            # "Wearable Device Dataset from Induced Stress and Structured Exercise"
!ls -R . | head -50
# Then reuse your existing V2 NeuroKit2 feature-extraction + causal-sequence cells on this data
# (same 25 features, len-6 sequences) to make wesad_v2-style .npz, and run cpdm_hopkan_v3.py on it.
# Goal: LOSO within this set + WESAD->exercise transfer. See HEAT_DATASET_SCOUTING.md.

--------------------------------------------------------------------------------
## PART 5 — decisions only YOU can make (5 minutes, do these too)
1. **Rename the system.** "HeatGuard" is already a published 2026 paper (see PRIOR_ART_SCAN.md).
   Keep the method name CPDM-HopKAN; pick a new system name and tell me. (Search it first.)
2. **Send `INVENTION_DISCLOSURE.md` + `PRIOR_ART_SCAN.md` to your university IP office** and ask
   about provisional-patent timing BEFORE any public preprint/poster. Do not post publicly yet.
3. If you can, get the full text of the 2023 J Appl Physiol EHS anomaly-detection paper (the closest
   prior art) so I can write the exact comparison paragraph.

--------------------------------------------------------------------------------
## PART 6 — paste back to me (this is all I need to keep going)
- `cpdm_v3_out\cpdm_v3_summary.csv`  and  `cpdm_v3_out\cpdm_v3_paired.csv`  (paste contents)
- the output of `verify_feature_groups.py`
- your chosen new system name
Then I will: fill the paper's Results tables, generate the final figures narrative, decide (with
you) whether the Hopfield memory earned its place or we redesign it, and draft the next experiment.

If a command errors, paste the full error and I'll fix it. Nothing here is destructive.
