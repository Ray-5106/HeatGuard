# CPDM-HopKAN V3 — file index (what is what)

## Run these
- `cpdm_hopkan_v3.py` — the experiment engine (KAN + dual Hopfield memory + gate + update + abstention).
- `cpdm_hopkan_v3.ipynb` — Colab version.
- `analyze_v3_results.py` — CSVs -> paper figures + RESULTS_NARRATIVE.md.
- `verify_feature_groups.py` — checks sensor-group columns for the dropout test.
- `build_features_and_sequences.py` — raw Empatica-E4/WESAD -> 25 features -> len6 npz (2nd dataset).
- `run_all.ps1` / `run_all.sh` — one-shot pipelines. `requirements.txt` — deps.

## Read these (plan + paper + patent)
- `MORNING_RUNBOOK.md` — START HERE: copy-paste morning steps.
- `HOPKAN_V3_HOPFIELD_REDESIGN.md` — predeclared plan (what we prove).
- `PAPER_DRAFT.md` + `RELATED_WORK_V3.md` + `references.bib` — the manuscript.
- `INVENTION_DISCLOSURE.md` + `PRIOR_ART_SCAN.md` — the patent track.
- `HEAT_DATASET_SCOUTING.md` — public heat data + next dataset.
- `HARDWARE_PLAN.md` + `heatguard_firmware_esp32.ino` + `IRB_PILOT_PROTOCOL_DRAFT.md` — hardware track.
- `CPDM_V3_README.md` — engine reference. `CODEX_HANDOFF.md` — running log.

## Do-not-touch (frozen evidence)
- `WESAD_RESULTS/`, V1/V2 result CSVs, `INVENTION_AND_PAPER_STRATEGY.md`, `HOPKAN_V2_MASTER_PLAN.md`.
