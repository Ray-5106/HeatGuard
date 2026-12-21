# HeatGuard — CPDM-HopKAN heat-strain early warning

> **CONFIDENTIAL — patent filing in progress.** This repository is private. Do not make it public, fork it publicly, or share its contents until the patent application has been filed.

HeatGuard is a wearable early-warning system for heat strain. An ESP32 wrist/finger device reads skin temperature (TMP117), galvanic skin response (GSR), and motion (MPU-6050), then a calibrated, abstention-aware HopKAN model (Hopfield memory + Kolmogorov–Arnold network) predicts risk before it becomes dangerous.

**Team:** Rayhan Hameed (@Ray-5106) · Monish S (@monishsact2024-glitch)
ML Project-Based Learning (PBL), Chennai Institute of Technology.

![Prototype](hardware/photos/prototype_side_gsr_oled.jpeg)

## Repository layout

| Path | What it holds |
|---|---|
| `cpdm_hopkan_v3.py`, `cpdm_hopkan_v3.ipynb` | Main CPDM-HopKAN v3 training and evaluation engine |
| `HeatGuard_hopkan.py`, `HeatGuard_pipeline.py`, `HeatGuard_*ablation.py`, `HeatGuard_faithfulness.py` | Earlier (v1/v2) pipeline, ablations and faithfulness tests |
| `build_features_and_sequences.py`, `build_zenodo_features.py`, `rebuild_wesad_npz.py` | Feature extraction and sequence building |
| `epoch_sweep.py`, `cpdm_transfer.py`, `transfer_calibrate.py`, `fit_temperature.py`, `gate_v3.py`, `merge_zenodo_seeds.py`, `analyze_v3_results.py` | Sweeps, cross-dataset transfer, calibration, gating and analysis |
| `*_features.csv`, `*_causal_sequences_len6.npz` | Processed WESAD and Zenodo feature sets |
| `zenodo_v3_*`, `sweep_*`, `wesad_e5`, `faith_e5`, `transfer_*`, `WESAD_RESULTS` | Experiment outputs (folds, summaries, predictions) |
| `cpdm_v3_figs`, `figs_e5`, `zenodo_v3_figs` | Result figures |
| `hardware/`, `heatguard_firmware_esp32.ino` | ESP32 firmware, wiring guide, bill of materials, bench-test protocol, prototype photos |
| `HeatGuard_Demo_Console.html`, `HeatGuard_Inference_Console.html` | Browser demo and inference consoles |
| `HeatGuard_Project_Report_FINAL.pdf`, `PAPER_DRAFT.md`, `CPDM_HopKAN_Paper_Draft_v0.6.docx` | Project report and paper draft |
| `*.md` (plans, predeclared protocols, progress logs) | Design notes and the running project log |

## Quick start

```bash
pip install -r requirements.txt
python cpdm_hopkan_v3.py --help
```

See `CPDM_V3_README.md` and `MORNING_RUNBOOK.md` for full run instructions, and `MASTER_INDEX.md` for a map of every document.

## Data

Raw WESAD and Zenodo datasets are not included; get them from their original sources under their own licences. Only derived features and model outputs are stored here.
