#!/usr/bin/env bash
# CPDM-HopKAN v3 — one-shot runner (Linux/Colab). Edit NPZ if needed.
set -e
NPZ="${1:-wesad_v2_causal_sequences_len6.npz}"
python cpdm_hopkan_v3.py --smoke --out ./smoke_out
python cpdm_hopkan_v3.py --npz "$NPZ" --out ./cpdm_v3_out --seeds 0 1 2 3 4 --epochs 60
python verify_feature_groups.py --features wesad_v2_wrist_features.csv || true
python analyze_v3_results.py --dir ./cpdm_v3_out --out ./cpdm_v3_figs
echo "Done. See ./cpdm_v3_out and ./cpdm_v3_figs"
