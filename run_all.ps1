# CPDM-HopKAN v3 — one-shot runner (Windows PowerShell). Edit $NPZ if needed.
$NPZ = "wesad_v2_causal_sequences_len6.npz"
python cpdm_hopkan_v3.py --smoke --out .\smoke_out
python cpdm_hopkan_v3.py --npz $NPZ --out .\cpdm_v3_out --seeds 0 1 2 3 4 --epochs 60
python verify_feature_groups.py --features wesad_v2_wrist_features.csv
python analyze_v3_results.py --dir .\cpdm_v3_out --out .\cpdm_v3_figs
Write-Host "Done. See .\cpdm_v3_out and .\cpdm_v3_figs"
