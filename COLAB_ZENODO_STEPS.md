# Zenodo heat/exercise dataset (13993658) — Colab, from scratch

Last updated: 2026-07-12. Goal: give the Hopfield memory a FAIR test on a heterogeneous, strain-gradient
dataset (36 subj, Empatica E4, STRESS/AEROBIC/ANAEROBIC) — same sensors as WESAD so our 25-feature pipeline
transfers. This is also the heat-relevant workstream.

Dataset facts (verified from the Zenodo record):
- Categories: `STRESS/`, `AEROBIC/`, `ANAEROBIC/`; each has per-subject subfolders.
- Subjects: `Sxx` (protocol v1) and `fxx` (protocol v2) — DIFFERENT timings, so we segment by tags, not fixed times.
- Per subject: raw E4 CSVs `BVP.csv`(64Hz) `EDA.csv`(4Hz) `TEMP.csv`(4Hz) `ACC.csv`(32Hz, 1/64 g, xyz) `HR.csv` `IBI.csv` `tags.csv`.
  CSV format: row0 = start time (UTC), row1 = sample rate (Hz), then samples. (== our build_features read_e4_csv.)
- `tags.csv` = button-press event marks that delimit protocol blocks (baseline / task / rest). Use these for labels.
- `data_contraints.txt` lists invalid/split subjects to exclude (e.g. stress S02 dup, f07 invalid, f14 split;
  aerobic S03/S07 incomplete, S11 split, S12 none; anaerobic S06 incomplete, S16 split).
- Ships as `Wearable_Dataset.rar` (47.5 MB) + subject_info.csv + Stress_Level_v*.csv + a demo notebook.

Label plan (baseline=1 vs elevated=2, mirroring WESAD) — FINALIZED AFTER INSPECTION:
- Exercise sessions (AEROBIC/ANAEROBIC) are the heat-relevant ones: initial warm-up/baseline block = 1,
  exercise blocks = 2, using tags.csv boundaries. STRESS session optional as an extra transfer condition.

===============================================================================
## PHASE 1 — download, extract, INSPECT (do this, then paste output back)
Set Runtime -> T4 GPU first (not strictly needed for Phase 1 but we'll continue into the run).

### Cell Z1 — download + extract
```python
%cd /content
!mkdir -p zenodo
!cd zenodo && wget -q "https://zenodo.org/records/13993658/files/Wearable_Dataset.rar?download=1" -O Wearable_Dataset.rar \
  && wget -q "https://zenodo.org/records/13993658/files/data_contraints.txt?download=1" -O data_contraints.txt \
  && wget -q "https://zenodo.org/records/13993658/files/subject_info.csv?download=1" -O subject_info.csv
!apt-get -qq install -y unrar >/dev/null 2>&1; echo "unrar ready"
!cd zenodo && (unrar x -o+ Wearable_Dataset.rar >/dev/null 2>&1 && echo "EXTRACT OK (unrar)" \
  || (pip -q install patool && python -c "import patoolib; patoolib.extract_archive('Wearable_Dataset.rar', outdir='.')" && echo "EXTRACT OK (patool)"))
!du -sh /content/zenodo
```

### Cell Z2 — show structure + constraints
```python
!echo "=== dirs (depth<=2) ==="; find /content/zenodo -maxdepth 2 -type d | sort
!echo; echo "=== sample files (depth<=3) ==="; find /content/zenodo -maxdepth 3 -type f | sort | head -60
!echo; echo "=== data_contraints.txt ==="; find /content/zenodo -name 'data_contraints.txt' -exec cat {} \;
```

### Cell Z3 — inspect ONE aerobic subject (format + durations + tags)
```python
import glob, os, pandas as pd
cands = sorted(os.path.dirname(p) for p in glob.glob("/content/zenodo/**/BVP.csv", recursive=True))
print("subject folders with BVP.csv:", len(cands))
aero = [c for c in cands if "aer" in c.lower() and "anaer" not in c.lower()]
pick = (aero or cands)[0]
print("inspecting:", pick, "\nfiles:", sorted(os.listdir(pick)))
for f in ["BVP.csv","EDA.csv","TEMP.csv","ACC.csv","HR.csv","tags.csv"]:
    p = os.path.join(pick, f)
    if not os.path.exists(p): print(f"\n{f} MISSING"); continue
    head = pd.read_csv(p, header=None, nrows=4)
    n = sum(1 for _ in open(p))
    print(f"\n--- {f}  (rows={n}) ---")
    print(head.to_string(index=False, header=False))
tp = os.path.join(pick, "tags.csv")
if os.path.exists(tp):
    print("\n=== tags.csv (full) ===\n" + open(tp).read())
```

👉 **Paste back: Z2 output (dir tree + constraints) and Z3 output (one aerobic subject's CSV headers + full
tags.csv).** With that I'll write the correct tags-based baseline-vs-exercise loader (reusing
build_features_and_sequences.py's E4 reader) — Phase 2.

===============================================================================
## PHASE 2 — (written after inspection) features -> causal npz -> run
Will adapt build_features_and_sequences.py: tags-based `session_label`, exclude the flagged subjects, extract
the same 25 features + len-6 sequences, then:
  - LOSO within this dataset (same 9-model grid + C1–C6),
  - WESAD -> exercise TRANSFER (train on WESAD npz, test here) = the distribution-shift test where the
    Hopfield memory should finally earn its keep.
