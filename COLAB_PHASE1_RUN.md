# PHASE 1 — Colab run sheet (spec v3)

**Run these in order. Total ≈ 3–3.5 h on a T4.** Hand back each output folder as a zip.
Spec: `PREDECLARED_ENSEMBLE_PERSONALIZATION.md` (FROZEN — do not edit it while running).

## Upload to the Colab session
```
cpdm_hopkan_v3.py
epoch_sweep.py                      <-- the PATCHED version (has --ensemble etc.)
zenodo_v2_causal_sequences_len6.npz
```
Sanity check before starting — this must print all four new flags:
```
!python epoch_sweep.py --help | grep -E "ensemble|mc_dropout|shuffle_personal|zero_personal|seed_scheme"
```

---

## ⚠️ Read this before running: why there is a new step 1.0

Phase 0.3 found that the original per-fold seed used `hash()`, which Python salts per process, so
`sweep_s2_merged` (seeds 0–3) **cannot be bit-reproduced** and its exact weight inits are gone
(spec §7a amendment A1). The runner now seeds with SHA-256 (`--seed_scheme stable`, the default).

**Step 1.0 re-runs seeds 0–3 for A1 + B6 under the stable scheme.** ~25 min, and it buys a lot:
- every Phase-1 comparison (HP1, HP2, HP3) is then **within one seeding scheme**, no confound;
- the HP4 primary analysis can use a clean **all-stable seeds 0–9** set instead of mixing schemes;
- `sweep_s2_merged` is retained unchanged as the published record.

Do not skip it. If 1.0's seeds 0–3 numbers differ noticeably from `sweep_s2_merged`, that is
ordinary seed-draw variation and is itself worth reporting — **tell Claude the numbers before
drawing any conclusion.**

---

## 1.0 Baseline refresh, stable seeding ⏱ ~25 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./base_s0to3_stable --epochs 5 --seeds 0 1 2 3 \
    --rows A1_KANGRU B6_full --save_preds
```
→ hand back **`base_s0to3_stable/`** (arms E0 and E3).

## 1.1 Seed extension 4 → 9 (HP4) ⏱ ~35 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./sweep_s2_seeds4to9 --epochs 5 --seeds 4 5 6 7 8 9 \
    --rows A1_KANGRU B6_full --save_preds
```
→ hand back **`sweep_s2_seeds4to9/`**.
**Acceptance (HP4):** merged over seeds 0–9 (n = 240), B6 − A1 on `cov_acc80` positive, p < 0.05.

## 1.2b Deep ensemble M = 4 (HP1, arms E1 + E4) ⏱ ~75 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./ens_e5 --epochs 5 --seeds 0 1 2 3 \
    --rows A1_KANGRU B6_full --ensemble 4 --save_preds
```
→ hand back **`ens_e5/`**.

## 1.2c MC-dropout T = 16 (arm E2) ⏱ ~25 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./mcdrop_e5 --epochs 5 --seeds 0 1 2 3 \
    --rows A1_KANGRU --mc_dropout 16 --save_preds
```
→ hand back **`mcdrop_e5/`**. Emits **two** arms: `A1_KANGRU__mcdrop16` and the required
companion `A1_KANGRU__drop_single` (dropout-off single pass, spec §2a).

> **`--ensemble` and `--mc_dropout` must NOT be combined.** They are different arms and the runner
> now refuses the combination — MC-dropout samples one model T times, so combining them would train
> 4 members and silently sample only the first. The §3A plan's single combined command was wrong;
> this sheet supersedes it.

## 1.3a Personalization placebo — P-shuf (HP2, the important one) ⏱ ~20 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./placebo_e5 --epochs 5 --seeds 0 1 2 3 \
    --rows B6_full --shuffle_personal --save_preds
```
→ hand back **`placebo_e5/`** (includes `derangement.json` — needed for the audit trail).

## 1.3b Memory-presence control — P-zero (HP3) ⏱ ~20 min
```
!python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz \
    --out ./zeromem_e5 --epochs 5 --seeds 0 1 2 3 \
    --rows B6_full --zero_personal --save_preds
```
→ hand back **`zeromem_e5/`**.

---

## Zip everything back
```
!zip -r phase1_outputs.zip base_s0to3_stable sweep_s2_seeds4to9 ens_e5 mcdrop_e5 \
    placebo_e5 zeromem_e5
```

## What to watch for while it runs
- **`--ensemble 4` is ~4× the wall-clock of a normal run.** If Colab is likely to time out, run 1.2b
  as two commands (`--rows A1_KANGRU` then `--rows B6_full`) and hand back both folders.
- Each folder's `manifest.json` records `seed_scheme`, `PYTHONHASHSEED`, and the arm config. **Do
  not delete it** — it is the provenance record for the run.
- If any run crashes partway, hand back what completed plus the traceback. Do **not** silently
  re-run with different settings.

## Hard rules (spec §7)
- No threshold is relaxed after seeing data.
- **No seeds beyond 0–9**, whatever the p-value does.
- No arm is dropped for being unflattering — specifically not `ens_e5`, `mcdrop_e5`, or
  `placebo_e5`.
- If **HP2 fails** (B6 ≈ P-shuf), that is a major negative result about the inventive core. Flag it
  immediately; it changes the patent claims and the method name, and it gets reported in the
  abstract.
