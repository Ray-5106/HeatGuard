# WESAD Results — Analysis & Verdict (source task)

_2026-07-15. Interpretation layer over `cpdm_v3_summary.csv`, `cpdm_v3_paired.csv`,
`cpdm_v3_faithfulness.csv` and `cpdm_v3_figs/`. 5 seeds × 9 models × 15 LOSO subjects._

## Verdict in one line
On WESAD the Hopfield memory does **not** beat the KAN-GRU control on any axis — **and that is the
expected, honest result**, because WESAD is saturated (ROC-AUC ≈ 0.99, clean two-class). WESAD's job
here is to prove **parity + faithful evidence + no regressions**; the memory's differentiating value
has to be demonstrated on the harder Zenodo/transfer setting, where headroom exists.

## What the numbers say
1. **The KAN encoder is the real lift on WESAD, not the memory.** A1 KAN-GRU (ROC 0.993, ECE 0.070)
   clearly beats A0 plain-GRU (0.991 / 0.097) and A2 flat-MLP (0.981 / 0.099). Swapping the encoder to
   a KAN is what moves the needle on this dataset.
2. **All memory variants sit at parity with the control** on discrimination (PR/ROC within ±0.003 of
   A1) — the memory adds **no discrimination cost**. Good: that's the claim we need, not a raw-AUC win.
3. **No significant calibration/abstention win on WESAD.** Best-calibrated is B4 dual-gated
   (ECE 0.064, Brier 0.062) and B2 personal-only (0.068), numerically edging A1 (0.070) — but the
   paired Wilcoxon vs the control is **non-significant** (B4 ECE Δ −0.006, p≈0.42). The full model B6
   is *not* better than A1 on calibration and is **marginally worse on abstention**
   (cov@80 Δ −0.009, p≈0.04).
4. **Faithfulness passes.** Gradient×input attributions beat random: deletion-AUC 0.55 vs 0.77 (lower
   is better), insertion-AUC 0.89 vs 0.77 (higher is better). The evidence trace is real even where
   the memory doesn't change the decision.

## How to read #3 (saturation, not failure)
At ROC ≈ 0.99 on a clean, balanced-ish stress proxy there is almost no calibration or abstention
headroom left to win — every strong model is already near-perfect and well-behaved. A saturated
benchmark **cannot** separate the memory's deployment properties; a null result here is uninformative
about the hypothesis, not evidence against it. This is exactly why the V3 plan predeclared the
heterogeneous, imbalanced Zenodo set (33 subjects, ~4:1) and the **WESAD→exercise transfer** as the
real tests.

## One thing to watch on Zenodo
B6 (full stack: +trusted update +uncertainty) was the one variant slightly *worse* than the control
on WESAD abstention. On easy data the extra machinery has nothing to do and can add noise. The
hypothesis is that it flips to an advantage under distribution shift/imbalance — but confirm B6
doesn't *hurt* on Zenodo either. If a leaner variant (e.g. B4 dual-gated or B2 personal-only) wins on
Zenodo, that's a perfectly good — and more parsimonious — headline model.

## Figures (in `cpdm_v3_figs/`)
`fig_roc_auc.png`, `fig_pr_auc.png` (parity) · `fig_ece.png`, `fig_brier.png`, `fig_reliability.png`
(calibration) · `fig_coverage.png`, `fig_risk_coverage.png` (abstention) · `fig_sensor_dropout.png`
(per-sensor-group PR-AUC drop). Regenerate with `analyze_v3_results.py` after the Zenodo run.

## Implication for the paper
Report WESAD as: KAN lifts discrimination, the memory holds parity at no cost, attributions are
faithful — then pivot to Zenodo/transfer for the calibration/abstention/dropout/personalization story.
Do **not** claim a WESAD calibration win; it isn't there and reviewers will catch it. (This framing is
already applied in `CPDM_HopKAN_Paper_Draft_v0.2.docx` §5.)
