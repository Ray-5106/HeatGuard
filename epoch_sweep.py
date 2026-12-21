#!/usr/bin/env python3
"""
epoch_sweep.py — Stage 1 + Stage 2 of PREDECLARED_EPOCH_SWEEP.md (FROZEN spec v2).

Tests whether the fixed 60-epoch budget is itself the defect behind sigmoid saturation,
poor calibration, and the transfer collapse.

STAGE 1 (--stage 1): epoch sweep over E in {5,10,20,40,60} for A1_KANGRU + B6_full only,
  seeds 0-2, Zenodo LOSO. For every fold it holds out 20% of TRAINING SUBJECTS (GroupKFold-style,
  never windows) as an inner-validation set and records inner-val ECE/ROC per epoch budget.
  E* is then chosen by the binding rule in spec §4: smallest E whose mean inner-val ECE is within
  1 SE of the minimum, ties broken by higher inner-val ROC. TEST METRICS ARE NOT USED.

STAGE 2 (--stage 2 --epochs E*): confirmatory full 9-model grid at E*.

Also records the two saturation diagnostics the spec requires for every arm:
  saturated_frac  = fraction of scored windows with p<0.01 or p>0.99
  conf_wrong_frac = fraction with (p>0.99 & y=0) or (p<0.01 & y=1)

Early stopping (arm P2, --early_stop) monitors INNER-VALIDATION ECE, patience 5, min 5 / max 60
epochs. The engine's default 60-epoch path is untouched, so all prior results stay reproducible.

Usage (Colab / GPU):
  python epoch_sweep.py --stage 1 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_s1
  python epoch_sweep.py --stage 2 --npz zenodo_v2_causal_sequences_len6.npz --out ./sweep_s2 \
      --epochs 20 --seeds 0 1 2 3
  python epoch_sweep.py --stage 2 --npz ... --out ./sweep_es --early_stop --seeds 0 1 2 3
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

import cpdm_hopkan_v3 as E
from cpdm_hopkan_v3 import (
    set_seed, make_model, build_personal_keys, score_stream,
    safe_auc, ece_score, risk_coverage_accuracy, summarize, paired_vs_control, faithfulness_audit,
    USES_UPDATE, ALL_ROWS, FEATURE_GROUPS_DEFAULT, brier_score_loss,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE1_ROWS = ["A1_KANGRU", "B6_full"]
EPOCH_GRID = [5, 10, 20, 40, 60]
INNER_VAL_FRAC = 0.20
ES_PATIENCE, ES_MIN, ES_MAX = 5, 5, 60

# ---- spec v3 (PREDECLARED_ENSEMBLE_PERSONALIZATION.md) constants -------------
MEMBER_SEED_STRIDE = 10007          # offset between ensemble members within a fold
DERANGEMENT_SEED = 1234             # fixed by spec §2c, never tuned
MC_DROPOUT_P_DEFAULT = 0.1          # fixed by spec §2a, never tuned


# ---------------------------------------------------------------- seeding
# NOTE (found 2026-08-02, spec v3 amendment A1): the original per-fold seed used
#   abs(hash(row + str(E_budget))) % 97
# and Python salts str hashes per process (PYTHONHASHSEED), so that expression is
# NOT reproducible across runs. `stable` replaces hash() with sha256 so future runs
# are exactly reproducible; `legacy` reproduces the old expression and exists ONLY
# so the validation gate can compare new code against old code under a pinned
# PYTHONHASHSEED. Seed choice is a nuisance parameter — this changes which random
# inits are drawn, never the protocol.
def fold_seed(seed, row, budget, member=0, scheme="stable"):
    if scheme == "legacy":
        h = abs(hash(row + str(budget))) % 97
    else:
        h = int(hashlib.sha256(f"{row}|{budget}".encode()).hexdigest()[:8], 16) % 97
    return seed * 100 + h + member * MEMBER_SEED_STRIDE


# ---------------------------------------------------------------- data
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X_seq"].astype(np.float32)
    y = d["y"].astype(int)
    if set(np.unique(y).tolist()) == {1, 2}:
        y = (y == 2).astype(int)
    subj = np.asarray(d["subject"] if "subject" in d.files else d["subjects"]).astype(str)
    mu = X.reshape(-1, X.shape[2]).mean(0)
    sd = X.reshape(-1, X.shape[2]).std(0) + 1e-8
    return (X - mu) / sd, y, subj


def inner_split(subj_tr, seed):
    """Hold out 20% of TRAINING SUBJECTS as inner validation (never split windows)."""
    subs = np.unique(subj_tr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(subs)
    n_val = max(1, int(round(INNER_VAL_FRAC * len(subs))))
    val_subs = set(perm[:n_val].tolist())
    val_mask = np.array([s in val_subs for s in subj_tr])
    return ~val_mask, val_mask


# ------------------------------------------------- training with checkpoints
def train_with_probes(model, Xtr, ytr, Xva, yva, probe_epochs, lr=2e-3, batch=128,
                      early_stop=False):
    """Train up to max(probe_epochs); after each probe epoch record inner-val ECE/ROC.

    Mirrors cpdm_hopkan_v3.train_model exactly (same optimiser, loss, pos_weight, uncertainty
    term) — only the probing / early-stopping bookkeeping is added.
    Returns (model, probes, stopped_epoch).
    """
    dev = E.DEVICE
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.float32, device=dev)
    n = len(Xt)
    pos = float(yt.mean().item())
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-3)], device=dev)

    max_ep = ES_MAX if early_stop else max(probe_epochs)
    probes, best = [], dict(ece=np.inf, ep=None, state=None)
    bad = 0

    for ep in range(1, max_ep + 1):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = Xt[idx], yt[idx]
            out = model(xb, personal_keys=None)
            loss = F.binary_cross_entropy_with_logits(out["logit"], yb, pos_weight=pos_weight)
            if out["uncertainty"] is not None:
                with torch.no_grad():
                    err = (torch.sigmoid(out["logit"]) - yb).abs()
                loss = loss + 0.3 * F.mse_loss(torch.sigmoid(out["uncertainty"]), err)
            opt.zero_grad(); loss.backward(); opt.step()

        need = early_stop or (ep in probe_epochs)
        if need and len(Xva):
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(torch.tensor(Xva, dtype=torch.float32, device=dev),
                                         personal_keys=None)["logit"]).cpu().numpy()
            a = safe_auc(yva, pv)
            rec = dict(epoch=ep, val_ece=ece_score(pv, yva), val_roc=a["roc"], val_pr=a["pr"],
                       val_sat=float(((pv < 0.01) | (pv > 0.99)).mean()))
            if ep in probe_epochs:
                probes.append(rec)
            if early_stop:
                if rec["val_ece"] < best["ece"] - 1e-5:
                    best = dict(ece=rec["val_ece"], ep=ep,
                                state={k: v.detach().clone() for k, v in model.state_dict().items()})
                    bad = 0
                else:
                    bad += 1
                if ep >= ES_MIN and bad >= ES_PATIENCE:
                    break

    stopped = max_ep
    if early_stop and best["state"] is not None:
        model.load_state_dict(best["state"])
        stopped = best["ep"]
    model.eval()
    return model, probes, stopped


# ------------------------------------------------- spec v3: MC-dropout variant
def inject_dropout(model, p):
    """Spec §2a. The engine has NO nn.Dropout anywhere, so 'enable dropout at score
    time' is not implementable on the stock A1 — MC-dropout requires a RETRAINED
    variant. We wrap the existing risk_head on the *instance* only;
    cpdm_hopkan_v3.py is never modified."""
    model.risk_head = nn.Sequential(nn.Dropout(p), *list(model.risk_head.children()))
    return model


def mc_sample(model, Xte, pk, T):
    """T stochastic forward passes with dropout ACTIVE. Mirrors score_stream's fast
    path exactly (the only path A1 uses — it is not in USES_UPDATE)."""
    model.eval()
    for m in model.modules():                      # re-enable dropout only
        if isinstance(m, nn.Dropout):
            m.train()
    x = torch.tensor(Xte, dtype=torch.float32, device=E.DEVICE)
    samples = []
    with torch.no_grad():
        for _ in range(T):
            out = model(x, personal_keys=pk)
            p = torch.sigmoid(out["logit"]).cpu().numpy()
            if out["uncertainty"] is not None:
                c = 1.0 - torch.sigmoid(out["uncertainty"]).cpu().numpy()
            else:
                c = np.abs(p - 0.5) + 0.5
            samples.append((p, c))
    model.eval()
    return samples


# ---------------------------------------------------------------- scoring
def _rank01(v):
    """Rank-normalise to [0,1]. cov_acc80 only uses the ORDER of confidence, so this
    is order-preserving and scale-free (spec §2b)."""
    v = np.asarray(v, dtype=float)
    if len(v) < 2:
        return np.zeros_like(v)
    order = np.argsort(np.argsort(v))
    return order / (len(v) - 1)


def collect_samples(members, Xin, pks, row, mc_dropout=0):
    """Return list of (probs, conf) — one per ensemble member, or per MC pass."""
    if mc_dropout:
        return mc_sample(members[0], Xin, pks[0], mc_dropout)
    return [score_stream(m, Xin, pk, use_update=(row in USES_UPDATE))
            for m, pk in zip(members, pks)]


def aggregate(samples):
    """Mean probability + the three declared confidence variants (spec §2b).
    With a single sample this returns the member's NATIVE confidence unchanged, so
    the M=1 path is bit-identical to the original single-model path."""
    P = np.stack([s[0] for s in samples])          # (M, N)
    C = np.stack([s[1] for s in samples])
    p_mean = P.mean(0)
    native = C.mean(0)                             # native head / margin, averaged
    margin = np.abs(p_mean - 0.5) + 0.5            # spec §2b (a)
    disagree = _rank01(-P.var(0)) if len(P) > 1 else np.full_like(p_mean, np.nan)
    return p_mean, dict(native=native, margin=margin, disagree=disagree)


def score_subject(members, Xte, yte, pks, row, feature_groups, mc_dropout=0):
    samples = collect_samples(members, Xte, pks, row, mc_dropout)
    probs, confs = aggregate(samples)
    conf = confs["native"]                         # primary; == single-model conf when M=1
    a = safe_auc(yte, probs)
    rec = dict(pr=a["pr"], roc=a["roc"], ece=ece_score(probs, yte),
               brier=float(brier_score_loss(yte, np.clip(probs, 0, 1))),
               cov_acc80=risk_coverage_accuracy(probs, yte, conf, 0.8),
               saturated_frac=float(((probs < 0.01) | (probs > 0.99)).mean()),
               conf_wrong_frac=float((((probs > 0.99) & (yte == 0)) |
                                      ((probs < 0.01) & (yte == 1))).mean()))
    # extra confidence variants — HP1 is scored against the BEST of these for the
    # ensemble arm (spec §2b + amendment A2), never the worst.
    for k, c in confs.items():
        rec[f"cov_acc80_{k}"] = (np.nan if np.isnan(c).any()
                                 else risk_coverage_accuracy(probs, yte, c, 0.8))
    for g, (a0, b0) in feature_groups.items():
        Xd = Xte.copy(); Xd[:, :, a0:b0] = 0.0
        pdp, _ = aggregate(collect_samples(members, Xd, pks, row, mc_dropout))
        ad = safe_auc(yte, pdp)
        rec[f"pr_drop_{g}"] = (rec["pr"] - ad["pr"]) if not np.isnan(ad["pr"]) else np.nan
    return rec, probs, conf


# ------------------------------------------------- spec v3: personalization arms
def make_derangement(subjects, seed=DERANGEMENT_SEED):
    """Fixed-seed derangement sigma with sigma(i) != i (spec §2c). Written to disk
    BEFORE scoring so the assignment is auditable and can never be re-drawn."""
    rng = np.random.default_rng(seed)
    subs = list(subjects)
    for _ in range(10000):
        perm = list(rng.permutation(subs))
        if all(a != b for a, b in zip(subs, perm)):
            return {a: b for a, b in zip(subs, perm)}
    raise RuntimeError("failed to draw a derangement")


def arm_name(row, ensemble, mc_dropout, shuffle_personal, zero_personal):
    """Decorated model name so summarize()/paired_vs_control() keep working unchanged
    and the plain control row stays literally 'A1_KANGRU'."""
    n = row
    if ensemble > 1:      n += f"__ens{ensemble}"
    if mc_dropout:        n += f"__mcdrop{mc_dropout}"
    if shuffle_personal:  n += "__pshuf"
    if zero_personal:     n += "__pzero"
    return n


def run(X, y, subj, rows, seeds, epoch_list, out, early_stop=False,
        onboard=30, embargo=5, save_preds=False, do_faithfulness=False,
        ensemble=1, mc_dropout=0, shuffle_personal=False, zero_personal=False,
        seed_scheme="stable", limit_subjects=None):
    fg = FEATURE_GROUPS_DEFAULT
    subjects = sorted(np.unique(subj))
    if limit_subjects:                       # validation-gate use only
        subjects = subjects[:limit_subjects]
    folds, probe_rows, preds, faith = [], [], [], []

    assert not (shuffle_personal and zero_personal), "P-shuf and P-zero are separate arms"
    # E1/E4 and E2 are DIFFERENT arms and must be run as separate commands: MC-dropout
    # samples one model T times, so combining the flags would train M members and then
    # silently sample only the first. Fail loudly instead.
    assert not (ensemble > 1 and mc_dropout), (
        "--ensemble and --mc_dropout are separate arms (E1/E4 vs E2); run them separately")
    dropout_p = MC_DROPOUT_P_DEFAULT if mc_dropout else 0.0
    sigma = make_derangement(subjects) if shuffle_personal else None
    os.makedirs(out, exist_ok=True)
    if sigma:
        with open(os.path.join(out, "derangement.json"), "w") as f:
            json.dump(dict(seed=DERANGEMENT_SEED, sigma=sigma), f, indent=2)

    # onboarding slice per subject, so a donor's memory can be built for P-shuf
    onb = {}
    for s in sorted(np.unique(subj)):
        Xs = X[subj == s]
        onb[s] = Xs[:min(onboard, max(0, len(Xs) - embargo - 5))]

    for seed in seeds:
        for row in rows:
            for E_budget in epoch_list:
                for s in subjects:
                    te = subj == s
                    Xte_all, yte_all = X[te], y[te]
                    n_on = min(onboard, max(0, len(Xte_all) - embargo - 5))
                    X_on = Xte_all[:n_on]
                    Xte, yte = Xte_all[n_on + embargo:], yte_all[n_on + embargo:]
                    if len(np.unique(yte)) < 2:
                        continue
                    Xtr, ytr, str_ = X[~te], y[~te], subj[~te]
                    tr_m, va_m = inner_split(str_, seed)

                    members, probes, stopped = [], [], None
                    for mi in range(ensemble):
                        set_seed(fold_seed(seed, row, E_budget, mi, seed_scheme))
                        model = make_model(row, X.shape[2], X.shape[1])
                        if dropout_p:
                            model = inject_dropout(model, dropout_p)
                        model, pr, stopped = train_with_probes(
                            model, Xtr[tr_m], ytr[tr_m], Xtr[va_m], ytr[va_m],
                            probe_epochs={E_budget}, early_stop=early_stop)
                        members.append(model)
                        if mi == 0:
                            probes = pr
                    for p in probes:
                        probe_rows.append(dict(model=row, seed=int(seed), subject=str(s),
                                               budget=E_budget, **p))

                    # ---- personal memory: own (default) / donor (P-shuf) / none (P-zero)
                    X_on_used = X_on
                    donor = None
                    if shuffle_personal:
                        donor = sigma[s]
                        X_on_used = onb[donor]
                    pks = []
                    for m in members:
                        if zero_personal or not m.cfg["use_personal_mem"]:
                            pks.append(None)
                        else:
                            pks.append(build_personal_keys(m, X_on_used))

                    name = arm_name(row, ensemble, mc_dropout, shuffle_personal, zero_personal)
                    rec, probs, conf = score_subject(members, Xte, yte, pks, row, fg,
                                                     mc_dropout=mc_dropout)
                    folds.append(dict(model=name, base_row=row, seed=int(seed), subject=str(s),
                                      budget=E_budget, stopped_epoch=stopped,
                                      n_members=ensemble, donor=(donor or ""),
                                      n_score=len(yte), **rec))
                    # spec §2a: A1-drop must ALSO be reported single-pass, dropout off,
                    # so we can tell whether inserting dropout moved the baseline.
                    if mc_dropout:
                        rec1, p1, c1 = score_subject(members, Xte, yte, pks, row, fg, mc_dropout=0)
                        folds.append(dict(model=row + "__drop_single", base_row=row,
                                          seed=int(seed), subject=str(s), budget=E_budget,
                                          stopped_epoch=stopped, n_members=1, donor="",
                                          n_score=len(yte), **rec1))
                    if do_faithfulness and row == "B6_full":
                        for fr in faithfulness_audit(members[0], Xte, yte, pks[0]):
                            faith.append(dict(model=name, seed=int(seed), subject=str(s),
                                              budget=E_budget, **fr))
                    if save_preds:
                        for _p, _c, _y in zip(probs, conf, yte):
                            preds.append(dict(model=name, seed=int(seed), subject=str(s),
                                              budget=E_budget, prob=float(_p),
                                              conf=float(_c), y=int(_y)))
                    print(f"[seed {seed}] {name} E={E_budget} {s}: roc={rec['roc']:.3f} "
                          f"ece={rec['ece']:.3f} sat={rec['saturated_frac']:.3f}", flush=True)

    os.makedirs(out, exist_ok=True)
    fd = pd.DataFrame(folds); fd.to_csv(os.path.join(out, "sweep_folds.csv"), index=False)
    pd.DataFrame(probe_rows).to_csv(os.path.join(out, "sweep_inner_val.csv"), index=False)
    if save_preds:
        pd.DataFrame(preds).to_csv(os.path.join(out, "sweep_predictions.csv"), index=False)
    if faith:
        pd.DataFrame(faith).to_csv(os.path.join(out, "sweep_faithfulness.csv"), index=False)
        print(f"wrote sweep_faithfulness.csv ({len(faith)} rows)")
    return fd, pd.DataFrame(probe_rows)


def choose_E_star(inner_df):
    """Spec §4 (BINDING): smallest E whose mean inner-validation ECE is within 1 SE of the
    minimum. Budgets are distinct, so "smallest eligible" is unique and the ROC tie-break in the
    spec never actually fires; mean inner-val ROC is still reported for transparency.
    Uses INNER-VALIDATION ONLY — test metrics are never consulted."""
    g = inner_df.groupby("budget")["val_ece"]
    mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
    best = mean.idxmin()
    thr = float(mean[best] + se[best])
    eligible = sorted(int(b) for b in mean.index if mean[b] <= thr)
    roc = inner_df.groupby("budget")["val_roc"].mean()
    return int(eligible[0]), dict(
        mean_val_ece={int(k): float(v) for k, v in mean.items()},
        se_val_ece={int(k): float(v) for k, v in se.items()},
        mean_val_roc={int(k): float(v) for k, v in roc.items()},
        argmin_budget=int(best), threshold_1se=thr, eligible=eligible)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="Stage 2: the chosen E*")
    ap.add_argument("--early_stop", action="store_true", help="arm P2")
    ap.add_argument("--rows", nargs="+", default=None)
    ap.add_argument("--save_preds", action="store_true")
    ap.add_argument("--faithfulness", action="store_true",
                    help="run the deletion/insertion audit on B6_full (paper §5.5)")
    # ---- spec v3 arms (PREDECLARED_ENSEMBLE_PERSONALIZATION.md) ----
    ap.add_argument("--ensemble", type=int, default=1,
                    help="E1/E4: train M independently-seeded members, average probabilities")
    ap.add_argument("--mc_dropout", type=int, default=0,
                    help="E2: T stochastic passes; RETRAINS with Dropout(0.1) before risk_head")
    ap.add_argument("--shuffle_personal", action="store_true",
                    help="P-shuf: subject i scored with sigma(i)'s personal memory")
    ap.add_argument("--zero_personal", action="store_true",
                    help="P-zero: personal memory absent at score time")
    ap.add_argument("--seed_scheme", choices=["stable", "legacy"], default="stable",
                    help="'legacy' reproduces the salted hash() seeding; gate use only")
    ap.add_argument("--limit_subjects", type=int, default=None,
                    help="validation-gate use only: score the first N subjects")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    arm_kw = dict(ensemble=a.ensemble, mc_dropout=a.mc_dropout,
                  shuffle_personal=a.shuffle_personal, zero_personal=a.zero_personal,
                  seed_scheme=a.seed_scheme, limit_subjects=a.limit_subjects)

    X, y, subj = load_npz(a.npz)
    print(f"[device={E.DEVICE}] X={X.shape} subjects={len(np.unique(subj))} "
          f"prevalence={y.mean():.4f}", flush=True)

    if a.stage == 1:
        rows = a.rows or STAGE1_ROWS
        seeds = a.seeds or [0, 1, 2]
        folds, inner = run(X, y, subj, rows, seeds, EPOCH_GRID, a.out,
                           save_preds=a.save_preds, **arm_kw)
        E_star, detail = choose_E_star(inner)
        print("\n=== inner-validation ECE by budget (E* selection, TEST NOT USED) ===")
        print(json.dumps(detail, indent=2))
        print(f"\n>>> E* = {E_star}")
        with open(os.path.join(a.out, "E_star.json"), "w") as f:
            json.dump(dict(E_star=E_star, rule="smallest E within 1 SE of min inner-val ECE",
                           **detail), f, indent=2)
        print("\n=== test-side summary (reported, NOT used for selection) ===")
        print(folds.groupby(["model", "budget"])[
            ["roc", "pr", "ece", "brier", "cov_acc80", "saturated_frac", "conf_wrong_frac"]
        ].mean().round(4).to_string())
    else:
        rows = a.rows or ALL_ROWS
        seeds = a.seeds or [0, 1, 2, 3]
        assert a.epochs or a.early_stop, "Stage 2 needs --epochs E* (or --early_stop)"
        eps = [a.epochs] if a.epochs else [ES_MAX]
        folds, inner = run(X, y, subj, rows, seeds, eps, a.out,
                           early_stop=a.early_stop, save_preds=a.save_preds,
                           do_faithfulness=a.faithfulness, **arm_kw)
        summarize(folds).to_csv(os.path.join(a.out, "sweep_summary.csv"), index=False)
        paired_vs_control(folds).to_csv(os.path.join(a.out, "sweep_paired.csv"), index=False)
        print(folds.groupby("model")[
            ["roc", "pr", "ece", "brier", "cov_acc80", "saturated_frac", "conf_wrong_frac"]
        ].mean().round(4).to_string())

    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(dict(npz=a.npz, stage=a.stage, seeds=a.seeds, epochs=a.epochs,
                       early_stop=a.early_stop, rows=a.rows, device=str(E.DEVICE),
                       ensemble=a.ensemble, mc_dropout=a.mc_dropout,
                       mc_dropout_p=(MC_DROPOUT_P_DEFAULT if a.mc_dropout else None),
                       shuffle_personal=a.shuffle_personal, zero_personal=a.zero_personal,
                       derangement_seed=(DERANGEMENT_SEED if a.shuffle_personal else None),
                       seed_scheme=a.seed_scheme, limit_subjects=a.limit_subjects,
                       pythonhashseed=os.environ.get("PYTHONHASHSEED"),
                       spec="PREDECLARED_EPOCH_SWEEP.md v2 + "
                            "PREDECLARED_ENSEMBLE_PERSONALIZATION.md v3"), f, indent=2)
    print(f"\nwrote -> {a.out}")


if __name__ == "__main__":
    main()
