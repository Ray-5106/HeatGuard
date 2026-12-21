import os, sys, json, time, math, argparse, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    s = int(s) % (2**31)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ======================================================================
# 1. KAN LINEAR LAYER  (efficient-KAN: base SiLU path + B-spline path)
# ======================================================================
class KANLinear(nn.Module):
    def __init__(self, in_dim, out_dim, grid_size=5, spline_k=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.grid_size, self.spline_k = grid_size, spline_k
        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = (torch.arange(-spline_k, grid_size + spline_k + 1).float() * h + grid_range[0])
        self.register_buffer("knots", knots)
        self.n_basis = grid_size + spline_k
        self.base_w = nn.Parameter(torch.randn(out_dim, in_dim) / math.sqrt(in_dim))
        self.spline_w = nn.Parameter(torch.randn(out_dim, in_dim, self.n_basis) * 0.1)

    def b_splines(self, x):
        # x: (B, in_dim) -> (B, in_dim, n_basis) via Cox-de Boor
        g = self.knots
        x = torch.clamp(x, float(g[self.spline_k]), float(g[-self.spline_k - 1]))
        x = x.unsqueeze(-1)                                   # (B, in_dim, 1)
        B = ((x >= g[:-1]) & (x < g[1:])).float()            # order-0
        for k in range(1, self.spline_k + 1):
            left = (x - g[:-(k + 1)]) / (g[k:-1] - g[:-(k + 1)]) * B[..., :-1]
            right = (g[k + 1:] - x) / (g[k + 1:] - g[1:-k]) * B[..., 1:]
            B = left + right
        return B                                             # (B, in_dim, n_basis)

    def forward(self, x):
        base = F.silu(x) @ self.base_w.T
        spl = torch.einsum("bin,oin->bo", self.b_splines(x), self.spline_w)
        return base + spl


class LinearEncoderStep(nn.Module):
    """Non-KAN control encoder (for A0/A2): plain MLP per timestep."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x):
        return self.net(x)


# ======================================================================
# 2. MODERN HOPFIELD MEMORY  (Ramsauer-style softmax retrieval)
#    retrieve(q) = softmax(beta * q Kn^T) Kn ; energy = -1/beta logsumexp(beta q.Kn)
# ======================================================================
def l2norm(v, eps=1e-8):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


class HopfieldMemory(nn.Module):
    def __init__(self, dim, n_slots, beta=4.0, learnable=True):
        super().__init__()
        self.beta = beta
        self.learnable = learnable
        if learnable:
            self.keys = nn.Parameter(torch.randn(n_slots, dim) / math.sqrt(dim))
        else:
            self.register_buffer("keys", torch.zeros(n_slots, dim))

    def forward(self, q, keys=None):
        K = keys if keys is not None else self.keys
        qn, Kn = l2norm(q), l2norm(K)
        sim = qn @ Kn.T                                       # (B, n_slots)
        attn = torch.softmax(self.beta * sim, dim=-1)
        retr = attn @ Kn                                      # (B, dim)
        energy = -(1.0 / self.beta) * torch.logsumexp(self.beta * sim, dim=-1)  # (B,)
        mismatch = ((qn - retr) ** 2).sum(-1)                 # (B,)
        ent = -(attn * (attn + 1e-9).log()).sum(-1)           # attention entropy (uncertainty proxy)
        return dict(retr=retr, energy=energy, mismatch=mismatch, entropy=ent, attn=attn)


# ======================================================================
# 3. CPDM-HopKAN MODEL with ablation flags
# ======================================================================
class CPDMHopKAN(nn.Module):
    """
    Flags select the ablation row:
      use_kan          : KAN encoder vs plain MLP encoder
      use_global_mem   : query M_global
      use_personal_mem : query M_personal (onboarded per subject)
      use_gate         : KAN-conditioned gate vs fixed 0.5 mix
      use_uncertainty  : expose uncertainty head (abstention)  [update controller handled in runner]
      flatten          : A2 control -- ignore sequence, flatten to MLP
    """
    def __init__(self, in_feat=25, seq_len=6, d_lat=32, d_mem=32, hid=64,
                 n_global=64, beta=4.0,
                 use_kan=True, use_global_mem=True, use_personal_mem=True,
                 use_gate=True, use_uncertainty=True, flatten=False):
        super().__init__()
        self.cfg = dict(use_kan=use_kan, use_global_mem=use_global_mem,
                        use_personal_mem=use_personal_mem, use_gate=use_gate,
                        use_uncertainty=use_uncertainty, flatten=flatten,
                        seq_len=seq_len, in_feat=in_feat)
        self.flatten = flatten

        if flatten:
            self.mlp = nn.Sequential(
                nn.Linear(in_feat * seq_len, hid), nn.SiLU(),
                nn.Linear(hid, hid), nn.SiLU())
            self.hid = hid
        else:
            Step = KANLinear if use_kan else LinearEncoderStep
            self.step_enc = Step(in_feat, d_lat)
            self.gru = nn.GRU(d_lat, hid, batch_first=True)
            self.hid = hid

        self.to_query = nn.Linear(self.hid, d_mem)
        if use_global_mem:
            self.M_global = HopfieldMemory(d_mem, n_global, beta=beta, learnable=True)
        if use_personal_mem:
            self.M_personal = HopfieldMemory(d_mem, 32, beta=beta, learnable=False)
        if use_gate and (use_global_mem and use_personal_mem):
            self.gate = nn.Sequential(nn.Linear(self.hid + 2, 16), nn.SiLU(), nn.Linear(16, 1))

        mem_feat = 0
        if use_global_mem: mem_feat += 2   # energy, mismatch
        if use_personal_mem: mem_feat += 2
        self.risk_head = nn.Sequential(
            nn.Linear(self.hid + mem_feat, hid), nn.SiLU(), nn.Linear(hid, 1))
        if use_uncertainty:
            self.unc_head = nn.Sequential(
                nn.Linear(self.hid + mem_feat, 16), nn.SiLU(), nn.Linear(16, 1))

    def encode(self, x):
        # x: (B, L, F) -> hidden (B, hid)
        if self.flatten:
            return self.mlp(x.reshape(x.size(0), -1))
        B, L, Fd = x.shape
        z = self.step_enc(x.reshape(B * L, Fd)).reshape(B, L, -1)
        out, hlast = self.gru(z)
        return hlast[-1]                                      # (B, hid)

    def forward(self, x, personal_keys=None):
        h = self.encode(x)
        q = self.to_query(h)
        feats = [h]
        eg = em = ep = mp = None
        gate_val = None
        if self.cfg["use_global_mem"]:
            g = self.M_global(q)
            eg, em = g["energy"], g["mismatch"]
            feats += [eg.unsqueeze(1), em.unsqueeze(1)]
        if self.cfg["use_personal_mem"]:
            if personal_keys is None:
                ep = torch.zeros(x.size(0), device=x.device)
                mp = torch.zeros(x.size(0), device=x.device)
            else:
                p = self.M_personal(q, keys=personal_keys)
                ep, mp = p["energy"], p["mismatch"]
            feats += [ep.unsqueeze(1), mp.unsqueeze(1)]
        if self.cfg["use_gate"] and self.cfg["use_global_mem"] and self.cfg["use_personal_mem"]:
            ctx = torch.stack([eg.detach(), (ep.detach() if ep is not None else torch.zeros_like(eg))], dim=1)
            gate_val = torch.sigmoid(self.gate(torch.cat([h, ctx], dim=1))).squeeze(1)

        feat = torch.cat(feats, dim=1)
        logit = self.risk_head(feat).squeeze(1)
        unc = None
        if self.cfg["use_uncertainty"]:
            unc = self.unc_head(feat).squeeze(1)
        return dict(logit=logit, uncertainty=unc, query=q, hidden=h, gate=gate_val,
                    e_global=eg, e_personal=ep)


# ======================================================================
# 4. ABLATION REGISTRY
# ======================================================================
def make_model(row, in_feat, seq_len):
    base = dict(in_feat=in_feat, seq_len=seq_len)
    R = {
        "A0_GRU":            dict(use_kan=False, use_global_mem=False, use_personal_mem=False, use_gate=False, use_uncertainty=False),
        "A1_KANGRU":         dict(use_kan=True,  use_global_mem=False, use_personal_mem=False, use_gate=False, use_uncertainty=False),
        "A2_FlatMLP":        dict(use_kan=False, use_global_mem=False, use_personal_mem=False, use_gate=False, use_uncertainty=False, flatten=True),
        "B1_globalonly":     dict(use_kan=True,  use_global_mem=True,  use_personal_mem=False, use_gate=False, use_uncertainty=False),
        "B2_personalonly":   dict(use_kan=True,  use_global_mem=False, use_personal_mem=True,  use_gate=False, use_uncertainty=False),
        "B3_dual_fixedgate": dict(use_kan=True,  use_global_mem=True,  use_personal_mem=True,  use_gate=False, use_uncertainty=False),
        "B4_dual_gated":     dict(use_kan=True,  use_global_mem=True,  use_personal_mem=True,  use_gate=True,  use_uncertainty=False),
        "B5_dual_update":    dict(use_kan=True,  use_global_mem=True,  use_personal_mem=True,  use_gate=True,  use_uncertainty=False),
        "B6_full":           dict(use_kan=True,  use_global_mem=True,  use_personal_mem=True,  use_gate=True,  use_uncertainty=True),
    }
    return CPDMHopKAN(**base, **R[row]).to(DEVICE)


USES_UPDATE = {"B5_dual_update", "B6_full"}
ALL_ROWS = ["A0_GRU", "A1_KANGRU", "A2_FlatMLP", "B1_globalonly", "B2_personalonly",
            "B3_dual_fixedgate", "B4_dual_gated", "B5_dual_update", "B6_full"]


# ======================================================================
# 5. METRICS (C1-C6 helpers)
# ======================================================================
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def ece_score(probs, labels, n_bins=10):
    probs = np.asarray(probs); labels = np.asarray(labels)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(labels[m].mean() - probs[m].mean())
    return float(ece)


def risk_coverage_accuracy(probs, labels, confidence, coverage=0.8):
    probs = np.asarray(probs); labels = np.asarray(labels); confidence = np.asarray(confidence)
    order = np.argsort(-confidence)
    k = max(1, int(coverage * len(order)))
    sel = order[:k]
    preds = (probs[sel] >= 0.5).astype(int)
    return float((preds == labels[sel]).mean())


def safe_auc(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return dict(pr=np.nan, roc=np.nan)
    return dict(pr=float(average_precision_score(y, s)), roc=float(roc_auc_score(y, s)))


# ======================================================================
# 6. TRAIN one model on training subjects (supervised risk head)
# ======================================================================
def train_model(model, Xtr, ytr, epochs=60, lr=2e-3, batch=128):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    n = len(Xtr)
    pos = float(ytr.mean().item())
    pos_weight = torch.tensor([(1 - pos) / max(pos, 1e-3)], device=DEVICE)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = Xtr[idx], ytr[idx]
            out = model(xb, personal_keys=None)
            loss = F.binary_cross_entropy_with_logits(out["logit"], yb, pos_weight=pos_weight)
            if out["uncertainty"] is not None:
                with torch.no_grad():
                    err = (torch.sigmoid(out["logit"]) - yb).abs()
                loss = loss + 0.3 * F.mse_loss(torch.sigmoid(out["uncertainty"]), err)
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def build_personal_keys(model, X_onboard):
    if len(X_onboard) == 0:
        return None
    with torch.no_grad():
        x = torch.tensor(X_onboard, dtype=torch.float32, device=DEVICE)
        q = model.to_query(model.encode(x))
    return q.detach()


def score_stream(model, Xte, personal_keys, use_update=False,
                 energy_admit_pct=50.0, decay=0.99, cap=64):
    """Causal streaming scoring. If use_update, personal memory grows online using
    ONLY the model's own outputs (never the test label) -> no leakage."""
    model.eval()
    keys = None if personal_keys is None else personal_keys.clone()
    x = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
    # FAST PATH: no online update -> personal memory is fixed, score the whole
    # test set in one batched forward pass (correct AND fast on CPU/GPU).
    if not use_update:
        with torch.no_grad():
            out = model(x, personal_keys=keys)
            p = torch.sigmoid(out["logit"]).cpu().numpy()
            if out["uncertainty"] is not None:
                conf = 1.0 - torch.sigmoid(out["uncertainty"]).cpu().numpy()
            else:
                conf = np.abs(p - 0.5) + 0.5
        return p, conf
    # SLOW PATH: online trusted-memory update requires causal sequential scoring.
    probs, uncs = [], []
    admit_e = None
    if keys is not None and model.cfg["use_global_mem"]:
        with torch.no_grad():
            admit_e = float(np.percentile(model.M_global(keys)["energy"].cpu().numpy(), energy_admit_pct))
    with torch.no_grad():
        for i in range(len(x)):
            out = model(x[i:i + 1], personal_keys=keys)
            p = torch.sigmoid(out["logit"]).item()
            probs.append(p)
            if out["uncertainty"] is not None:
                uncs.append(1.0 - torch.sigmoid(out["uncertainty"]).item())  # confidence = 1 - predicted error
            else:
                uncs.append(abs(p - 0.5) + 0.5)                               # margin confidence
            if use_update and keys is not None and out["e_global"] is not None:
                e = out["e_global"].item()
                if ((admit_e is None) or (e <= admit_e)) and (p < 0.5):
                    keys = torch.cat([keys * decay, out["query"]], dim=0)[-cap:]
    return np.array(probs), np.array(uncs)


# ======================================================================
# 7. LOSO RUNNER
# ======================================================================
FEATURE_GROUPS_DEFAULT = {  # contiguous slices; verify vs feature manifest
    "PPG_HRV": (0, 10), "EDA": (10, 17), "TEMP": (17, 21), "MOVE": (21, 25),
}


def loso_run(X, y, subj, rows, seeds, epochs, onboard=30, embargo=5,
             feature_groups=None, do_faithfulness=True):
    feature_groups = feature_groups or FEATURE_GROUPS_DEFAULT
    subjects = sorted(np.unique(subj))
    fold_records, faith_records, pred_records = [], [], []
    for seed in seeds:
        for s in subjects:
            te_mask = subj == s
            Xtr, ytr = X[~te_mask], y[~te_mask]
            Xte_all, yte_all = X[te_mask], y[te_mask]
            n_on = min(onboard, max(0, len(Xte_all) - embargo - 5))
            X_on = Xte_all[:n_on]
            Xte, yte = Xte_all[n_on + embargo:], yte_all[n_on + embargo:]
            if len(np.unique(yte)) < 2:
                continue
            for row in rows:
                set_seed(seed * 100 + (abs(hash(row)) % 97))
                model = make_model(row, X.shape[2], X.shape[1])
                model = train_model(model, Xtr, ytr, epochs=epochs)
                pk = build_personal_keys(model, X_on) if model.cfg["use_personal_mem"] else None
                probs, conf = score_stream(model, Xte, pk, use_update=(row in USES_UPDATE))
                auc = safe_auc(yte, probs)
                rec = dict(model=row, seed=int(seed), subject=str(s), n_score=len(yte),
                           pr=auc["pr"], roc=auc["roc"],
                           ece=ece_score(probs, yte),
                           brier=float(brier_score_loss(yte, np.clip(probs, 0, 1))),
                           cov_acc80=risk_coverage_accuracy(probs, yte, conf, 0.8))
                for gname, (a, b) in feature_groups.items():
                    Xdrop = Xte.copy(); Xdrop[:, :, a:b] = 0.0
                    pd_, _ = score_stream(model, Xdrop, pk, use_update=(row in USES_UPDATE))
                    ad = safe_auc(yte, pd_)
                    rec[f"pr_drop_{gname}"] = (auc["pr"] - ad["pr"]) if not np.isnan(ad["pr"]) else np.nan
                fold_records.append(rec)
                for pv, yv, cv in zip(probs, yte, conf):
                    pred_records.append(dict(model=row, seed=int(seed), subject=str(s),
                                             prob=float(pv), label=int(yv), conf=float(cv)))
                if do_faithfulness and row == "B6_full" and seed == seeds[0]:
                    faith_records += faithfulness_audit(model, Xte, yte, pk)
    return pd.DataFrame(fold_records), pd.DataFrame(faith_records), pd.DataFrame(pred_records)


# ======================================================================
# 8. FAITHFULNESS (deletion/insertion on gradient x input over features)
# ======================================================================
def faithfulness_audit(model, Xte, yte, pk, n_windows=12, n_random=20):
    model.eval()
    yte = np.asarray(yte)
    danger = np.where(yte == 1)[0]
    if len(danger) == 0:
        return []
    with torch.no_grad():
        x = torch.tensor(Xte[danger], dtype=torch.float32, device=DEVICE)
        p = torch.sigmoid(model(x, personal_keys=pk)["logit"]).cpu().numpy()
    sel = danger[np.argsort(-p)[:min(n_windows, len(danger))]]
    Fd = Xte.shape[2]
    fracs = np.linspace(0, 1, Fd + 1)
    rng = np.random.default_rng(2026)

    def score_states(states):
        # Deletion/insertion curves are measured in LOGIT space (pre-sigmoid).
        # At high epochs the model saturates (p=1.0 for confident cases AND at the
        # mean baseline), making prob-space d=orig-baseline ~ 0 -> the NaN guard
        # fired for every sequence. Logits are unbounded, so d stays well-defined
        # and grad-vs-random separation is recovered. Standard deletion/insertion
        # is measured on the raw score, so this is also the more correct choice.
        with torch.no_grad():
            xs = torch.tensor(np.asarray(states), dtype=torch.float32, device=DEVICE)
            return model(xs, personal_keys=pk)["logit"].cpu().numpy()

    def curve(seq, order, mode):
        base = np.zeros_like(seq)
        states = []
        cur = seq.copy() if mode == "del" else base.copy()
        states.append(cur.copy())
        for f in order:
            cur[:, f] = base[:, f] if mode == "del" else seq[:, f]
            states.append(cur.copy())
        v = score_states(states)
        orig = v[0] if mode == "del" else v[-1]
        bas = v[-1] if mode == "del" else v[0]
        d = orig - bas
        if abs(d) < 1e-6 * (abs(orig) + abs(bas) + 1e-9):
            return np.full(len(order) + 1, np.nan)
        return np.clip((v - bas) / d, -0.5, 1.5)

    gdel, rdel, gins, rins = [], [], [], []
    for idx in sel:
        seq = Xte[idx]
        xt = torch.tensor(seq[None], dtype=torch.float32, device=DEVICE, requires_grad=True)
        # cuDNN refuses RNN backward in eval() mode on GPU; disable it for this one grad step
        # (native RNN path is numerically identical, negligible cost — B6_full audit only).
        with torch.backends.cudnn.flags(enabled=False):
            model(xt, personal_keys=pk)["logit"].sum().backward()
        attr = (xt.grad[0] * xt.detach()[0]).abs().sum(0).cpu().numpy()
        order = np.argsort(-attr)
        gdel.append(curve(seq, order, "del")); gins.append(curve(seq, order, "ins"))
        for _ in range(n_random):
            ro = rng.permutation(Fd)
            rdel.append(curve(seq, ro, "del")); rins.append(curve(seq, ro, "ins"))

    def auc_of(curves):
        integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # np.trapz removed in numpy 2.x
        return float(integ(np.nanmean(np.asarray(curves), axis=0), fracs))
    return [dict(method="grad_x_input", deletion_auc=auc_of(gdel), insertion_auc=auc_of(gins), n=len(sel)),
            dict(method="random", deletion_auc=auc_of(rdel), insertion_auc=auc_of(rins), n=len(sel))]


# ======================================================================
# 9. SUMMARIES: bootstrap CI + paired test vs A1_KANGRU
# ======================================================================
from scipy import stats


def bootstrap_ci(vals, n=2000, seed=0):
    vals = np.asarray(vals, dtype=float); vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(n)]
    return (float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def summarize(folds):
    metric_cols = [c for c in folds.columns if c not in ("model", "seed", "subject", "n_score")]
    rows = []
    for m, g in folds.groupby("model"):
        r = {"model": m}
        for c in metric_cols:
            mean, lo, hi = bootstrap_ci(g[c].values)
            r[f"{c}_mean"] = round(mean, 4) if not np.isnan(mean) else np.nan
            r[f"{c}_ci"] = f"[{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else "NA"
        rows.append(r)
    return pd.DataFrame(rows)


def paired_vs_control(folds, control="A1_KANGRU", metrics=("pr", "roc", "ece", "brier", "cov_acc80")):
    agg = folds.groupby(["model", "subject"]).mean(numeric_only=True).reset_index()
    if control not in set(agg.model):
        return pd.DataFrame()
    ctrl = agg[agg.model == control].set_index("subject")
    out = []
    for m, g in agg.groupby("model"):
        if m == control:
            continue
        g = g.set_index("subject")
        common = ctrl.index.intersection(g.index)
        for met in metrics:
            if met not in g.columns:
                continue
            d = (g.loc[common, met] - ctrl.loc[common, met]).values
            d = d[~np.isnan(d)]
            if len(d) < 3:
                continue
            try:
                pval = float(stats.wilcoxon(d).pvalue)
            except Exception:
                pval = np.nan
            out.append(dict(model=m, metric=met, n=len(d),
                            mean_delta=float(np.mean(d)), median_delta=float(np.median(d)),
                            wilcoxon_p=pval))
    return pd.DataFrame(out)


# ======================================================================
# 10. DATA + MAIN
# ======================================================================
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X_seq"].astype(np.float32)
    y = d["y"].astype(int)
    uy = set(np.unique(y).tolist())
    if uy == {1, 2}:
        y = (y == 2).astype(int)
    subj = d["subject"] if "subject" in d.files else d["subjects"]
    subj = np.asarray(subj).astype(str)
    mu = X.reshape(-1, X.shape[2]).mean(0)
    sd = X.reshape(-1, X.shape[2]).std(0) + 1e-8
    X = (X - mu) / sd
    return X, y, subj


def make_synthetic(n_subj=6, per=180, L=6, Fd=25, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys, ss = [], [], []
    for s in range(n_subj):
        base = rng.normal(s * 0.2, 1.0, (per, L, Fd)).astype(np.float32)
        lab = np.zeros(per, dtype=int)
        k = per // 2
        shift = rng.normal(0.6 + 0.1 * s, 0.3)            # weaker, subject-varying -> AUC < 1
        ramp = np.linspace(0.0, 1.0, per - k)[:, None, None]
        base[k:, :, :10] += shift * ramp
        base[k:, :, 10:17] += 0.5 * shift * ramp
        base += rng.normal(0, 0.6, base.shape).astype(np.float32)  # class overlap
        lab[k:] = 1
        Xs.append(base); ys.append(lab); ss.append(np.full(per, f"S{s+2}"))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--out", default="./cpdm_v3_out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--rows", nargs="+", default=ALL_ROWS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    if args.smoke:
        X, y, subj = make_synthetic()
        seeds, epochs, rows = [0, 1], 8, args.rows
    else:
        assert args.npz, "provide --npz for a real run"
        X, y, subj = load_npz(args.npz)
        seeds, epochs, rows = args.seeds, args.epochs, args.rows

    print(f"[device={DEVICE}] X={X.shape} y+={int(y.sum())}/{len(y)} "
          f"subjects={len(np.unique(subj))} rows={len(rows)} seeds={seeds} epochs={epochs}")

    folds, faith, preds = loso_run(X, y, subj, rows, seeds, epochs, do_faithfulness=True)
    folds.to_csv(os.path.join(args.out, "cpdm_v3_folds.csv"), index=False)
    summarize(folds).to_csv(os.path.join(args.out, "cpdm_v3_summary.csv"), index=False)
    paired_vs_control(folds).to_csv(os.path.join(args.out, "cpdm_v3_paired.csv"), index=False)
    if len(faith):
        faith.to_csv(os.path.join(args.out, "cpdm_v3_faithfulness.csv"), index=False)
    if len(preds):
        preds.to_csv(os.path.join(args.out, "cpdm_v3_predictions.csv"), index=False)
    with open(os.path.join(args.out, "cpdm_v3_manifest.json"), "w") as f:
        json.dump(dict(rows=rows, seeds=list(seeds), epochs=epochs, device=str(DEVICE),
                                             X_shape=list(X.shape), onboard=30, embargo=5,
                       feature_groups=FEATURE_GROUPS_DEFAULT,
                       elapsed_sec=round(time.time() - t0, 1)), f, indent=2)

    print(f"\nDONE in {time.time()-t0:.1f}s -> {args.out}")
    s = summarize(folds)
    cols = [c for c in ["model", "pr_mean", "pr_ci", "roc_mean", "ece_mean", "brier_mean", "cov_acc80_mean"] if c in s.columns]
    print(s[cols].to_string(index=False))
    if len(faith):
        print("\nFaithfulness (full model):")
        print(faith.to_string(index=False))


if __name__ == "__main__":
    main()
