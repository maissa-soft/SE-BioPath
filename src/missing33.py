"""
21 - Pre-registered missing-modality study (claude/protocole_donnees_manquantes.md).

Population: all patients of the 32 PanCanAtlas studies with OS, a primary sample and >= 1 omics modality
(data/processed_full). Evaluation on the 12 target cohorts; 20 auxiliary studies always in training.
Variants: M0 complete-case | M1 naive (absent embedding + modality dropout, Cox stratified by cohort)
          M2 = M1 + Cox stratified by cohort x missingness pattern | M3 = M2 + CNA-guided expression completion.
Baselines per target cohort: CoxPH age+stage(+grade), ridge clinical Cox, CoxNet, S (pattern indicators only).

Usage: python missing33.py --variants M1 M2 M0 M3 --folds 0 1 2 3 4      python missing33.py --summarise
"""
import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis

import joint_cv
import joint_ext  # noqa: F401  (CAT for the pan-cancer setting)
from joint_cv import JointFeaturizer, cat
from joint_ext import BASE as BASE12, GRID, MAX_EPOCHS, N_INNER, N_OUTER, OUTER_SEED, PATIENCE, SEEDS, VARIANTS
from models import SEBioPathCond
from pretrain33 import ALL, AUX, TARGETS
from train_utils import cindex, prep, prep_eval, strat_loss, subset, to_tensors

torch.set_num_threads(1)
DATA = Path("../data/processed_full")
OUT = Path("../results/MISS33")
BASE = dict(BASE12, n_cohorts=len(ALL), **VARIANTS["V2"])
P_DROP = 0.15
SPEC = {"M0": dict(complete_only=True), "M1": dict(), "M2": dict(pattern_strata=True),
        "M3": dict(pattern_strata=True, completion=True)}


# ----------------------------------------------------------------------------------------------- data
def load():
    data = {}
    for c in ALL:
        d = pickle.load(open(DATA / f"{c}.pkl", "rb"))
        if len(d["patients"]) >= 10:
            data[c] = d
    return data


def trim(data, genes, sv_genes):
    for c, d in data.items():
        d["expr"] = d["expr"].reindex(columns=genes).astype(np.float32)
        if c in AUX:      # genes absent from an auxiliary study: constant -> z = 0 (rows with expression only)
            has = d["avail"]["expr"].values == 1
            d["expr"].loc[has] = d["expr"].loc[has].fillna(0.0)
        d["cna"] = d["cna"][[g for g in d["cna"].columns if g in sv_genes]]
        d["mut"] = d["mut"].loc[:, d["mut"].mean() >= 0.005]


class FullFeaturizer(JointFeaturizer):
    """Statistics (standardisation, PCA, alteration frequencies, clinical levels) on training patients that have
    expression; missing modalities -> zeros after standardisation + availability flags."""

    def fit(self, tr):
        tre = {c: idx[self.data[c]["avail"]["expr"].values[idx] == 1] for c, idx in tr.items()}
        tre = {c: v for c, v in tre.items() if len(v) >= 5}
        super().fit(tre)
        for c, idx in tr.items():     # cohorts without expression in training: neutral statistics
            if c not in self.stats:
                ref = next(iter(self.stats.values()))
                self.stats[c] = dict(mu=ref["mu"] * 0, sd=ref["sd"] * 0 + 1, imed=ref["imed"], imu=ref["imu"], isd=ref["isd"], num={})
        return self

    def transform(self, c, idx, dext=None, stats=None):
        if dext is not None:
            return super().transform(c, idx, dext=dext, stats=stats)
        d = self.data[c]; orig = d["expr"]
        d["expr"] = orig.fillna(self.stats[c]["mu"])
        try:
            D = super().transform(c, idx)
        finally:
            d["expr"] = orig
        av = d["avail"].iloc[idx][["expr", "mut", "cna"]].to_numpy(np.float32)
        miss_e = av[:, 0] == 0
        D["expr"][miss_e] = 0; D["expr_pc"][miss_e] = 0
        D["avail"] = av
        D["pattern"] = (av[:, 0] * 4 + av[:, 1] * 2 + av[:, 2]).astype(np.int64)
        return D

    def meta(self):
        m = super().meta()
        m["alt_mut_mask"] = np.r_[[k == "mut" for _, _, k in self.alt_cols], np.zeros(len(self.inst_cols), bool)]
        m["alt_cna_mask"] = np.r_[[k in ("amp", "del") for _, _, k in self.alt_cols], np.zeros(len(self.inst_cols), bool)]
        return m


# ----------------------------------------------------------------------------------------------- model
class SEBioPathMiss(SEBioPathCond):
    def __init__(self, meta, d=32, completion=False, p_drop=P_DROP, **kw):
        super().__init__(meta, d=d, **kw)
        self.completion, self.p_drop = completion, p_drop
        self.e_absent = nn.Parameter(torch.zeros(self.F))
        self.b_mut = nn.Parameter(torch.zeros(d)); self.b_cna = nn.Parameter(torch.zeros(d))
        self.register_buffer("mut_mask", torch.as_tensor(meta["alt_mut_mask"], dtype=torch.float32))
        if completion:
            n_in = meta["n_alt"] + meta["n_onehot"]; n_out = meta["n_expr"]
            self.comp = nn.Sequential(nn.Linear(n_in, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2 * n_out))
            self.rel = nn.Parameter(torch.tensor([2.0, 1.0]))          # reliability = sigmoid(a - b * mean log-variance)

    def forward(self, b, return_aux=False):
        av = b["avail"].clone()
        xe, xa = b["expr"], b["alt"]
        if self.training and self.p_drop > 0:               # modality dropout, never all omics at once
            r1, r2 = torch.rand(len(av)), torch.rand(len(av))
            de = (r1 < self.p_drop) & (av[:, 0] == 1) & ((av[:, 1] + av[:, 2]) > 0)
            dm = (r2 < self.p_drop) & (av[:, 1] == 1) & ((av[:, 0] - de.float() + av[:, 2]) > 0)
            av[de, 0] = 0; av[dm, 1] = 0
            xa = xa * (1 - dm.float()[:, None] * self.mut_mask[None, :])
        miss_e = av[:, 0] == 0
        aux = torch.zeros(())
        if self.completion:
            mu, lv = self.comp(torch.cat([xa, b["onehot"]], 1)).chunk(2, 1)
            lv = lv.clamp(-6, 6)
            ok = b["avail"][:, 0] == 1
            if ok.any():                                      # Gaussian NLL on patients whose expression is observed
                aux = (0.5 * (lv[ok] + (xe[ok] - mu[ok]) ** 2 / lv[ok].exp())).mean()
            xe = torch.where(miss_e[:, None], mu, xe)
        zc = self.enc["clin"](b["onehot"])
        cond = self.cohort_emb(b["strata"].long())
        zs = []
        for m in self.modalities:
            if m == "clin":
                z = zc
            else:
                h0 = self.enc[m].tok(xe if m == "expr" else xa)
                gam, bet = self.film[m](cond).chunk(2, dim=1)
                h0 = h0 * (1 + gam.unsqueeze(1)) + bet.unsqueeze(1)
                if m == "alt":
                    h0 = h0 + ((1 - av[:, 1])[:, None] * self.b_mut + (1 - av[:, 2])[:, None] * self.b_cna).unsqueeze(1)
                z, _ = self.enc[m].seq(h0)
            z = self.proj[m](z)
            if m == "expr":
                if self.completion:
                    r = torch.sigmoid(self.rel[0] - self.rel[1] * lv.mean(1, keepdim=True))
                    z = torch.where(miss_e[:, None], r * z + (1 - r) * self.e_absent, z)
                else:
                    z = torch.where(miss_e[:, None], self.e_absent.expand_as(z), z)
            zs.append(z)
        u = torch.cat(zs, 1)
        rsk = self.head(u * torch.sigmoid(self.se(u))).squeeze(-1)
        return (rsk, aux) if return_aux else rsk


def c_within(D, risk, key="vstrata"):
    """Pair-weighted mean of C-indices within strata (cohort x missingness pattern)."""
    s = D[key]; num, den = 0.0, 0.0
    for k in np.unique(s):
        m = s == k; t, e = D["time"][m], D["event"][m]
        npair = sum(((t > ti)).sum() for ti, ei in zip(t, e) if ei)
        if npair == 0:
            continue
        num += cindex(t, e, risk[m]) * npair; den += npair
    return num / den if den else float("nan")


def train_miss(cfg, meta, Dtr, Dval, seed=0, max_epochs=60, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    meta, Dtr = prep(meta, Dtr, cfg)
    Dv = prep_eval(cfg, Dval) if Dval is not None else None
    model = SEBioPathMiss(meta, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)
    T = to_tensors(Dtr); Tv = to_tensors(Dv) if Dv is not None else None
    n = len(Dtr["time"]); bs = cfg["batch_size"]; rng = np.random.default_rng(seed)
    best, best_ci, best_ep, wait = None, -1, 0, 0
    for ep in range(max_epochs):
        model.train(); perm = rng.permutation(n)
        for i in range(0, n, bs):
            bi = perm[i:i + bs]
            if len(bi) < 8 or T["event"][bi].sum() < 1:
                continue
            b = {k: v[bi] for k, v in T.items()}
            r, aux = model(b, return_aux=True)
            loss = strat_loss(r, dict(b, strata=b["lstrata"]), cfg["rank_weight"], cfg["margin"]) + aux
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if Dv is None:
            continue
        model.eval()
        with torch.no_grad():
            ci = c_within(Dval, model(Tv).numpy())
        if ci > best_ci + 1e-4:
            best_ci, best_ep, wait, best = ci, ep, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    if Dv is not None:
        model.load_state_dict(best)
    model.eval()
    return model, best_ci, best_ep


@torch.no_grad()
def predict_miss(model, D, cfg):
    model.eval()
    return model(to_tensors(prep_eval(cfg, D))).numpy()


def add_keys(D, pattern_strata):
    D["vstrata"] = D["strata"] * 8 + D["pattern"]
    D["lstrata"] = D["vstrata"] if pattern_strata else D["strata"].copy()
    return D


# ----------------------------------------------------------------------------------------------- baselines
def surv_y(D):
    return np.array(list(zip(D["event"].astype(bool), D["time"])), dtype=[("e", bool), ("t", float)])


def fit_select(Xtr, ytr, kind, n_pen0=0, seed=0):
    grid = [0.1, 1.0, 10.0] if kind == "cox" else [0.3, 0.1, 0.05]

    def fit(X, y, a):
        if kind == "cox":
            return CoxPHSurvivalAnalysis(alpha=a, n_iter=200).fit(X, y)
        pf = np.r_[np.full(n_pen0, 1e-3), np.ones(X.shape[1] - n_pen0)]
        return CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a], penalty_factor=pf, max_iter=20000).fit(X, y)
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    sc = []
    for a in grid:
        v = []
        for it, iv in skf.split(Xtr, ytr["e"]):
            try:
                v.append(cindex(ytr["t"][iv], ytr["e"][iv], fit(Xtr[it], ytr[it], a).predict(Xtr[iv])))
            except Exception:
                v.append(0.5)
        sc.append(np.nanmean(v))
    order = [grid[int(np.argmax(sc))]] + sorted(grid, reverse=(kind != "cox")) + [10.0]
    for a in order:
        try:
            return fit(Xtr, ytr, a), a
        except Exception:
            continue
    return None, None


def baselines(Dtr_c, Dte_c):
    keep = Dtr_c["onehot"].std(0) > 0
    pat = lambda D: np.eye(8, dtype=np.float32)[D["pattern"]]
    v = Dtr_c["expr"][Dtr_c["avail"][:, 0] == 1].var(0) if (Dtr_c["avail"][:, 0] == 1).sum() > 5 else Dtr_c["expr"].var(0)
    top = np.argsort(-v)[:1000]
    X = {"CoxPH age+stage(+grade)": (lambda D: D["num"][:, :3], "cox", 0),
         "CoxPH clinical": (lambda D: D["onehot"][:, keep], "cox", 0),
         "CoxNet multimodal": (lambda D: np.concatenate([D["onehot"][:, keep], D["expr"][:, top], D["alt"]], 1), "net", int(keep.sum())),
         "S: missingness pattern only": (pat, "cox", 0)}
    out = {}
    ytr = surv_y(Dtr_c)
    for k, (f, kind, n0) in X.items():
        Xtr, Xte = f(Dtr_c), f(Dte_c)
        if k.startswith("S:"):
            cols = Xtr.std(0) > 0
            if cols.sum() == 0:
                out[k] = np.zeros(len(Dte_c["time"])); continue
            Xtr, Xte = Xtr[:, cols], Xte[:, cols]
        m, _ = fit_select(Xtr, ytr, kind, n0)
        out[k] = m.predict(Xte) if m is not None else np.zeros(len(Dte_c["time"]))
    return out


# ----------------------------------------------------------------------------------------------- one fold
def by_stratum(D, k):
    return subset(D, np.where(D["strata"] == k)[0])


def run_fold(f, variants, data, folds, jf, out_dir):
    tr = {c: (folds[c][f][0] if c in TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
    te = {c: folds[c][f][1] for c in TARGETS}
    jf.fit(tr); meta = jf.meta()
    D12 = cat([jf.transform(c, tr[c]) for c in TARGETS]); Daux = cat([jf.transform(c, tr[c]) for c in data if c in AUX])
    Dte = {c: jf.transform(c, te[c]) for c in TARGETS}
    pb = out_dir / "baselines" / f"fold{f}.json"
    if not pb.exists():
        pb.parent.mkdir(parents=True, exist_ok=True); t0 = time.time(); res = {}
        for k, c in enumerate(TARGETS):
            res[c] = dict(test_idx=te[c].tolist(), risks={m: r.tolist() for m, r in baselines(by_stratum(D12, k), Dte[c]).items()})
        json.dump(res, open(pb, "w")); print(f"fold {f} baselines ({time.time() - t0:.0f}s)", flush=True)
    for v in variants:
        p = out_dir / v / f"fold{f}.json"
        if p.exists():
            print(f"fold {f} {v}: already done"); continue
        p.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
        sp = SPEC[v]
        if sp.get("complete_only"):
            keep = lambda D: subset(D, np.where(D["avail"].min(1) == 1)[0])
            jf0 = FullFeaturizer({c: data[c] for c in TARGETS}); jf0.expr_genes, jf0.expr_idx = jf.expr_genes, jf.expr_idx
            jf0.data = data
            trc = {c: idx[data[c]["avail"].values[idx].min(1) == 1] for c, idx in tr.items()}
            jf0.fit(trc); meta_v = jf0.meta()
            A12 = cat([jf0.transform(c, trc[c]) for c in TARGETS]); Aaux = cat([jf0.transform(c, trc[c]) for c in data if c in AUX and len(trc[c])])
            Ate = {c: jf0.transform(c, te[c]) for c in TARGETS}
            pdrop = 0.0
        else:
            meta_v, A12, Aaux, Ate, pdrop = meta, D12, Daux, Dte, P_DROP
        for D in [A12, Aaux] + list(Ate.values()):
            add_keys(D, sp.get("pattern_strata", False))
        strat = A12["strata"] * 2 + A12["event"].astype(int)
        skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)
        scores = []
        for cfg0 in GRID:
            cfg = {**BASE, **cfg0, "completion": sp.get("completion", False), "p_drop": pdrop}
            cis, eps = [], []
            for itr, iva in skf.split(strat, strat):
                _, ci, ep = train_miss(cfg, meta_v, cat([subset(A12, itr), Aaux]), subset(A12, iva), seed=0, max_epochs=MAX_EPOCHS, patience=PATIENCE)
                cis.append(ci); eps.append(ep)
            scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg))
        inner, n_ep, cfg = max(scores, key=lambda s: s[0]); n_ep = max(n_ep, 3)
        Dtr = cat([A12, Aaux]); rs = {c: [] for c in TARGETS}
        for s in SEEDS:
            m, _, _ = train_miss(cfg, meta_v, Dtr, None, seed=s, max_epochs=n_ep)
            for k, c in enumerate(TARGETS):
                rtr = predict_miss(m, by_stratum(A12, k), cfg); mu, sd = rtr.mean(), rtr.std() + 1e-8
                rs[c].append((predict_miss(m, Ate[c], cfg) - mu) / sd)
        o = dict(variant=v, fold=f, cfg=cfg, n_epochs=n_ep, inner_best=inner, inner_scores=[(a, b) for a, b, _ in scores],
                 n_train=int(len(Dtr["time"])), seconds=round(time.time() - t0),
                 cohorts={c: dict(test_idx=te[c].tolist(), risk=np.mean(rs[c], 0).tolist()) for c in TARGETS})
        json.dump(o, open(p, "w"))
        print(f"fold {f} {v} ({o['seconds']}s, inner {inner:.4f}, d={cfg['d']}, ep={n_ep}, n_train={o['n_train']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["M1", "M2", "M0", "M3"])
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(N_OUTER)))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    data = load()
    joint_cv.COHORTS = ALL
    folds = {}
    for c in TARGETS:
        L = data[c]["labels"]; inc = (data[c]["avail"].min(1) == 0).values.astype(int)
        y = L["os_event"].values.astype(int) * 2 + inc
        folds[c] = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED).split(y, y))
    jf = FullFeaturizer({c: data[c] for c in TARGETS})
    trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v))
    jf.data = data
    out_dir = OUT
    if a.smoke:
        global GRID, SEEDS, MAX_EPOCHS
        GRID, SEEDS, MAX_EPOCHS = GRID[:1], SEEDS[:1], 2
        out_dir = Path("../results/MISS33_smoke")
    json.dump({c: [x[1].tolist() for x in folds[c]] for c in TARGETS}, open(Path(str(out_dir)).with_suffix("") .parent / (out_dir.name + "_folds.json"), "w"))
    print(f"patients: {sum(len(d['patients']) for d in data.values())} in {len(data)} studies", flush=True)
    for f in a.folds:
        run_fold(f, a.variants, data, folds, jf, out_dir)


if __name__ == "__main__":
    main()
