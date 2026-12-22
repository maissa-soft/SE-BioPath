"""
07 - Proposed improvement: pan-gynecologic JOINT training of SE-BioPath (BRCA + UCEC + CESC + OV).

Motivation : per-cohort training gives the omics encoders only 160-785 patients ; the four cohorts share the
same molecular vocabulary (Hallmark / oncogenic pathways). Training one model on the union of the training
folds (~1,560 patients) lets the encoders learn from 4x more data, while
  * expression is z-scored WITHIN each cohort (fit on that cohort's training fold) -> no tissue/batch shift,
  * the Cox partial likelihood is STRATIFIED by cohort (risk sets never mix cohorts),
  * the cohort is a clinical token, so cohort-specific effects remain possible,
  * evaluation is per cohort, on exactly the same outer test folds as run_cv.py (seed 2024).

Usage : python joint_cv.py            Output: results/JOINT/SE-BioPath_joint.json (+ per-cohort entries)
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

from train_utils import cindex, cindex_strat, predict, subset, train_model

COHORTS = ["BRCA", "UCEC", "CESC", "OV"]
OUTER_SEED, N_OUTER, N_INNER = 2024, 5, 3
SEEDS = [42, 123, 456, 789, 2024]
MAX_EPOCHS, PATIENCE = 60, 10
N_PC = 4
GRID = [
    dict(expr_mode="pca", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3),
    dict(expr_mode="pca", d=64, n_layers=1, dropout=0.3, input_dropout=0.2, wd=1e-2, lr=5e-4),
    dict(expr_mode="genes", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3),
]
BASE = dict(rank_weight=0.5, margin=0.1, batch_size=256)
NUM = ["age", "stage", "grade", "T", "N", "M"]
CAT = ["cohort", "histology", "ER", "PR", "HER2"]


class JointFeaturizer:
    def __init__(self, data, external=None, mut_whitelist=None, inst_cols=None):
        """external: list of extra datasets whose genes must also be available (external validation) ;
        mut_whitelist: genes measurable by the external panel ; inst_cols: instability scores kept."""
        self.data = data
        self.mut_whitelist = set(mut_whitelist) if mut_whitelist is not None else None
        self.inst_cols = inst_cols or ["log_TMB", "MSI_MANTIS", "MSI_SENSOR", "ANEUPLOIDY", "FGA"]
        ref = next(iter(data.values()))
        sv = ref["sanchez_vega"]; hall = ref["hallmark"]
        allsets = list(data.values()) + list(external or [])
        common = set.intersection(*[set(d["expr"].columns[d["expr"].std() > 1e-3]) for d in allsets])
        self.expr_sets = {k.replace("HALLMARK_", ""): [g for g in v if g in common] for k, v in hall.items()}
        self.expr_genes = sorted(set(g for v in self.expr_sets.values() for g in v))
        pos = {g: i for i, g in enumerate(self.expr_genes)}
        self.expr_idx = {k: np.array([pos[g] for g in v]) for k, v in self.expr_sets.items()}
        self.sv = sv

    def fit(self, tr):                                   # tr: dict cohort -> train indices
        self.stats = {}
        Zs, muts, cnas = [], [], []
        for c, idx in tr.items():
            d = self.data[c]
            ex = d["expr"].iloc[idx][self.expr_genes]
            mu, sd = ex.mean(), ex.std().replace(0, 1)
            inst = d["instab"].iloc[idx][self.inst_cols]; med = inst.median().fillna(0); f = inst.fillna(med)   # all-missing score (LAML MSI) -> 0
            cl = d["clin"].iloc[idx]
            nm = {v: (cl[v].median(), cl[v].fillna(cl[v].median()).mean(), cl[v].fillna(cl[v].median()).std() or 1.0)
                  for v in NUM if v in cl and cl[v].notna().mean() > 0.6}
            self.stats[c] = dict(mu=mu, sd=sd, imed=med, imu=f.mean(), isd=f.std().replace(0, 1).fillna(1), num=nm)
            Zs.append(((ex - mu) / sd).clip(-6, 6).to_numpy(np.float32))
            muts.append(d["mut"].iloc[idx]); cnas.append(d["cna"].iloc[idx])
        Z = np.concatenate(Zs)
        self.pcas = {k: PCA(N_PC, random_state=0).fit(Z[:, ix]) for k, ix in self.expr_idx.items()}
        self.pcsd = {k: self.pcas[k].transform(Z[:, ix]).std(0) + 1e-6 for k, ix in self.expr_idx.items()}
        mut = pd.concat(muts).fillna(0); cna = pd.concat(cnas).fillna(0)
        sv_genes = set(g for v in self.sv.values() for g in v)
        cols = []
        okmut = (lambda g: True) if self.mut_whitelist is None else (lambda g: g in self.mut_whitelist)
        for p, genes in self.sv.items():
            for g in genes:
                if g in mut and okmut(g) and mut[g].mean() >= 0.01: cols.append((p, g, "mut"))
                if g in cna and (cna[g] >= 2).mean() >= 0.01: cols.append((p, g, "amp"))
                if g in cna and (cna[g] <= -2).mean() >= 0.01: cols.append((p, g, "del"))
        fr = mut.mean().sort_values(ascending=False)
        for g in [g for g in fr.index if g not in sv_genes and okmut(g)][:50]:
            cols.append(("RECURRENT_TOPK", g, "mut"))
        self.alt_cols = cols
        toks = list(dict.fromkeys(c[0] for c in cols))
        self.alt_idx = {t: np.array([i for i, c in enumerate(cols) if c[0] == t]) for t in toks}
        self.alt_idx["GENOMIC_INSTABILITY"] = np.arange(len(cols), len(cols) + len(self.inst_cols))
        # clinical levels
        allcl = pd.concat([self.data[c]["clin"].iloc[idx].assign(cohort=c) for c, idx in tr.items()])
        self.levels = {}
        for v in CAT:
            x = self.cat_series(allcl, v)
            vc = x.value_counts()
            self.levels[v] = [l for l in vc.index if vc[l] >= 5 and l != "missing"] + ["rare", "missing"]
        return self

    @staticmethod
    def cat_series(cl, v):
        if v == "cohort":
            return cl["cohort"].astype(str)
        if v == "histology":
            return (cl["cohort"] + ":" + cl[v].astype(str)).where(cl[v].notna(), "missing") if v in cl else pd.Series("missing", index=cl.index)
        return cl[v].astype(str).where(cl[v].notna(), "missing") if v in cl else pd.Series("NA_" + cl["cohort"], index=cl.index)

    def external_stats(self, dext, as_cohort):
        """Label-free within-cohort standardisation of omics for an external cohort ; clinical units keep the
        training statistics of the matching TCGA cohort (same units: years, stage, T, N)."""
        ex = dext["expr"][self.expr_genes]; inst = dext["instab"][self.inst_cols]
        med = inst.median().fillna(0); f = inst.fillna(med)
        return dict(mu=ex.mean(), sd=ex.std().replace(0, 1), imed=med, imu=f.mean(), isd=f.std().replace(0, 1).fillna(1),
                    num=self.stats[as_cohort]["num"] if as_cohort in self.stats else {})

    def transform(self, c, idx, dext=None, stats=None):
        d, st = (self.data[c], self.stats[c]) if dext is None else (dext, stats)
        ex = d["expr"].iloc[idx][self.expr_genes]
        Xe = ((ex - st["mu"]) / st["sd"]).clip(-6, 6).to_numpy(np.float32)
        Xpc = np.concatenate([self.pcas[k].transform(Xe[:, ix]) / self.pcsd[k] for k, ix in self.expr_idx.items()], 1)
        mut, cna = d["mut"].iloc[idx], d["cna"].iloc[idx]
        A = np.zeros((len(idx), len(self.alt_cols)), np.float32)
        for j, (_, g, k) in enumerate(self.alt_cols):
            if k == "mut" and g in mut: A[:, j] = mut[g].values
            elif k == "amp" and g in cna: A[:, j] = (cna[g] >= 2).values
            elif k == "del" and g in cna: A[:, j] = (cna[g] <= -2).values
        inst = ((d["instab"].iloc[idx][self.inst_cols].fillna(st["imed"]) - st["imu"]) / st["isd"]).clip(-6, 6).to_numpy(np.float32)
        cl = d["clin"].iloc[idx].assign(cohort=c)
        Xn, Xc = [], []
        for v in NUM:
            if v in st["num"]:
                med, mu, sd = st["num"][v]
                Xn.append(((cl[v].fillna(med) - mu) / sd).values); Xc.append(cl[v].isna().astype(int).values)
            else:
                Xn.append(np.zeros(len(idx))); Xc.append(np.full(len(idx), 2))      # 2 = not applicable
        for v in CAT:
            s = self.cat_series(cl, v); lev = self.levels[v]
            s = s.where(s.isin(lev), "rare")
            Xc.append(s.map({l: i for i, l in enumerate(lev)}).values)
        lab = d["labels"].iloc[idx]
        return dict(expr=Xe, expr_pc=np.clip(Xpc, -6, 6).astype(np.float32), alt=np.concatenate([A, inst], 1),
                    num=np.stack(Xn, 1).astype(np.float32), cat=np.stack(Xc, 1).astype(np.int64),
                    onehot=self.onehot(np.stack(Xn, 1), np.stack(Xc, 1)),
                    time=lab["os_time"].to_numpy(np.float32), event=lab["os_event"].to_numpy(np.float32),
                    strata=np.full(len(idx), COHORTS.index(c), np.int64))

    def onehot(self, Xn, Xc):
        """Linear design matrix for the clinical skip path (standardised numerics + one-hot categoricals)."""
        cards = [3] * len(NUM) + [len(self.levels[v]) for v in CAT]
        parts = [Xn.astype(np.float32)] + [np.eye(k, dtype=np.float32)[Xc[:, j]][:, :-1] for j, k in enumerate(cards)]
        return np.concatenate(parts, 1)

    def meta(self):
        return dict(expr_sets=list(self.expr_idx.values()), expr_names=list(self.expr_idx.keys()),
                    alt_sets=list(self.alt_idx.values()), alt_names=list(self.alt_idx.keys()),
                    n_num=len(NUM), cat_cards=[3] * len(NUM) + [len(self.levels[v]) for v in CAT],
                    clin_names=NUM + [v + "__missing" for v in NUM] + CAT,
                    n_expr=len(self.expr_genes), n_alt=len(self.alt_cols) + len(self.inst_cols),
                    n_onehot=len(NUM) + sum(k - 1 for k in [3] * len(NUM) + [len(self.levels[v]) for v in CAT]),
                    pc_sets=[np.arange(i * N_PC, (i + 1) * N_PC) for i in range(len(self.expr_idx))],
                    n_pc_total=N_PC * len(self.expr_idx))


def cat(Ds):
    return {k: np.concatenate([D[k] for D in Ds]) for k in Ds[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion", default="se", choices=["se", "clin_skip"])
    ap.add_argument("--endpoint", default="os", choices=["os", "pfs", "dss"])
    ap.add_argument("--clin", default="ft", choices=["ft", "linear"])
    a = ap.parse_args()
    global BASE
    BASE = dict(BASE, fusion=a.fusion, clin_encoder=a.clin)
    tag = ("" if a.fusion == "se" else "_clinskip") + ("" if a.endpoint == "os" else "_" + a.endpoint.upper()) + ("" if a.clin == "ft" else "_linclin")
    data = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb")) for c in COHORTS}
    if a.endpoint != "os":        # secondary endpoints (PFS: more events ; DSS: cancer deaths only)
        from run_cv import swap_endpoint
        for c, d in data.items():
            swap_endpoint(d, a.endpoint)
    folds = {c: list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED)
                     .split(d["labels"]["os_event"].values, d["labels"]["os_event"].values)) for c, d in data.items()}
    jf = JointFeaturizer(data)
    out = Path(f"../results/JOINT{tag}"); out.mkdir(parents=True, exist_ok=True)
    mname = "SE-BioPath (joint pan-gyn)" + (" + clinical skip" if a.fusion == "clin_skip" else "") + ("" if a.endpoint == "os" else f" [{a.endpoint.upper()}]") + (" [linear clinical]" if a.clin == "linear" else "")
    res = {c: dict(model=mname, cohort=c, folds=[], oof_risk=[None] * len(data[c]["patients"]),
                   oof_group=[None] * len(data[c]["patients"]), extras={}) for c in COHORTS}
    for f in range(N_OUTER):
        t0 = time.time()
        tr = {c: folds[c][f][0] for c in COHORTS}
        jf.fit(tr); meta = jf.meta()
        Dtr = cat([jf.transform(c, tr[c]) for c in COHORTS])
        Dte = {c: jf.transform(c, folds[c][f][1]) for c in COHORTS}
        strat_ev = Dtr["strata"] * 2 + Dtr["event"].astype(int)
        skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)
        scores = []
        for cfg0 in GRID:
            cfg = {**BASE, **cfg0}
            cis, eps = [], []
            for itr, iva in skf.split(strat_ev, strat_ev):
                _, ci, ep = train_model("sebiopath", cfg, meta, subset(Dtr, itr), subset(Dtr, iva), seed=0,
                                        max_epochs=MAX_EPOCHS, patience=PATIENCE)
                cis.append(ci); eps.append(ep)
            scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg))
        sc, n_ep, cfg = max(scores, key=lambda s: s[0]); n_ep = max(n_ep, 3)
        rte = {c: [] for c in COHORTS}; rtr_all = []
        gates = {c: [] for c in COHORTS}
        for s in SEEDS:
            m, _, _ = train_model("sebiopath", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
            rtr = predict(m, Dtr, cfg=cfg)
            # standardise per cohort on the training predictions (risk scales are cohort-specific under stratified Cox)
            stats = {k: (rtr[Dtr["strata"] == k].mean(), rtr[Dtr["strata"] == k].std() + 1e-8) for k in range(len(COHORTS))}
            rtr_all.append(np.array([(r - stats[k][0]) / stats[k][1] for r, k in zip(rtr, Dtr["strata"])]))
            for c in COHORTS:
                k = COHORTS.index(c)
                r, ex = predict(m, Dte[c], extras=True, cfg=cfg)
                rte[c].append((r - stats[k][0]) / stats[k][1]); gates[c].append(ex["gate_pct"].numpy())
        rtr_m = np.mean(rtr_all, 0)
        msg = []
        for c in COHORTS:
            k = COHORTS.index(c); te = folds[c][f][1]
            r = np.mean(rte[c], 0)
            thr = float(np.median(rtr_m[Dtr["strata"] == k]))
            ci = cindex(Dte[c]["time"], Dte[c]["event"], r)
            g = np.mean(gates[c], 0)
            for j, i in enumerate(te):
                res[c]["oof_risk"][i] = float(r[j]); res[c]["oof_group"][i] = int(r[j] > thr)
                res[c]["extras"][int(i)] = dict(gate_pct=dict(zip(["expr", "alt", "clin"], g[j].round(3).tolist())))
            res[c]["folds"].append(dict(fold=f, cindex=ci, cindex_single_seeds=[cindex(Dte[c]["time"], Dte[c]["event"], x) for x in rte[c]],
                                        n_epochs=n_ep, cfg=cfg, inner_scores=[(a, b) for a, b, _ in scores], threshold=thr))
            msg.append(f"{c}={ci:.3f}")
        print(f"fold {f}: {' '.join(msg)} | cfg {cfg['expr_mode']}-d{cfg['d']} ep={n_ep} | {time.time() - t0:.0f}s", flush=True)
    for c in COHORTS:
        cis = [x["cindex"] for x in res[c]["folds"]]
        res[c]["mean"], res[c]["std"] = float(np.mean(cis)), float(np.std(cis, ddof=1))
        json.dump(res[c], open(out / f"{c}.json", "w"))
        print(f"[JOINT{tag}] {c}: {res[c]['mean']:.4f} ± {res[c]['std']:.4f}")


if __name__ == "__main__":
    main()
