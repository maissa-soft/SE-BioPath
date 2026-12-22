"""
06 - Nested cross-validation for SE-BioPath, ablations and baselines (single source of truth for all numbers).

Outer loop : 5-fold stratified on the event indicator (seed 2024). The outer test fold is used ONCE, for
             the final prediction ; it never drives early stopping, hyper-parameters or feature selection.
Inner loop : 3-fold CV on the outer-training part -> (i) hyper-parameter configuration (grid),
             (ii) number of epochs (median best epoch of the chosen config + 1).
Final      : model re-trained on the whole outer-training part for that number of epochs, with several
             seeds ; the ensemble risk is the mean of per-seed risks standardised on the training predictions.
KM groups  : threshold = median of the ensemble risk ON THE TRAINING PART of each fold (no pooled-scale issue).

Usage : python run_cv.py --cohort OV [--only name1 name2]
Output: results/<cohort>/<model>.json
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis

from features import FoldFeaturizer
from train_utils import cindex, make_meta, predict, subset, train_model

OUTER_SEED, N_OUTER, N_INNER = 2024, 5, 3
SEEDS = [42, 123, 456]
MAX_EPOCHS, PATIENCE = 60, 10

GRID_TRANSFORMER = [   # expr_mode: 'genes' = token projection over all genes (paper eq.1) ; 'pca' = pathway-activity tokens
    dict(expr_mode="genes", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3),
    dict(expr_mode="genes", d=16, n_layers=1, dropout=0.4, input_dropout=0.3, wd=1e-2, lr=5e-4),
    dict(expr_mode="pca", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3),
    dict(expr_mode="pca", d=16, n_layers=1, dropout=0.3, input_dropout=0.2, wd=1e-2, lr=5e-4),
]
GRID_MLP = [dict(hidden=128, dropout=0.5, wd=1e-4, lr=1e-3), dict(hidden=64, dropout=0.5, wd=1e-2, lr=5e-4)]
BASE = dict(rank_weight=0.5, margin=0.1, batch_size=128)

# name -> (model class key, cfg overrides, grid, meta transform, n_seeds)
VARIANTS = {
    "SE-BioPath":               ("sebiopath", {}, GRID_TRANSFORMER, None, 3),
    "SE-BioPath + clinical skip": ("sebiopath", dict(fusion="clin_skip"), "main", None, 3),
    "Abl: w/o rank loss":       ("sebiopath", dict(rank_weight=0.0), "main", None, 2),
    "Abl: w/o SE (concat)":     ("sebiopath", dict(fusion="concat"), "main", None, 2),
    "Abl: random pathways":     ("sebiopath", {}, "main", "random", 2),
    "Abl: single flat token":   ("sebiopath", {}, "main", "flat", 2),
    "Abl: Transformer->MLP":    ("sebiopath", dict(mixing=False), "main", None, 2),
    "Uni: clinical":            ("sebiopath", dict(modalities=("clin",)), "main", None, 2),
    "Uni: expression":          ("sebiopath", dict(modalities=("expr",)), "main", None, 2),
    "Uni: alterations":         ("sebiopath", dict(modalities=("alt",)), "main", None, 2),
    "Bi: expr + clin":          ("sebiopath", dict(modalities=("expr", "clin")), "main", None, 2),
    "Bi: alt + clin":           ("sebiopath", dict(modalities=("alt", "clin")), "main", None, 2),
    "Bi: expr + alt":           ("sebiopath", dict(modalities=("expr", "alt")), "main", None, 2),
    "Unweighted MM-Transformer": ("unweighted_transformer", {}, GRID_TRANSFORMER, None, 3),
    "DeepSurv (early concat)":  ("deepsurv_concat", {}, GRID_MLP, None, 3),
    "PathwaySparseNet (P-NET-like)": ("pathway_sparse", {}, GRID_MLP, None, 3),
}
CLASSIC = ["CoxPH age+stage+grade", "CoxPH clinical", "CoxNet multimodal", "RSF multimodal"]


def swap_endpoint(d, ep):
    L = d["labels"]; t, e = f"{ep}_time", f"{ep}_event"
    keep = np.where((L[t].notna() & L[e].notna() & (L[t] > 0)).values)[0]
    for k in ["expr", "mut", "cna", "instab", "clin"]:
        d[k] = d[k].iloc[keep]
    d["labels"] = L.iloc[keep].assign(os_time=L[t].iloc[keep], os_event=L[e].iloc[keep])
    d["patients"] = list(np.array(d["patients"])[keep])
    return d


def fold_data(fz, idx):
    D = fz.transform(idx)
    D["onehot"] = fz.clinical_onehot(idx)
    return D


def transform_meta(meta, how, rng):
    m = dict(meta)
    if how == "random":       # same token sizes, random genes (expression: done in the featurizer) -> tests the prior itself
        m["alt_sets"] = [np.sort(rng.choice(meta["n_alt"], len(s), replace=False)) for s in meta["alt_sets"]]
    elif how == "flat":       # no pathway structure: one token per omics modality
        m["expr_sets"] = [np.arange(meta["n_expr"])]
        m["pc_sets"] = [np.arange(meta["n_pc_total"])]
        m["alt_sets"] = [np.arange(meta["n_alt"])]
    return m


def inner_select(key, grid, over, meta, Dtr, ev_tr):
    """Returns (best cfg, n_epochs, inner scores)."""
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)
    scores = []
    for cfg0 in grid:
        cfg = {**BASE, **cfg0, **over}
        cis, eps = [], []
        for itr, iva in skf.split(ev_tr, ev_tr):
            _, ci, ep = train_model(key, cfg, meta, subset(Dtr, itr), subset(Dtr, iva), seed=0,
                                    max_epochs=MAX_EPOCHS, patience=PATIENCE)
            cis.append(ci); eps.append(ep)
        scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg))
    best = max(scores, key=lambda s: s[0])
    return best[2], max(best[1], 3), [(s[0], s[1]) for s in scores]


def run_nn(name, d, folds, outdir, main_cfgs):
    key, over, grid, mt, n_seeds = VARIANTS[name]
    ev = d["labels"]["os_event"].values
    res = dict(model=name, folds=[], oof_risk=[None] * len(ev), oof_group=[None] * len(ev))
    extras_all = {}
    for f, (tr, te) in enumerate(folds):
        t0 = time.time()
        fz = FoldFeaturizer(d, random_seed=(1000 + f) if mt == "random" else None).fit(tr)
        meta = make_meta(fz)
        Dtr, Dte = fold_data(fz, tr), fold_data(fz, te)
        meta["n_onehot"] = Dtr["onehot"].shape[1]
        meta = transform_meta(meta, mt, np.random.default_rng(f))
        g = [main_cfgs[f]["cfg0"]] if grid == "main" else grid
        cfg, n_ep, inner = inner_select(key, g, over, meta, Dtr, ev[tr])
        risks_te, risks_tr, ex_list = [], [], []
        for s in SEEDS[:n_seeds]:
            m, _, _ = train_model(key, cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
            rtr = predict(m, Dtr, cfg=cfg)
            mu, sd = rtr.mean(), rtr.std() + 1e-8
            if key == "sebiopath":
                rte, ex = predict(m, Dte, extras=True, cfg=cfg)
                ex_list.append(ex)
                if name == "SE-BioPath":
                    p = outdir / "models"; p.mkdir(exist_ok=True)
                    torch.save(dict(state=m.state_dict(), cfg=cfg, meta=meta), p / f"fold{f}_seed{s}.pt")
            else:
                rte = predict(m, Dte, cfg=cfg)
            risks_te.append((rte - mu) / sd); risks_tr.append((rtr - mu) / sd)
        rte, rtr = np.mean(risks_te, 0), np.mean(risks_tr, 0)
        thr = float(np.median(rtr))
        ci = cindex(Dte["time"], Dte["event"], rte)
        ci_seeds = [cindex(Dte["time"], Dte["event"], r) for r in risks_te]
        for j, i in enumerate(te):
            res["oof_risk"][i] = float(rte[j]); res["oof_group"][i] = int(rte[j] > thr)
        res["folds"].append(dict(fold=f, cindex=ci, cindex_single_seeds=ci_seeds, n_epochs=n_ep,
                                 cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                                 inner_scores=inner, threshold=thr, seconds=round(time.time() - t0)))
        if name == "SE-BioPath":
            main_cfgs[f] = dict(cfg0={k: v for k, v in cfg.items() if k in GRID_TRANSFORMER[0]})
        if ex_list and "gate_pct" in ex_list[0]:
            mods = list(ex_list[0]["alpha"].keys())
            gp = np.mean([e["gate_pct"].numpy() for e in ex_list], 0)
            en = np.mean([e["energy_pct"].numpy() for e in ex_list], 0)
            for j, i in enumerate(te):
                extras_all[int(i)] = dict(gate_pct=dict(zip(mods, gp[j].round(3).tolist())),
                                          energy_pct=dict(zip(mods, en[j].round(3).tolist())))
            if name == "SE-BioPath":
                for m_ in mods:
                    al = np.mean([e["alpha"][m_].numpy() for e in ex_list], 0)
                    names = meta["expr_names"] if m_ == "expr" else meta["alt_names"] if m_ == "alt" else meta["clin_names"]
                    sa = []
                    for e in ex_list:
                        A = e["self_attn"][m_]
                        if A:
                            sa.append(A[-1].numpy().mean(1).mean(1))    # eq.15: mean over heads & query tokens
                    sa = np.mean(sa, 0) if sa else None
                    for j, i in enumerate(te):
                        extras_all[int(i)].setdefault("pool_attention", {})[m_] = dict(zip(names, al[j].round(5).tolist()))
                        if sa is not None:
                            extras_all[int(i)].setdefault("self_attention_in", {})[m_] = dict(zip(names, sa[j].round(5).tolist()))
        print(f"   [{name}] fold {f}: C={ci:.4f} (seeds {np.round(ci_seeds, 3).tolist()}) ep={n_ep} cfg={ {k: cfg[k] for k in ('d', 'hidden') if k in cfg} } {time.time() - t0:.0f}s", flush=True)
    cis = [x["cindex"] for x in res["folds"]]
    res["mean"], res["std"] = float(np.mean(cis)), float(np.std(cis, ddof=1))
    res["extras"] = extras_all
    return res


def run_classic(name, d, folds):
    ev = d["labels"]["os_event"].values
    res = dict(model=name, folds=[], oof_risk=[None] * len(ev), oof_group=[None] * len(ev))
    for f, (tr, te) in enumerate(folds):
        fz = FoldFeaturizer(d, clinical_set=("full" if name == "CoxPH clinical" else "core")).fit(tr)
        Dtr, Dte = fold_data(fz, tr), fold_data(fz, te)
        y = lambda D: np.array(list(zip(D["event"].astype(bool), D["time"])), dtype=[("e", bool), ("t", float)])
        ytr = y(Dtr)
        if name.startswith("CoxPH"):
            Xtr, Xte = Dtr["onehot"], Dte["onehot"]
            if name == "CoxPH age+stage+grade":
                keep = [j for j, v in enumerate(fz.num_vars) if v in ("age", "stage", "grade")]
                Xtr, Xte = Dtr["num"][:, keep], Dte["num"][:, keep]
            def fit(X, yy, a): return CoxPHSurvivalAnalysis(alpha=a, n_iter=200).fit(X, yy)
            grid = [0.1, 1.0, 10.0]
        elif name == "CoxNet multimodal":
            v = Dtr["expr"].var(0); top = np.argsort(-v)[:1000]
            Xtr = np.concatenate([Dtr["onehot"], Dtr["expr"][:, top], Dtr["alt"]], 1)
            Xte = np.concatenate([Dte["onehot"], Dte["expr"][:, top], Dte["alt"]], 1)
            pf = np.r_[np.zeros(Dtr["onehot"].shape[1]) + 1e-3, np.ones(Xtr.shape[1] - Dtr["onehot"].shape[1])]
            def fit(X, yy, a): return CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a], penalty_factor=pf, max_iter=20000).fit(X, yy)
            grid = [0.3, 0.1, 0.05, 0.02]
        else:
            pca = PCA(32, random_state=0).fit(Dtr["expr"])
            Xtr = np.concatenate([Dtr["onehot"], pca.transform(Dtr["expr"]), Dtr["alt"]], 1)
            Xte = np.concatenate([Dte["onehot"], pca.transform(Dte["expr"]), Dte["alt"]], 1)
            def fit(X, yy, a): return RandomSurvivalForest(n_estimators=300, min_samples_leaf=a, max_features="sqrt", n_jobs=1, random_state=0).fit(X, yy)
            grid = [5, 15, 30]
        skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)
        sc = []
        for a in grid:
            cs = []
            for itr, iva in skf.split(ev[tr], ev[tr]):
                try:
                    m = fit(Xtr[itr], ytr[itr], a)
                    cs.append(cindex(Dtr["time"][iva], Dtr["event"][iva], m.predict(Xtr[iva])))
                except Exception:
                    cs.append(0.5)
            sc.append(np.mean(cs))
        a = grid[int(np.argmax(sc))]
        m = None
        for a_try in [a] + sorted([g for g in grid if g > a]) + [1.0, 3.0, 10.0]:   # stronger penalty if numerically unstable
            try:
                m = fit(Xtr, ytr, a_try); a = a_try; break
            except ArithmeticError:
                continue
        rte, rtr = m.predict(Xte), m.predict(Xtr)
        thr = float(np.median(rtr))
        ci = cindex(Dte["time"], Dte["event"], rte)
        for j, i in enumerate(te):
            res["oof_risk"][i] = float(rte[j]); res["oof_group"][i] = int(rte[j] > thr)
        res["folds"].append(dict(fold=f, cindex=ci, hyper=a, inner_scores=[float(s) for s in sc], threshold=thr))
        print(f"   [{name}] fold {f}: C={ci:.4f} hyper={a}", flush=True)
    cis = [x["cindex"] for x in res["folds"]]
    res["mean"], res["std"] = float(np.mean(cis)), float(np.std(cis, ddof=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--endpoint", default="os", choices=["os", "pfs", "dss"])
    a = ap.parse_args()
    d = pickle.load(open(f"../data/processed/{a.cohort}.pkl", "rb"))
    if a.endpoint != "os":        # secondary endpoints (same code path: labels swapped before any split)
        swap_endpoint(d, a.endpoint)
    outdir = Path(f"../results{'' if a.endpoint == 'os' else '_' + a.endpoint.upper()}/{a.cohort}"); outdir.mkdir(parents=True, exist_ok=True)
    ev = d["labels"]["os_event"].values
    folds = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED).split(ev, ev))
    json.dump(dict(patients=d["patients"], folds=[te.tolist() for _, te in folds],
                   time=d["labels"]["os_time"].tolist(), event=ev.tolist(), steps=d["steps"]),
              open(outdir / "_split.json", "w"))
    fz = FoldFeaturizer(d).fit(folds[0][0])
    json.dump(fz.summary(), open(outdir / "_features_fold0.json", "w"), indent=1)
    names = a.only or (CLASSIC + list(VARIANTS))
    main_cfgs = {}
    mp = outdir / "SE-BioPath.json"
    if mp.exists():
        for fo in json.load(open(mp))["folds"]:
            main_cfgs[fo["fold"]] = dict(cfg0={k: v for k, v in fo["cfg"].items() if k in GRID_TRANSFORMER[0]})
    for n in names:
        p = outdir / (n.replace(" ", "_").replace("/", "-").replace(">", "") + ".json")
        if n == "SE-BioPath":
            p = mp
        if p.exists():
            print(f"[{a.cohort}] {n} already done"); continue
        t = time.time()
        r = run_classic(n, d, folds) if n in CLASSIC else run_nn(n, d, folds, outdir, main_cfgs)
        r["cohort"], r["seconds"] = a.cohort, round(time.time() - t)
        json.dump(r, open(p, "w"))
        print(f"[{a.cohort}] {n}: {r['mean']:.4f} ± {r['std']:.4f}  ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
