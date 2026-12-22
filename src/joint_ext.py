"""
14 - Pre-registered pan-cancer extension (claude/protocole_preregistre_extension_pancancer.md).

One joint model on 12 TCGA cohorts (4 gynecologic + 8 extension), nested CV with the SAME outer folds as the
per-cohort baselines (StratifiedKFold(5, seed 2024) on each cohort's event indicator), evaluation per cohort.

Variants (closed list):
  V0  SE-BioPath joint, linear clinical encoder (current model)
  V1  V0 + clinically conditioned pathway tokens (FiLM + per-pathway weights) + clinical Cox offset (omics residual)
  V2  V0 + cohort adapters (cohort-conditioned FiLM on pathway tokens)
  V3  V1 + V2

Checkpointing: results/EXT12/<variant>/fold<k>.json is written after each outer fold; finished folds are skipped.
Usage: python joint_ext.py --variant V1 --folds 0 1 2      (then --folds 3 4)
       python joint_ext.py --variant V1 --summarise         (merges folds -> per-cohort JSON like run_cv)
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis

import joint_cv
from joint_cv import JointFeaturizer, cat
from train_utils import cindex, predict, subset, train_model

COHORTS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
joint_cv.COHORTS = COHORTS                                     # strata index = position in this list
joint_cv.CAT = ["cohort", "histology", "ER", "PR", "HER2", "sex", "sample_type"]
OUTER_SEED, N_OUTER, N_INNER = 2024, 5, 3
SEEDS = [42, 123, 456]
MAX_EPOCHS, PATIENCE = 60, 10
GRID = [dict(expr_mode="pca", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3),
        dict(expr_mode="pca", d=64, n_layers=1, dropout=0.3, input_dropout=0.2, wd=1e-2, lr=5e-4)]
BASE = dict(rank_weight=0.5, margin=0.1, batch_size=256, clin_encoder="linear", fusion="se", n_cohorts=len(COHORTS))
VARIANTS = {"V0": dict(),
            "V1": dict(cond_clin=True, offset=True),
            "V2": dict(cond_cohort=True),
            "V3": dict(cond_clin=True, offset=True, cond_cohort=True),
            "V2rand": dict(cond_cohort=True)}          # ablation of the selected variant: random gene sets, same sizes
RANDOM_VARIANTS = {"V2rand"}
OUT = Path("../results/EXT12")


def add_offset(Dfit, Dlist, alpha=1.0):
    """Clinical Cox linear predictor per cohort, fitted on Dfit only, written into every D of Dlist ('offset')."""
    for D in Dlist:
        D["offset"] = np.zeros(len(D["time"]), np.float32)
    for k in np.unique(Dfit["strata"]):
        mk = Dfit["strata"] == k
        X = Dfit["onehot"][mk]; keep = X.std(0) > 0
        y = np.array(list(zip(Dfit["event"][mk].astype(bool), Dfit["time"][mk])), dtype=[("e", bool), ("t", float)])
        try:
            m = CoxPHSurvivalAnalysis(alpha=alpha, n_iter=200).fit(X[:, keep], y)
        except Exception:
            continue
        for D in Dlist:
            md = D["strata"] == k
            if md.any():
                lp = m.predict(D["onehot"][md][:, keep])
                D["offset"][md] = lp.astype(np.float32)
    return Dlist


def run_fold(f, variant, data, folds, jf):
    t0 = time.time()
    over = VARIANTS[variant]
    tr = {c: folds[c][f][0] for c in COHORTS}
    jf.fit(tr); meta = jf.meta()
    if variant in RANDOM_VARIANTS:
        rng = np.random.default_rng(2000 + f)
        meta["alt_sets"] = [np.sort(rng.choice(meta["n_alt"], len(x), replace=False)) for x in meta["alt_sets"]]
    Dtr = cat([jf.transform(c, tr[c]) for c in COHORTS])
    Dte = {c: jf.transform(c, folds[c][f][1]) for c in COHORTS}
    use_off = over.get("offset", False)
    strat_ev = Dtr["strata"] * 2 + Dtr["event"].astype(int)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)
    scores = []
    for cfg0 in GRID:
        cfg = {**BASE, **cfg0, **over}
        cis, eps = [], []
        for itr, iva in skf.split(strat_ev, strat_ev):
            Di, Dv = subset(Dtr, itr), subset(Dtr, iva)
            if use_off:
                add_offset(Di, [Di, Dv])                         # offset refitted on the inner training part
            _, ci, ep = train_model("sebiopath_cond", cfg, meta, Di, Dv, seed=0, max_epochs=MAX_EPOCHS, patience=PATIENCE)
            cis.append(ci); eps.append(ep)
        scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg))
    inner_best, n_ep, cfg = max(scores, key=lambda s: s[0]); n_ep = max(n_ep, 3)
    if use_off:
        add_offset(Dtr, [Dtr] + [Dte[c] for c in COHORTS])
    rte = {c: [] for c in COHORTS}; rtr_all = []
    for s in SEEDS:
        m, _, _ = train_model("sebiopath_cond", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
        rtr = predict(m, Dtr, cfg=cfg)
        st = {k: (rtr[Dtr["strata"] == k].mean(), rtr[Dtr["strata"] == k].std() + 1e-8) for k in range(len(COHORTS))}
        rtr_all.append(np.array([(r - st[k][0]) / st[k][1] for r, k in zip(rtr, Dtr["strata"])]))
        for c in COHORTS:
            k = COHORTS.index(c)
            rte[c].append((predict(m, Dte[c], cfg=cfg) - st[k][0]) / st[k][1])
    rtr_m = np.mean(rtr_all, 0)
    out = dict(variant=variant, fold=f, cfg={k: v for k, v in cfg.items()}, n_epochs=n_ep, inner_best=inner_best,
               inner_scores=[(a, b) for a, b, _ in scores], seconds=round(time.time() - t0), cohorts={})
    for c in COHORTS:
        k = COHORTS.index(c); te = folds[c][f][1]; r = np.mean(rte[c], 0)
        out["cohorts"][c] = dict(test_idx=te.tolist(), risk=r.tolist(),
                                 threshold=float(np.median(rtr_m[Dtr["strata"] == k])),
                                 cindex=cindex(Dte[c]["time"], Dte[c]["event"], r),
                                 cindex_single_seeds=[cindex(Dte[c]["time"], Dte[c]["event"], x) for x in rte[c]])
    return out


def summarise(variant, data):
    d = OUT / variant
    folds = [json.load(open(d / f"fold{f}.json")) for f in range(N_OUTER)]
    res = {}
    for c in COHORTS:
        n = len(data[c]["patients"])
        risk, grp = [None] * n, [None] * n
        for fo in folds:
            x = fo["cohorts"][c]
            for i, r in zip(x["test_idx"], x["risk"]):
                risk[i] = r; grp[i] = int(r > x["threshold"])
        cis = [fo["cohorts"][c]["cindex"] for fo in folds]
        res[c] = dict(model=f"SE-BioPath 12-cohort {variant}", cohort=c, oof_risk=risk, oof_group=grp,
                      folds=[dict(fold=fo["fold"], cindex=fo["cohorts"][c]["cindex"], cfg=fo["cfg"], n_epochs=fo["n_epochs"])
                             for fo in folds], mean=float(np.mean(cis)), std=float(np.std(cis, ddof=1)))
        json.dump(res[c], open(d / f"{c}.json", "w"))
    inner = float(np.mean([fo["inner_best"] for fo in folds]))
    json.dump(dict(variant=variant, inner_cv_mean=inner, per_cohort={c: (res[c]["mean"], res[c]["std"]) for c in COHORTS}),
              open(d / "_summary.json", "w"), indent=1)
    print(f"{variant}: inner-CV mean C = {inner:.4f}")
    for c in COHORTS:
        print(f"   {c:9s} {res[c]['mean']:.3f} ± {res[c]['std']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(N_OUTER)))
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the code (not a result)")
    ap.add_argument("--endpoint", default="os", choices=["os", "dss"])
    a = ap.parse_args()
    global OUT
    if a.endpoint != "os":
        OUT = Path(f"../results/EXT12_{a.endpoint.upper()}")
    data = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb")) for c in COHORTS}
    if a.endpoint != "os":
        from run_cv import swap_endpoint
        for c in COHORTS:
            swap_endpoint(data[c], a.endpoint)
    if a.summarise:
        return summarise(a.variant, data)
    folds = {c: list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED)
                     .split(d["labels"]["os_event"].values, d["labels"]["os_event"].values)) for c, d in data.items()}
    jf = JointFeaturizer(data)
    if a.variant in RANDOM_VARIANTS:              # expression gene sets of identical sizes, random common genes
        rng = np.random.default_rng(1000)
        jf.expr_idx = {k: np.sort(rng.choice(len(jf.expr_genes), len(v), replace=False)) for k, v in jf.expr_idx.items()}
    if a.smoke:
        global GRID, SEEDS, MAX_EPOCHS, N_INNER
        GRID, SEEDS, MAX_EPOCHS, N_INNER = GRID[:1], SEEDS[:1], 2, 2
    d = OUT / (a.variant + ("_smoke" if a.smoke else "")); d.mkdir(parents=True, exist_ok=True)
    for f in a.folds:
        p = d / f"fold{f}.json"
        if p.exists():
            print(f"{a.variant} fold {f}: already done"); continue
        out = run_fold(f, a.variant, data, folds, jf)
        json.dump(out, open(p, "w"))
        msg = " ".join(f"{c}={out['cohorts'][c]['cindex']:.3f}" for c in COHORTS)
        print(f"{a.variant} fold {f} ({out['seconds']}s, inner {out['inner_best']:.3f}, d={out['cfg']['d']}, ep={out['n_epochs']}): {msg}", flush=True)


if __name__ == "__main__":
    main()
