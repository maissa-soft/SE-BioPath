"""Pooled ridge Cox without alterations (33 types, OS, seed 2024) with the full report except the R1 margin field (value and missing indicator), whose rule has low precision against the clinical tables.
clinical counterpart: 'g' = R1 grade only, 'ov' = R1 grade, positive nodes, node ratio and tumour size
(value + missing indicator, plus the report-absent flag). Expression PCA, no alterations (as the ridge model
without alterations). Same folds, inner splits and penalty grid as review2_linear.
-> ../results/REV2_POOLED_MOD/ridge_clin_<g|ov>_expr/fold{f}.json and P1/<cohort>.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index
import pretrain33 as P
from review2_linear import setup, fold_data, save, LAMS
from pooled_baselines import fit_ridge, mean_c, N_REP, NR1, OVERLAP

COLS = {"nomargin": np.setdiff1d(np.arange(N_REP), [1 + 3, 1 + NR1 + 3])}

def design(D, which):
    base, rb = D["onehot"][:, :-N_REP], D["onehot"][:, -N_REP:]
    return np.concatenate([base, rb[:, COLS[which]], D["expr_pc"]], 1).astype(np.float32)

data, jf, folds = setup()
root = Path("../results/REV2_POOLED_MOD")
for f in range(5):
    D12, Daux, Dte = fold_data(data, jf, folds, f)
    Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
    strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
    inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
    t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
    for w in COLS:
        d = root / f"ridge_clin_rep_{w}_expr"
        if (d / f"fold{f}.json").exists():
            continue
        X = design(Dtr, w); mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = lambda M, mu=mu, sd=sd: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
        Xs = Z(X); sc = []
        for lam in LAMS:
            cs = []
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(t))]
                b = fit_ridge(Xs[ia], t[ia], e[ia], s[ia], lam)
                cs.append(mean_c({k: v[iva] for k, v in D12.items()}, Xs[iva] @ b, P.TARGETS))
            sc.append(float(np.mean(cs)))
        lam = LAMS[int(np.argmax(sc))]; b = fit_ridge(Xs, t, e, s, lam)
        outv = {}
        for c in P.TARGETS:
            r = Z(design(Dte[c], w)) @ b
            outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=np.asarray(r, float).tolist(),
                           cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
        save(d, f, outv, dict(lam=lam, inner=sc), max(sc))
        print(w, f, lam, np.mean([v["cindex"] for v in outv.values()]), flush=True)
for w in COLS:
    d = root / f"ridge_clin_rep_{w}_expr"; (d / "P1").mkdir(exist_ok=True)
    for c in P.TARGETS:
        n = len(data[c]["patients"]); r = np.full(n, np.nan)
        for f in range(5):
            v = json.load(open(d / f"fold{f}.json"))["variants"]["P1"][c]; r[np.array(v["test_idx"])] = v["risk"]
        json.dump(dict(cohort=c, oof_risk=r.tolist()), open(d / "P1" / f"{c}.json", "w"))
