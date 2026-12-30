"""Per-cohort baselines of Table main (OS) with widened penalty grids, and a check of where the original grids
selected their penalty.

Original grids (missing33.fit_select): ridge-penalised Cox alpha in {0.1, 1, 10}; CoxNet (l1_ratio 0.5) alpha in
{0.05, 0.1, 0.3}. Widened grids: Cox alpha in COX_GRID, CoxNet alpha in NET_GRID. Same outer folds, same fold
features (TextJF of variant T3), same inner 3-fold split (seed 0) as txt33.py.

Output:
  ../results/TXT33/baselines_wide/fold{f}.json   (same format as TXT33/baselines; read by results_registry.py)
  ../results/report/percohort_penalties.csv      (chosen penalty per cohort, fold, model, original and wide grid)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis

import joint_cv
import pretrain33 as P
import txt33 as T
from missing33 import surv_y

COX_ORIG, NET_ORIG = [0.1, 1.0, 10.0], [0.05, 0.1, 0.3]
COX_GRID = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0]
NET_GRID = [0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005]
OUT = Path("../results/TXT33/baselines_wide")
EP = "os"


# Clinical columns of CoxNet are lightly penalised (factor 0.1). With 1e-3 (first version) they were almost
# unpenalised, and the fit diverged or failed under separation in small-event cohort-folds (e.g. BRCA DSS).
PF_CLIN = 0.1


def cidx(t, e, r):
    from lifelines.utils import concordance_index
    return concordance_index(t, -r, e)


def inner_scores(X, y, kind, n_pen0, grid):
    skf = StratifiedKFold(3, shuffle=True, random_state=0)
    sc = np.zeros(len(grid)); cnt = np.zeros(len(grid))
    for it, iv in skf.split(X, y["e"]):
        if kind == "cox":
            for k, a in enumerate(grid):
                try:
                    m = CoxPHSurvivalAnalysis(alpha=a, n_iter=200).fit(X[it], y[it])
                    sc[k] += cidx(y["t"][iv], y["e"][iv], m.predict(X[iv])); cnt[k] += 1
                except Exception:
                    pass
        else:
            pf = np.r_[np.full(n_pen0, PF_CLIN), np.ones(X.shape[1] - n_pen0)]
            try:
                m = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=sorted(grid, reverse=True), penalty_factor=pf,
                                           max_iter=20000, fit_baseline_model=False).fit(X[it], y[it])
                for k, a in enumerate(grid):
                    sc[k] += cidx(y["t"][iv], y["e"][iv], m.predict(X[iv], alpha=a)); cnt[k] += 1
            except Exception:
                pass
    return np.where(cnt > 0, sc / np.maximum(cnt, 1), -np.inf)


def fit_final(X, y, kind, n_pen0, a):
    if kind == "cox":
        return CoxPHSurvivalAnalysis(alpha=a, n_iter=200).fit(X, y)
    pf = np.r_[np.full(n_pen0, PF_CLIN), np.ones(X.shape[1] - n_pen0)]
    return CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a], penalty_factor=pf, max_iter=20000).fit(X, y)


def main():
    import argparse, sys
    global OUT, EP
    ap = argparse.ArgumentParser(); ap.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"]); EP = ap.parse_args().endpoint
    if EP != "os":
        OUT = Path(f"../results/TXT33_{EP.upper()}/baselines_wide")
    data = P.load(EP)
    joint_cv.COHORTS = P.ALL
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=P.OUTER_SEED)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in P.TARGETS}
    jf = T.TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    jf.set_text(*T.SPEC["T3"], no_clin=False, no_report=False, r1x=False)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(5):
        p = OUT / f"fold{f}.json"
        tr = {c: folds[c][f][0] for c in P.TARGETS}
        jf.fit({**tr, **{c: np.arange(len(data[c]["patients"])) for c in data if c in P.AUX}})
        res = {}
        for c in P.TARGETS:
            Dtr, Dte = jf.transform(c, tr[c]), jf.transform(c, folds[c][f][1])
            n_r1 = len(T.R1_NAMES); n0 = Dtr["onehot"].shape[1] - 1 - 2 * n_r1 - 64
            keep = Dtr["onehot"].std(0) > 0
            clin = np.where(keep[:n0])[0]; r1 = n0 + np.where(keep[n0:n0 + 1 + 2 * n_r1])[0]; txt = n0 + np.where(keep[n0:])[0]
            top = np.argsort(-Dtr["expr"].var(0))[:1000]
            X = {"CoxPH clinical": (lambda D: D["onehot"][:, clin], "cox", 0),
                 "CoxPH clinical + R1": (lambda D: D["onehot"][:, np.r_[clin, r1]], "cox", 0),
                 "CoxNet multimodal": (lambda D: np.concatenate([D["onehot"][:, clin], D["expr"][:, top], D["alt"]], 1), "net", len(clin)),
                 "CoxNet multimodal + R1 + R2": (lambda D: np.concatenate([D["onehot"][:, clin], D["onehot"][:, txt], D["expr"][:, top], D["alt"]], 1), "net", len(clin))}
            y = surv_y(Dtr); risks = {}
            for k, (fx, kind, n_pen0) in X.items():
                Xtr, Xte = fx(Dtr), fx(Dte)
                grid, orig = (COX_GRID, COX_ORIG) if kind == "cox" else (NET_GRID, NET_ORIG)
                sc = inner_scores(Xtr, y, kind, n_pen0, grid)
                a_wide = grid[int(np.argmax(sc))]
                io = [grid.index(a) for a in orig]
                a_orig = orig[int(np.argmax(sc[io]))]
                rows.append(dict(fold=f, cohort=c, model=k, alpha_orig=a_orig, orig_at_bound=a_orig in (min(orig), max(orig)),
                                 alpha_wide=a_wide, wide_at_bound=a_wide in (min(grid), max(grid))))
                m = None
                for a in [a_wide] + sorted(grid, reverse=(kind != "cox")):
                    try:
                        m = fit_final(Xtr, y, kind, n_pen0, a); break
                    except Exception:
                        continue
                risks[k] = (m.predict(Xte) if m is not None else np.zeros(len(Dte["time"]))).tolist()
            res[c] = dict(test_idx=folds[c][f][1].tolist(), risks=risks)
            print(f, c, {r["model"]: (r["alpha_orig"], r["alpha_wide"]) for r in rows if r["fold"] == f and r["cohort"] == c}, flush=True)
        json.dump(res, open(p, "w"))
        pd.DataFrame(rows).to_csv("../results/report/percohort_penalties" + ("" if EP == "os" else "_" + EP) + ".csv", index=False)


if __name__ == "__main__":
    main()
