"""Revision 42 (clinical factor grid 1, 0.1, 0.01): contrasts written as weighted sums of model C-indices (same patients and test folds), including the
interaction report x joint training: (joint_rep - per-cohort_rep) - (joint_norep - per-cohort_norep).

Per split: mean over cohorts of the fold-averaged contrast, 95% CI by a patient bootstrap within each test fold
(the same resample for all models of a contrast; 1000 replicates, seed 0). Over the four seeds: corrected
resampled t-test on the 20 fold-level contrasts. Output: ../results/report/rev42_b3x_stats.csv
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from fastc import cindex

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
SPLITS = {"2024": "BENCH", "7": "BENCH_seed7", "99": "BENCH_seed99", "31": "BENCH_seed31", "site": "BENCH_SITE"}
J3, P3 = "pooled12_b3x_noalt_rep", "percohort_b3x_noalt_rep"
J1, P1 = "pooled12_b3x_noalt_r1", "percohort_b3x_noalt_r1"
J0, P0 = "pooled12_blk_noalt_norep", "percohort_blk_noalt_norep"
CONTRASTS = {
    "joint - per cohort, three penalties, clin+R1+R2+expr": {J3: 1, P3: -1},
    "joint - per cohort, three penalties, clin+R1+expr": {J1: 1, P1: -1},
    "joint - per cohort, block, clin+expr (no report)": {J0: 1, P0: -1},
    "report (R1+R2) in per-cohort models": {P3: 1, P0: -1},
    "report (R1+R2) in joint models": {J3: 1, J0: -1},
    "R1 in per-cohort models": {P1: 1, P0: -1},
    "R1 in joint models": {J1: 1, J0: -1},
    "interaction report x joint (three penalties)": {J3: 1, P3: -1, J0: -1, P0: 1},
    "interaction R1 x joint (three penalties)": {J1: 1, P1: -1, J0: -1, P0: 1},
    "interaction report x joint (report shares clinical factor)": {"pooled12_blk_noalt_rep": 1, "percohort_blk_noalt_rep": -1, J0: -1, P0: 1},
}
NB = int(os.environ.get("NBOOT", 1000))
TE = {c: (lambda s: (np.array(s["time"], float), np.array(s["event"], bool)))(json.load(open(R / c / "_split.json"))) for c in C}


def load(d, m):
    F = [json.load(open(R / d / m / f"fold{f}.json"))["variants"]["P1"] for f in range(5)]
    return {c: [(np.array(F[f][c]["test_idx"]), np.array(F[f][c]["risk"], float)) for f in range(5)] for c in C}


rng = np.random.default_rng(0)
rows, dfold, cache = [], {}, {}
for name, W in CONTRASTS.items():
    for sp, d in SPLITS.items():
        if not all((R / d / m / "fold4.json").exists() for m in W):
            continue
        M = {m: cache.setdefault((d, m), load(d, m)) for m in W}
        per_c, per_f = [], np.zeros((5, len(C))); boots = np.zeros((max(NB, 1), len(C)))
        for j, c in enumerate(C):
            t, e = TE[c]; dc = []
            for k in range(5):
                idx = M[next(iter(W))][c][k][0]
                for m in W: assert np.array_equal(M[m][c][k][0], idx)
                rs = {m: M[m][c][k][1] for m in W}
                x = sum(w * cindex(t[idx], rs[m], e[idx]) for m, w in W.items()); dc.append(x); per_f[k, j] = x
                for b in range(NB):
                    while True:
                        i = rng.integers(0, len(idx), len(idx))
                        try:
                            boots[b, j] += sum(w * cindex(t[idx][i], rs[m][i], e[idx][i]) for m, w in W.items()) / 5
                            break
                        except ZeroDivisionError:
                            continue
            per_c.append(np.mean(dc))
        bm = boots.mean(1)
        rows.append(dict(contrast=name, split=sp, diff=np.mean(per_c), lo95=np.percentile(bm, 2.5), hi95=np.percentile(bm, 97.5),
                         p=2 * min((bm <= 0).mean(), (bm >= 0).mean()), cohorts_ge=int(np.sum(np.array(per_c) >= 0))))
        if sp != "site": dfold[(name, sp)] = per_f.mean(1)
        print(rows[-1], flush=True)
    seeds = [s for s in ("2024", "7", "99", "31") if (name, s) in dfold]
    if len(seeds) >= 3:
        dd = np.concatenate([dfold[(name, s)] for s in seeds]); J = len(dd)
        se = np.sqrt((1 / J + 1 / 4) * dd.var(ddof=1)); tq = stats.t.ppf(0.975, J - 1); tt = dd.mean() / se
        rows.append(dict(contrast=name, split=f"{len(seeds)} seeds (corrected t)", diff=dd.mean(), lo95=dd.mean() - tq * se,
                         hi95=dd.mean() + tq * se, p=2 * stats.t.sf(abs(tt), J - 1)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "report" / os.environ.get("OUT", "rev42_b3x_stats.csv"), index=False)
