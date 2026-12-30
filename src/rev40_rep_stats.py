"""Revision 38 (block penalty): same contrasts as rev30_joint_stats.py for the *_blk_* models, plus cross contrasts.
Revision 30: joint training (one ridge Cox over the 12 cohorts) vs one ridge Cox per cohort, same inputs, no report,
on every split: outer-fold seeds 2024 (main), 7, 99, 31 and site-grouped folds (TSS).

Per split: mean over cohorts of [mean over the 5 test folds of C_joint - C_per-cohort], 95% CI by a patient bootstrap
within each test fold (1000 replicates, seed 0). Over the four seeds: corrected resampled t-test (Nadeau & Bengio)
on the 20 fold-level differences d_rk = mean over cohorts of [C_joint - C_per-cohort] on fold k of seed r.
Output: ../results/report/rev30_joint_stats.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fastc import cindex

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
SPLITS = {"2024": "BENCH", "7": "BENCH_seed7", "99": "BENCH_seed99", "31": "BENCH_seed31", "site": "BENCH_SITE"}
import os
PAIRS = {"report, joint blk (clin, expr, alt)": ("pooled12_blk_rep", "pooled12_blk_norep"),
         "report, joint blk (clin, expr)": ("pooled12_blk_noalt_rep", "pooled12_blk_noalt_norep"),
         "report, per-cohort blk (clin, expr, alt)": ("percohort_blk_rep", "percohort_blk_norep"),
         "report, per-cohort blk (clin, expr)": ("percohort_blk_noalt_rep", "percohort_blk_noalt_norep"),
         "report, joint single (clin, expr, alt)": ("pooled12_rep", "pooled12_norep"),
         "report, joint single (clin, expr)": ("pooled12_noalt_rep", "pooled12_noalt_norep"),
         "joint - per cohort, single, with report (clin, expr, alt)": ("pooled12_rep", "percohort_rep"),
         "joint - per cohort, single, with report (clin, expr)": ("pooled12_noalt_rep", "percohort_noalt_rep"),
         "joint - per cohort, blk, with report (clin, expr, alt)": ("pooled12_blk_rep", "percohort_blk_rep"),
         "joint - per cohort, blk, with report (clin, expr)": ("pooled12_blk_noalt_rep", "percohort_blk_noalt_rep")}
NB = int(os.environ.get("NBOOT", 1000))
TE = {}
for c in C:
    s = json.load(open(R / c / "_split.json")); TE[c] = (np.array(s["time"], float), np.array(s["event"], bool))


def load(d, m):
    F = [json.load(open(R / d / m / f"fold{f}.json"))["variants"]["P1"] for f in range(5)]
    return {c: [(np.array(F[f][c]["test_idx"]), np.array(F[f][c]["risk"], float)) for f in range(5)] for c in C}


rng = np.random.default_rng(0)
rows, dfold = [], {}
for inp, (ma, mb) in PAIRS.items():
    for sp, d in SPLITS.items():
        if not all((R / d / m / "fold4.json").exists() for m in (ma, mb)):
            continue
        A, B = load(d, ma), load(d, mb)
        per_c, per_f = [], np.zeros((5, len(C)))
        boots = np.zeros((max(NB,1), len(C)))
        ca_mean, cb_mean = [], []
        for j, c in enumerate(C):
            t, e = TE[c]; dc = []
            for k, ((ia, ra), (ib, rb)) in enumerate(zip(A[c], B[c])):
                assert np.array_equal(ia, ib)
                x = cindex(t[ia], ra, e[ia]) - cindex(t[ia], rb, e[ia]); dc.append(x); per_f[k, j] = x
                for b in range(NB):
                    while True:                      # redraw a resample without comparable pairs
                        i = rng.integers(0, len(ia), len(ia))
                        try:
                            boots[b, j] += (cindex(t[ia][i], ra[i], e[ia][i]) - cindex(t[ia][i], rb[i], e[ia][i])) / 5
                            break
                        except ZeroDivisionError:
                            continue
            per_c.append(np.mean(dc))
            ca_mean.append(np.mean([cindex(t[ia], ra, e[ia]) for ia, ra in A[c]]))
            cb_mean.append(np.mean([cindex(t[ib], rb, e[ib]) for ib, rb in B[c]]))
        bm = boots.mean(1)
        rows.append(dict(inputs=inp, split=sp, C_joint=np.mean(ca_mean), C_percohort=np.mean(cb_mean), diff=np.mean(per_c),
                         lo95=np.percentile(bm, 2.5), hi95=np.percentile(bm, 97.5),
                         p=2 * min((bm <= 0).mean(), (bm >= 0).mean()), cohorts_ge=int(np.sum(np.array(per_c) >= 0))))
        if sp != "site":
            dfold[(inp, sp)] = per_f.mean(1)
        print(rows[-1], flush=True)
    seeds = [s for s in ("2024", "7", "99", "31") if (inp, s) in dfold]
    if len(seeds) >= 3:
        dd = np.concatenate([dfold[(inp, s)] for s in seeds]); J = len(dd)
        se = np.sqrt((1 / J + 1 / 4) * dd.var(ddof=1)); tq = stats.t.ppf(0.975, J - 1)
        tt = dd.mean() / se
        rows.append(dict(inputs=inp, split=f"{len(seeds)} seeds (corrected t)", diff=dd.mean(), lo95=dd.mean() - tq * se,
                         hi95=dd.mean() + tq * se, p=2 * stats.t.sf(abs(tt), J - 1)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "report" / os.environ.get("OUT", "rev40_rep_stats.csv"), index=False)
