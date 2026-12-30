"""Repeated nested cross-validation: confirmation of the key contrasts with the variance due to training.

Each outer-fold seed (2024, 7, 99, 31) is an independent repetition of the whole nested CV: new outer folds,
new inner folds, every model retrained. For a contrast A - B we compute, for every repetition r and outer
fold k, d_rk = mean over the 12 cohorts of [C_A - C_B] on test fold k (Harrell's C, overall survival).
Two analyses use the J = R x 5 train/test pairs, so that the variability of training is part of the error:
  1. corrected resampled t-test (Nadeau & Bengio 2003; Bouckaert & Frank 2004):
       var = (1/J + n_test/n_train) * s^2(d_rk),  t with J - 1 df; 95% CI, two-sided p, 90% CI for TOST (+/-0.01);
  2. two-stage bootstrap: repetitions resampled with replacement, then patients within each test fold
     (1000 replicates, seed 0); 95% percentile CI.
The tissue-source-site split is not a random repetition and is reported separately (splits_stats.csv).
Output: ../results/report/repcv_stats.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastc import cindex
from scipy import stats

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
RUNS = {
    "2024": dict(T3="TXT33/T3", T0="PRE33", ridge="POOLED/ridge_33", ridge_norep="POOLED/ridge_33_norep",
                 ridge_noalt="REV2_CLINX/ridge_clin_rep_expr"),
    "7": dict(T3="TXT33_seed7/T3", T0="TXT33_seed7/T0", ridge="POOLED_seed7/ridge_33", ridge_norep="POOLED_seed7/ridge_33_norep",
              ridge_noalt="REV2_CLINX_seed7/ridge_clin_rep_expr"),
    "99": dict(T3="TXT33_seed99/T3", T0="TXT33_seed99/T0", ridge="POOLED_seed99/ridge_33", ridge_norep="POOLED_seed99/ridge_33_norep",
               ridge_noalt="REV2_CLINX_seed99/ridge_clin_rep_expr"),
    "31": dict(T3="REV2_ABL33_seed31/T3", T0="TXT33_seed31/T0", ridge="REV2_CLINX_seed31/ridge_full",
               ridge_norep="REV2_CLINX_seed31/ridge_clin_expr_alt", ridge_noalt="REV2_CLINX_seed31/ridge_clin_rep_expr"),
}
CONTRASTS = [("T3", "ridge", "SE-BioPath vs pooled ridge"),
             ("T3", "ridge_noalt", "SE-BioPath vs pooled ridge without alterations"),
             ("ridge", "ridge_noalt", "Alterations in the pooled ridge (with - without)"),
             ("T3", "T0", "Report in SE-BioPath (with - without)"),
             ("ridge", "ridge_norep", "Report in the pooled ridge (with - without)")]


def load(d):
    p = R / d
    if not (p / "fold4.json").exists():
        return None
    F = [json.load(open(p / f"fold{f}.json"))["variants"]["P1"] for f in range(5)]
    return {c: [(np.array(F[f][c]["test_idx"]), np.array(F[f][c]["risk"], float)) for f in range(5)] for c in C}


def main():
    TE = {}
    for c in C:
        s = json.load(open(R / c / "_split.json")); TE[c] = (np.array(s["time"], float), np.array(s["event"], bool))
    runs = {r: {k: load(v) for k, v in d.items()} for r, d in RUNS.items()}
    rows = []
    for a, b, lab in CONTRASTS:
        reps = [r for r in RUNS if runs[r].get(a) is not None and runs[r].get(b) is not None]
        A = {r: runs[r][a] for r in reps}; B = {r: runs[r][b] for r in reps}
        for r in reps:
            for c in C:
                for (ia, _), (ib, _) in zip(A[r][c], B[r][c]):
                    assert np.array_equal(np.sort(ia), np.sort(ib)), (lab, r, c)

        def fold_diffs(r, rng=None):
            out = []
            for f in range(5):
                per = []
                for c in C:
                    t, e = TE[c]; ia, ra = A[r][c][f]; ib, rb = B[r][c][f]
                    order = {v: i for i, v in enumerate(ib)}; rb = rb[[order[v] for v in ia]]
                    k = np.arange(len(ia)) if rng is None else rng.integers(0, len(ia), len(ia))
                    try:
                        per.append(cindex(t[ia[k]], ra[k], e[ia[k]]) - cindex(t[ia[k]], rb[k], e[ia[k]]))
                    except ZeroDivisionError:
                        per.append(np.nan)
                out.append(np.nanmean(per))
            return np.array(out)
        d = np.concatenate([fold_diffs(r) for r in reps]); J = len(d)
        n_test_over_train = 1 / 4
        se = np.sqrt((1 / J + n_test_over_train) * d.var(ddof=1)); tq = stats.t.ppf(0.975, J - 1); t9 = stats.t.ppf(0.95, J - 1)
        tstat = d.mean() / se; p = 2 * stats.t.sf(abs(tstat), J - 1)
        lo, hi, l9, h9 = d.mean() - tq * se, d.mean() + tq * se, d.mean() - t9 * se, d.mean() + t9 * se
        rng = np.random.default_rng(0); bt = []
        for _ in range(1000):
            rr = rng.choice(reps, len(reps), replace=True)
            bt.append(np.mean([fold_diffs(r, rng).mean() for r in rr]))
        blo, bhi = np.percentile(bt, [2.5, 97.5])
        verdict = "superior" if lo > 0 else "inferior" if hi < 0 else "equivalent" if (l9 > -0.01 and h9 < 0.01) else "inconclusive"
        per_rep = {r: float(fold_diffs(r).mean()) for r in reps}
        rows.append(dict(contrast=lab, A=a, B=b, repetitions=" ".join(reps), J=J, diff=d.mean(), lo95=lo, hi95=hi, lo90=l9, hi90=h9,
                         p=p, boot_lo95=blo, boot_hi95=bhi, verdict=verdict,
                         per_repetition=" ".join(f"{r}:{v:+.4f}" for r, v in per_rep.items())))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(R / "report" / "repcv_stats.csv", index=False)


if __name__ == "__main__":
    main()
