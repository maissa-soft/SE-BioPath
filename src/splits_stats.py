"""Robustness table (tab:splits): the same paired comparisons on the four outer splits
(fold seeds 2024, 7, 99 and folds grouped by tissue source site), with ONE procedure for every row:
Harrell C per test fold, mean over folds then cohorts; bootstrap of patients within each test fold
(1000 replicates, seed 0); 95% percentile CI; two-sided bootstrap p; TOST +/-0.01 on the 90% CI.

Usage (from src/): python splits_stats.py [--splits 2024 7 99 site] [--B 1000]
Output: ../results/report/splits_stats.csv (one row per split x comparison; rows are replaced, not appended)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]

DIRS = {
    "2024": dict(T3="TXT33/T3", T0="PRE33", ridge="POOLED/ridge_33", ridge_norep="POOLED/ridge_33_norep",
                 ridge_noalt="REV2_CLINX/ridge_clin_rep_expr", gbm="REV2_GBM/xgb_33"),
    "7": dict(T3="TXT33_seed7/T3", T0="TXT33_seed7/T0", ridge="POOLED_seed7/ridge_33", ridge_norep="POOLED_seed7/ridge_33_norep",
              ridge_noalt="REV2_CLINX_seed7/ridge_clin_rep_expr"),
    "99": dict(T3="TXT33_seed99/T3", T0="TXT33_seed99/T0", ridge="POOLED_seed99/ridge_33", ridge_norep="POOLED_seed99/ridge_33_norep",
               ridge_noalt="REV2_CLINX_seed99/ridge_clin_rep_expr"),
    "31": dict(T3="REV2_ABL33_seed31/T3", T0="TXT33_seed31/T0", ridge="REV2_CLINX_seed31/ridge_full",
               ridge_norep="REV2_CLINX_seed31/ridge_clin_expr_alt", ridge_noalt="REV2_CLINX_seed31/ridge_clin_rep_expr"),
    "site": dict(T3="TXT33_SITE/T3", T0="TXT33_SITE/T0", ridge="POOLED_SITE/ridge_33", ridge_norep="POOLED_SITE/ridge_33_norep",
                 ridge_noalt="REV2_CLINX_SITE/ridge_clin_rep_expr"),
}
PAIRS = [("T3", "T0", "Final vs no report"),
         ("ridge", "ridge_norep", "Pooled ridge vs ridge, no report"),
         ("T3", "ridge", "Final vs pooled ridge"),
         ("T3", "ridge_noalt", "Final vs pooled ridge without alterations"),
         ("ridge_noalt", "ridge", "Ridge without vs with alterations"),
         ("T3", "gbm", "Final vs pooled GBM")]


def load(d):
    d = R / d
    if not (d / "fold4.json").exists():
        return None
    F = [json.load(open(d / f"fold{f}.json")) for f in range(5)]
    return {c: [(np.array(fo["variants"]["P1"][c]["test_idx"]), np.array(fo["variants"]["P1"][c]["risk"], float)) for fo in F] for c in C}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=list(DIRS)); ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    TE = {}
    for c in C:
        s = json.load(open(R / c / "_split.json")); TE[c] = (np.array(s["time"], float), np.array(s["event"], bool))
    out = R / "report" / "splits_stats.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["split", "comparison"])
    rows = []
    for sp in a.splits:
        runs = {k: load(v) for k, v in DIRS[sp].items()}
        for k, v in runs.items():
            if v is not None:
                rows.append(dict(split=sp, comparison=f"mean C {k}", A=DIRS[sp][k], diff=np.mean(
                    [np.mean([concordance_index(TE[c][0][i], -r, TE[c][1][i]) for i, r in v[c]]) for c in C])))
        for ka, kb, lab in PAIRS:
            A, Bd = runs.get(ka), runs.get(kb)
            if ka not in runs or kb not in runs:
                continue
            if A is None or Bd is None:
                print(sp, lab, "missing run", flush=True); continue
            rng = np.random.default_rng(0)

            def diff(boot):
                ds = []
                for c in C:
                    t, e = TE[c]; per = []
                    for (ia, ra), (ib, rb) in zip(A[c], Bd[c]):
                        assert np.array_equal(ia, ib), f"folds differ: {sp} {ka} {kb} {c}"
                        k = rng.integers(0, len(ia), len(ia)) if boot else np.arange(len(ia))
                        try:
                            per.append(concordance_index(t[ia[k]], -ra[k], e[ia[k]]) - concordance_index(t[ia[k]], -rb[k], e[ia[k]]))
                        except ZeroDivisionError:
                            per.append(np.nan)
                    ds.append(np.nanmean(per))
                return np.array(ds)
            obs = diff(False); bt = np.array([diff(True).mean() for _ in range(a.B)])
            lo, hi = np.percentile(bt, [2.5, 97.5]); l9, h9 = np.percentile(bt, [5, 95])
            p = float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
            verdict = "superior" if lo > 0 else "inferior" if hi < 0 else "equivalent" if (l9 > -0.01 and h9 < 0.01) else "inconclusive"
            rows.append(dict(split=sp, comparison=lab, A=DIRS[sp][ka], B=DIRS[sp][kb], diff=obs.mean(), lo95=lo, hi95=hi,
                             lo90=l9, hi90=h9, p=p, ge=int((obs >= 0).sum()), verdict=verdict))
            print(f"{sp} {lab}: {obs.mean():+.4f} [{lo:+.4f};{hi:+.4f}] 90%[{l9:+.4f};{h9:+.4f}] p={p:.3f} {verdict} ge={rows[-1]['ge']}", flush=True)
    new = pd.DataFrame(rows)
    old = old[~old["split"].astype(str).isin([str(s) for s in a.splits])]
    pd.concat([old, new], ignore_index=True).to_csv(out, index=False)


if __name__ == "__main__":
    main()
