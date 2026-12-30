"""Revision 2 (M4): the five primary hypotheses and their Holm-adjusted p-values.

The family is fixed by the question of the paper (what improves prediction: pooling, the report, the architecture,
the number of cancer types) and by the main claim against per-cohort baselines. Every other comparison of the paper
is exploratory and reported without multiplicity correction (90% / 95% intervals and TOST verdicts only).

H1 pooling        : deep model trained on 12 types (V2) vs the same model trained per cohort
H2 report         : final model vs the same model without report (T0)
H3 vs baselines   : final model vs the best of the three standard per-cohort baselines, per cohort
H4 architecture   : final model vs pooled ridge Cox with identical inputs (33 types)
H5 33 vs 12 types : model without report trained on 33 types (T0) vs 12 types (V2)

H2-H5 use the hierarchical patient bootstrap of review_stats.py / ext12_stats.py (values read from their CSVs).
H1 compares two models whose OOF files come from different pipelines; it is tested with a two-level bootstrap of
the fold-wise differences (cohorts, then folds within cohorts; 10,000 replicates), which is more conservative.
Output: ../results/report/review2_primary.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("../results")
REP = R / "report"
COH = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]


def pooling_test(nb=10000, seed=0):
    D = []
    for c in COH:
        a = [f["cindex"] for f in json.load(open(R / c / "SE-BioPath.json"))["folds"]]
        b = [f["cindex"] for f in json.load(open(R / "EXT12" / "V2" / f"{c}.json"))["folds"]]
        D.append(np.array(b) - np.array(a))
    D = np.array(D)
    rng = np.random.default_rng(seed)
    bs = np.array([np.mean([D[i][rng.integers(0, 5, 5)].mean() for i in rng.integers(0, 12, 12)]) for _ in range(nb)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return float(D.mean()), *np.percentile(bs, [2.5, 97.5]), max(float(p), 1 / nb), int((D.mean(1) >= 0).sum())


def row(csv, a, b, metric="Harrell C"):
    d = pd.read_csv(REP / csv)
    r = d[(d.A == a) & (d.B == b) & (d.metric == metric)].iloc[0]
    return float(r["diff"]), float(r.lo95), float(r.hi95), float(r.p_two_sided), int(r.cohorts_A_ge_B)


def main():
    rows = []
    rows.append(("H1 pooling: 12 types vs per cohort (deep, no report)", *pooling_test()))
    rows.append(("H2 report: final vs no report", *row("review_main.csv", "T3 (final)", "T0 no report")))
    r = pd.read_csv(REP / "percohort_wide_contrasts.csv").set_index("comparison").loc["SE-BioPath vs best5w"]   # percohort_wide_contrasts.py
    rows.append(("H3 final vs best of five per-cohort baselines (widened grids, incl. report)", r["diff"], r["lo95"], r["hi95"], r["p"], int(r["ge"])))
    rows.append(("H4 architecture: final vs pooled ridge Cox (33 types)", *row("review_pooled.csv", "T3 (final)", "Pooled ridge 33")))
    rows.append(("H5 33 vs 12 types (no report)", *row("review_main.csv", "T0 no report", "Joint 12 types (V2)")))
    df = pd.DataFrame(rows, columns=["hypothesis", "diff", "lo95", "hi95", "p", "cohorts_ge"])
    # Holm step-down
    order = np.argsort(df.p.values); m = len(df); adj = np.zeros(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * max(df.p.values[i], 1e-3)))
        adj[i] = run
    df["p_holm"] = adj
    df.to_csv(REP / "review2_primary.csv", index=False)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
