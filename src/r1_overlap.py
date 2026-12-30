"""
Overlap between report variables (R1) and the clinical tables (review point f).
Per cohort: coverage of the clinical variable and of its R1 counterpart, Spearman correlation where both exist,
share of patients for which R1 supplies a value that is missing in the clinical table.
Pairs: R1 grade ~ clinical grade; R1 nodes_pos / nodes_ratio ~ clinical N; R1 size ~ clinical T; R1 extension ~ N.
Also counts reports mentioning post-diagnostic terms (default vs strict filter).
Output: ../results/report/r1_overlap.csv
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import pretrain33 as P
from text_feats import load_reports, structured, R1_NAMES

PAIRS = [("grade", "grade"), ("nodes_pos", "N"), ("nodes_ratio", "N"), ("size_logcm", "T"), ("extension", "N")]


def main():
    data = P.load("os"); rep = load_reports(); rows = []
    for c in P.TARGETS:
        pids = data[c]["patients"]; cl = data[c]["clin"].reset_index(drop=True)
        X = pd.DataFrame([structured(rep[p]) if p in rep.index else [np.nan] * len(R1_NAMES) for p in pids], columns=R1_NAMES)
        for r1, cv in PAIRS:
            if cv not in cl:
                continue
            a, b = X[r1].astype(float), pd.to_numeric(cl[cv], errors="coerce")
            both = a.notna() & b.notna()
            rho = spearmanr(a[both], b[both])[0] if both.sum() > 10 and a[both].nunique() > 1 and b[both].nunique() > 1 else np.nan
            rows.append(dict(cohort=c, r1=r1, clinical=cv, n=len(pids), clin_cov=b.notna().mean(), r1_cov=a.notna().mean(),
                             both=both.mean(), r1_fills_missing=(a.notna() & b.isna()).mean(), spearman=rho))
        # R1 fields with no clinical counterpart
        for r1 in ["lvi", "pni", "margin_pos", "necrosis"]:
            rows.append(dict(cohort=c, r1=r1, clinical="-", n=len(pids), clin_cov=np.nan, r1_cov=X[r1].notna().mean(),
                             both=np.nan, r1_fills_missing=X[r1].notna().mean(), spearman=np.nan))
    df = pd.DataFrame(rows); df.to_csv("../results/report/r1_overlap.csv", index=False)
    s = df.groupby(["r1", "clinical"]).agg(clin_cov=("clin_cov", "mean"), r1_cov=("r1_cov", "mean"), both=("both", "mean"),
                                            fills=("r1_fills_missing", "mean"), rho_median=("spearman", "median"),
                                            rho_min=("spearman", "min"), rho_max=("spearman", "max"))
    print(s.round(3).to_string())
    print(df[df.r1 == "grade"][["cohort", "clin_cov", "r1_cov", "r1_fills_missing", "spearman"]].round(2).to_string())


if __name__ == "__main__":
    main()
