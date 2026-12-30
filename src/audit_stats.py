"""Information audit (pooled ridge Cox, 33 types, OS, outer-fold seed 2024).
Added value of each modality given the three others, and over clinical variables alone.
Usage (from src/): python audit_stats.py [--B 300]  -> ../results/report/audit_modalities.csv, audit_percohort.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import review_stats as RS
from review2_stats import build_oof

R = Path("../results"); PM = R / "REV2_POOLED_MOD"; COH = RS.COHORTS
SETS = ["full", "rep_expr_alt", "clin_expr_alt", "clin_rep_alt", "clin_rep_expr",
        "clin", "rep", "expr", "alt", "clin_rep", "clin_expr", "clin_alt"]
PAIRS = [("full", "rep_expr_alt", "clinical | others"), ("full", "clin_expr_alt", "report | others"),
         ("full", "clin_rep_alt", "expression | others"), ("full", "clin_rep_expr", "alterations | others"),
         ("clin_rep", "clin", "report | clinical"), ("clin_expr", "clin", "expression | clinical"),
         ("clin_alt", "clin", "alterations | clinical")]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=300); a = ap.parse_args(); RS.B = a.B
    for s in SETS:
        assert build_oof(PM / f"ridge_{s}"), s
        RS.SRC[s] = (lambda d: lambda c: d / "P1" / f"{c}.json")(PM / f"ridge_{s}")
        for c in COH:
            RS.CACHE[(s, c)] = np.array(json.load(open(RS.SRC[s](c)))["oof_risk"], float)
    means = {s: {c: json.load(open(RS.SRC[s](c)))["mean"] for c in COH} for s in SETS}
    pd.DataFrame(means).T.assign(Mean=lambda d: d.mean(1)).round(3).to_csv(R / "report" / "audit_means.csv")
    data = {c: RS.load(c) for c in COH}; rng = np.random.default_rng(0); rows, per_rows = [], []
    for x, y, lab in PAIRS:
        obs, bt, per = RS.compare(x, y, data, rng)
        for j, met in enumerate(["Harrell C", "Uno C (60 mo)", "AUC 36 mo", "AUC 60 mo"]):
            bj = bt[:, j][~np.isnan(bt[:, j])]
            lo, hi = np.percentile(bj, [2.5, 97.5])
            rows.append(dict(effect=lab, metric=met, diff=obs[j], lo95=lo, hi95=hi,
                             p=float(min(1, 2 * min((bj <= 0).mean(), (bj >= 0).mean()))),
                             cohorts_ge=int(sum(per[c][j] >= 0 for c in COH))))
        per_rows.append(dict(effect=lab, **{c: per[c][0] for c in COH}))
        print(f"{lab:24s} {rows[-4]['diff']:+.4f} [{rows[-4]['lo95']:+.4f}; {rows[-4]['hi95']:+.4f}] p={rows[-4]['p']:.3f} {rows[-4]['cohorts_ge']}/12", flush=True)
    pd.DataFrame(rows).to_csv(R / "report" / "audit_modalities.csv", index=False)
    pd.DataFrame(per_rows).set_index("effect").round(3).to_csv(R / "report" / "audit_percohort.csv")

if __name__ == "__main__":
    main()
