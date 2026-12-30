"""
Repeated cross-validation (review point g): outer-fold seeds 2024 (main), 7 and 99.
For each seed: mean over cohorts of the fold-mean Harrell C for T3, T0 and the pooled ridge (33 types, +/- report);
differences T3-T0, T3-ridge, ridge-ridge_norep; mean over seeds and across-seed sd.
Output: ../results/report/repeated_cv.csv
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]


def fold_mean(d):
    if not (d / "fold4.json").exists():
        return None
    F = [json.load(open(d / f"fold{f}.json")) for f in range(5)]
    return {c: float(np.mean([fo["variants"]["P1"][c]["cindex"] for fo in F])) for c in C}


def main():
    rows = []
    for s in [2024, 7, 99]:
        sx = "" if s == 2024 else f"_seed{s}"
        M = {"T3": fold_mean(R / f"TXT33{sx}" / "T3"),
             "T0": fold_mean(R / f"TXT33{sx}" / "T0") if s != 2024 else fold_mean(R / "PRE33"),
             "ridge33": fold_mean(R / f"POOLED{sx}" / "ridge_33"), "ridge33_norep": fold_mean(R / f"POOLED{sx}" / "ridge_33_norep")}
        for k, v in M.items():
            if v:
                rows.append(dict(seed=s, model=k, mean=np.mean(list(v.values())), **v))
        for a, b in [("T3", "T0"), ("T3", "ridge33"), ("ridge33", "ridge33_norep")]:
            if M[a] and M[b]:
                d = [M[a][c] - M[b][c] for c in C]
                rows.append(dict(seed=s, model=f"{a}-{b}", mean=np.mean(d), wins=int(sum(x >= 0 for x in d))))
    df = pd.DataFrame(rows); df.to_csv(R / "report" / "repeated_cv.csv", index=False)
    print(df[["seed", "model", "mean"] + (["wins"] if "wins" in df else [])].round(4).to_string())
    print(df.groupby("model")["mean"].agg(["mean", "std", "count"]).round(4))


if __name__ == "__main__":
    main()
