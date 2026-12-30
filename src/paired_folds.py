"""
Paired comparison of two runs that share their own outer folds (site-grouped or other fold seeds):
reads fold{f}.json (variants.P1[cohort].test_idx / risk) of two result folders, Harrell C per fold,
mean over folds and cohorts, hierarchical bootstrap (patients within test folds), 1000 replicates.
Usage: python paired_folds.py DIR_A DIR_B [--label ...]  -> prints one line, appends to ../results/report/paired_folds.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]


def load(d):
    F = [json.load(open(Path(d) / f"fold{f}.json")) for f in range(5)]
    return {c: [(np.array(fo["variants"]["P1"][c]["test_idx"]), np.array(fo["variants"]["P1"][c]["risk"], float)) for fo in F] for c in C}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--label", default=""); ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args(); A, Bd = load(a.a), load(a.b); rng = np.random.default_rng(0)
    TE = {}
    for c in C:
        s = json.load(open(R / c / "_split.json")); TE[c] = (np.array(s["time"], float), np.array(s["event"], bool))
    def diff(boot):
        ds = []
        for c in C:
            t, e = TE[c]; per = []
            for (ia, ra), (ib, rb) in zip(A[c], Bd[c]):
                assert np.array_equal(ia, ib), "folds differ"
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
    meanA = np.mean([np.mean([concordance_index(TE[c][0][i], -r, TE[c][1][i]) for i, r in A[c]]) for c in C])
    row = dict(label=a.label, A=a.a, B=a.b, meanA=meanA, diff=obs.mean(), lo95=lo, hi95=hi, lo90=l9, hi90=h9, p=p, wins=int((obs >= 0).sum()))
    print(f"{a.label}: A={meanA:.4f} dC={obs.mean():+.4f} [{lo:+.4f};{hi:+.4f}] 90%[{l9:+.4f};{h9:+.4f}] p={p:.3f} wins={row['wins']}/12", flush=True)
    out = R / "report" / "paired_folds.csv"
    pd.concat([pd.read_csv(out)] if out.exists() else [] + [], ignore_index=True) if False else None
    df = pd.read_csv(out) if out.exists() else pd.DataFrame()
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(out, index=False)


if __name__ == "__main__":
    main()
