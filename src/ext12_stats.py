"""
15 - Part 11 of the pre-registered extension: rank ensemble V2 + CoxNet and significance tests on 12 cohorts.

Per cohort: V2 and the ensemble vs each of the 3 baselines -> fold differences, Nadeau-Bengio corrected t-test,
bootstrap 95% CI (patients resampled within each test fold), Holm correction over the 6 comparisons of the cohort.
Across cohorts: mean C difference over the 12 cohorts with a hierarchical bootstrap CI (patients resampled within
folds within cohorts) and the number of cohorts where the proposed model is >= the baseline.
Usage: python ext12_stats.py [--endpoint os|dss] [--variant V2]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy import stats

from analyze import holm, nadeau_bengio

COHORTS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
BASE = {"CoxPH age+stage(+grade)": "CoxPH_age+stage+grade", "CoxPH clinical": "CoxPH_clinical",
        "CoxNet multimodal": "CoxNet_multimodal"}


def fold_c(t, e, r, folds):
    return np.array([concordance_index(t[te], -r[te], e[te]) for te in folds])


def rank_ensemble(a, b, folds):
    out = np.zeros(len(a))
    for te in folds:
        out[te] = (stats.rankdata(a[te]) + stats.rankdata(b[te])) / (2 * len(te))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="os", choices=["os", "dss"])
    ap.add_argument("--variant", default="V2")
    ap.add_argument("--src", default=None, help="folder with per-cohort JSON (default results/EXT12[_DSS]/<variant>)")
    ap.add_argument("--ref", default=None, help="extra comparator folder (e.g. V2) added as a baseline")
    a = ap.parse_args()
    R = Path("../results" if a.endpoint == "os" else "../results_DSS")
    E = Path("../results/EXT12" if a.endpoint == "os" else "../results/EXT12_DSS") / a.variant
    if a.src:
        E = Path(a.src)
    if a.ref:
        BASE["SE-BioPath V2 (12 cohorts)" if "EXT12" in a.ref else "SE-BioPath reference"] = None
    rng = np.random.default_rng(0)
    rows, per, boot_data = [], {}, {}
    for c in COHORTS:
        s = json.load(open(R / c / "_split.json")); t, e = np.array(s["time"]), np.array(s["event"])
        folds = [np.array(x) for x in s["folds"]]
        risks = {k: np.array(json.load(open((R / c / f"{f}.json") if f else (Path(a.ref) / f"{c}.json")))["oof_risk"], float) for k, f in BASE.items()}
        v = np.array(json.load(open(E / f"{c}.json"))["oof_risk"], float)
        risks[f"SE-BioPath {a.variant}"] = v
        risks[f"Ensemble {a.variant} + CoxNet"] = rank_ensemble(v, risks["CoxNet multimodal"], folds)
        fc = {k: fold_c(t, e, r, folds) for k, r in risks.items()}
        per[c] = {k: (float(x.mean()), float(x.std(ddof=1))) for k, x in fc.items()}
        boot_data[c] = (t, e, folds, risks)
        n = len(t); block = []
        for pm in [f"SE-BioPath {a.variant}", f"Ensemble {a.variant} + CoxNet"]:
            for bm in BASE:
                d = fc[pm] - fc[bm]; m, p = nadeau_bengio(d, n * 0.8, n * 0.2)
                bs = []
                for _ in range(500):
                    dd = []
                    for te in folds:
                        i = rng.choice(te, len(te), replace=True)
                        if e[i].sum() < 2:
                            continue
                        dd.append(concordance_index(t[i], -risks[pm][i], e[i]) - concordance_index(t[i], -risks[bm][i], e[i]))
                    bs.append(np.mean(dd))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                block.append(dict(cohort=c, proposed=pm, baseline=bm, delta=m, p_nb=p, ci_lo=lo, ci_hi=hi))
        for b, ph in zip(block, holm([b["p_nb"] for b in block])):
            b["p_holm"] = ph
        rows += block
    st = pd.DataFrame(rows)
    tag = f"{a.variant}_{a.endpoint}"
    out = Path("../results/report"); st.to_csv(out / f"ext12_stats_{tag}.csv", index=False, float_format="%.4f")
    tab = pd.DataFrame({c: {k: f"{m:.3f} ± {s_:.3f}" for k, (m, s_) in per[c].items()} for c in COHORTS}).T
    tab.to_csv(out / f"ext12_table_{tag}.csv")
    print(tab.to_string())

    # ---------------- across cohorts: mean difference + hierarchical bootstrap
    print("\nAcross the 12 cohorts (mean of per-cohort C):")
    summ = []
    for pm in [f"SE-BioPath {a.variant}", f"Ensemble {a.variant} + CoxNet"]:
        for bm in list(BASE) + ["best baseline per cohort"]:
            def bestb(c):
                return max([k for k in BASE if not k.startswith("SE-BioPath")], key=lambda k: per[c][k][0])
            ds = [per[c][pm][0] - per[c][bestb(c) if bm == "best baseline per cohort" else bm][0] for c in COHORTS]
            wins = int(sum(x >= 0 for x in ds))
            bs = []
            for _ in range(300):
                acc = []
                for c in COHORTS:
                    t, e, folds, risks = boot_data[c]; b_ = bestb(c) if bm == "best baseline per cohort" else bm
                    dd = []
                    for te in folds:
                        i = rng.choice(te, len(te), replace=True)
                        if e[i].sum() < 2:
                            continue
                        dd.append(concordance_index(t[i], -risks[pm][i], e[i]) - concordance_index(t[i], -risks[b_][i], e[i]))
                    acc.append(np.mean(dd))
                bs.append(np.mean(acc))
            lo, hi = np.percentile(bs, [2.5, 97.5]); p = 2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean())
            summ.append(dict(proposed=pm, baseline=bm, mean_delta=float(np.mean(ds)), ci_lo=lo, ci_hi=hi, p_boot=p, cohorts_ge=wins))
            print(f"  {pm:28s} vs {bm:26s}: mean Δ={np.mean(ds):+.4f} [{lo:+.4f}; {hi:+.4f}] p={p:.3f}  (≥ in {wins}/12)")
    pd.DataFrame(summ).to_csv(out / f"ext12_pooled_{tag}.csv", index=False, float_format="%.4f")
    print("\nPer-cohort significant results (p_holm < 0.05):")
    print(st[st.p_holm < 0.05][["cohort", "proposed", "baseline", "delta", "ci_lo", "ci_hi", "p_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
