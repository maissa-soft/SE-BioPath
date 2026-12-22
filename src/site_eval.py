"""
Point 2 - hospital-held-out validation (outer folds grouped by tissue source site, txt33.py --site).
For every evaluated cohort, the test hospitals of a fold never contribute training patients of that cohort.
Compares the final model (T3, with report) with the same model without report (T0) and with the baselines
(fitted on the same site-grouped folds). C = mean over folds of Harrell's C, then mean over the 12 cohorts.
Uncertainty: hierarchical bootstrap (patients resampled within each test fold, 1000 replicates).
Output: ../results/report/site_heldout.{csv,json}
"""
import json, pickle
from pathlib import Path

import numpy as np, pandas as pd
from lifelines.utils import concordance_index

TARGETS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
R = Path("../results/TXT33_SITE")
N_BOOT = 1000
import sys
FINAL = sys.argv[1] if len(sys.argv) > 1 else "T3"
BASE = sys.argv[2] if len(sys.argv) > 2 else "baselines"
SUFFIX = "" if FINAL == "T3" else "_" + FINAL


def c_index(t, e, r):
    try:
        return concordance_index(t, -r, e)
    except ZeroDivisionError:
        return np.nan


def main():
    lab = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb"))["labels"] for c in TARGETS}
    models = {}                                   # name -> cohort -> list of (test_idx, risk) per fold
    for f in range(5):
        for v, name in [(FINAL, "SE-BioPath (4 modalities)"), ("T0", "SE-BioPath without report")] + ([("T3", "SE-BioPath, report R1 + R2")] if FINAL != "T3" else []):
            o = json.load(open(R / v / f"fold{f}.json"))["variants"]["P1"]
            for c in TARGETS:
                models.setdefault(name, {}).setdefault(c, []).append((np.array(o[c]["test_idx"]), np.array(o[c]["risk"])))
        b = json.load(open(R / BASE / f"fold{f}.json"))
        for c in TARGETS:
            for k, r in b[c]["risks"].items():
                models.setdefault(k, {}).setdefault(c, []).append((np.array(b[c]["test_idx"]), np.array(r)))
    names = list(models)
    rng = np.random.default_rng(0)
    point = {n: {c: np.nanmean([c_index(lab[c].os_time.values[i], lab[c].os_event.values[i], r) for i, r in models[n][c]])
                 for c in TARGETS} for n in names}
    boot = {n: np.zeros(N_BOOT) for n in names}
    for b in range(N_BOOT):
        per_c = {n: [] for n in names}
        for c in TARGETS:
            t, e = lab[c].os_time.values, lab[c].os_event.values
            samp = [rng.integers(0, len(i), len(i)) for i, _ in models[names[0]][c]]
            for n in names:
                per_c[n].append(np.nanmean([c_index(t[i][s], e[i][s], r[s]) for (i, r), s in zip(models[n][c], samp)]))
        for n in names:
            boot[n][b] = np.nanmean(per_c[n])
    tab = pd.DataFrame(point).T[TARGETS]; tab["Mean"] = tab.mean(1)
    ref = "SE-BioPath (4 modalities)"
    comp = {}
    for n in names:
        if n == ref:
            continue
        d = boot[ref] - boot[n]; pt = tab.loc[ref, "Mean"] - tab.loc[n, "Mean"]
        comp[n] = dict(delta=float(pt), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                       p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
                       n_ge=int((tab.loc[ref, TARGETS] >= tab.loc[n, TARGETS]).sum()))
    Path("../results/report").mkdir(exist_ok=True)
    tab.round(4).to_csv(f"../results/report/site_heldout{SUFFIX}.csv")
    json.dump(comp, open(f"../results/report/site_heldout{SUFFIX}.json", "w"), indent=1)
    print(tab.round(3).to_string())
    for n, v in comp.items():
        print(f"{ref} vs {n}: Δ={v['delta']:+.4f} [{v['lo']:+.4f}; {v['hi']:+.4f}] p={v['p']:.3f} (≥ in {v['n_ge']}/12)")


if __name__ == "__main__":
    main()
