"""TCGA-BRCA only: paired bootstrap of the C-index difference between SE-BioPath and comparators.
Patients resampled within each outer test fold (1,000 replicates); C = mean over the 5 outer folds."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import review_stats as RS
from review2_stats import build_oof
R = Path("../results"); B = 1000; rng = np.random.default_rng(0)

def boot(t, e, folds, ra, rb):
    def cmean(idxs, r): return np.mean([concordance_index(t[ix], -r[ix], e[ix]) for ix in idxs])
    obs_a, obs_b = cmean(folds, ra), cmean(folds, rb)
    d = []
    while len(d) < B:
        idxs = [rng.choice(f, len(f)) for f in folds]
        try: d.append(cmean(idxs, ra) - cmean(idxs, rb))
        except ZeroDivisionError: continue   # resample without any event in a fold
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return obs_a, obs_b, obs_a - obs_b, lo, hi, float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))

def risk(p): return np.array(json.load(open(p))["oof_risk"], float)

def main():
    global rng
    rows = []
    # ---- OS
    t, e, folds = RS.load("BRCA")
    for d in ["POOLED/ridge_33", "POOLED/mlp_33"]: build_oof(R / d)
    os_models = {"SE-BioPath": "TXT33/T3/P1/BRCA.json", "SE-BioPath, no report": "PRE33/P1/BRCA.json",
                 "Pooled ridge Cox": "POOLED/ridge_33/P1/BRCA.json", "Pooled MLP": "POOLED/mlp_33/P1/BRCA.json",
                 "Cox age + stage (+ grade)": "BRCA/CoxPH_age+stage+grade.json", "Ridge clinical Cox": "TXT33/baselines/BRCA/CoxPH_clinical.json",
                 "CoxNet multimodal + R1 + R2": "TXT33/baselines/BRCA/CoxNet_multimodal_+_R1_+_R2.json"}
    A = risk(R / os_models["SE-BioPath"])
    for k, p in os_models.items():
        if k == "SE-BioPath": continue
        a, b, dd, lo, hi, pv = boot(t, e, folds, A, risk(R / p))
        rows.append(dict(endpoint="OS", comparator=k, C_SE=a, C_comp=b, diff=dd, lo95=lo, hi95=hi, p=pv)); print(rows[-1], flush=True)
    # ---- DSS
    from review2_linear import setup
    data, jf, F = setup("dss")
    L = data["BRCA"]["labels"]; t, e = L.os_time.values.astype(float), L.os_event.values.astype(bool)
    folds = [F["BRCA"][f][1] for f in range(5)]
    for d in ["POOLED_DSS/ridge_33", "POOLED_DSS/mlp_33"]: build_oof(R / d)
    ds_models = {"SE-BioPath": "TXT33_DSS/T3/P1/BRCA.json", "SE-BioPath, no report": "PRE33_DSS/P1/BRCA.json",
                 "Pooled ridge Cox": "POOLED_DSS/ridge_33/P1/BRCA.json", "Pooled MLP": "POOLED_DSS/mlp_33/P1/BRCA.json",
                 "Ridge clinical Cox": "TXT33_DSS/baselines/BRCA/CoxPH_clinical.json",
                 "CoxNet multimodal + R1 + R2": "TXT33_DSS/baselines/BRCA/CoxNet_multimodal_+_R1_+_R2.json"}
    A = risk(R / ds_models["SE-BioPath"])
    for k, p in ds_models.items():
        if k == "SE-BioPath": continue
        a, b, dd, lo, hi, pv = boot(t, e, folds, A, risk(R / p))
        rows.append(dict(endpoint="DSS", comparator=k, C_SE=a, C_comp=b, diff=dd, lo95=lo, hi95=hi, p=pv)); print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv("../results/report/brca_stats.csv", index=False)


if __name__ == "__main__":
    main()
