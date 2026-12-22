"""
17 - METABRIC, 12-cohort V2: C by ER status (comparison with PREDICT / MammaPrint), and added value beyond the
clinical Cox score (likelihood-ratio test, HR per SD, Uno C and AUC at 5 / 10 years of clinical vs clinical + V2).
Usage: python ext12_metabric_extra.py  -> results/report/ext12_metabric_extra.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy import stats

from added_value import lrt, uno_auc

E = Path("../results/EXTERNAL")
rows = []
er = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))["clin"]["ER"].values
for ep in ["os", "dss"]:
    z = dict(np.load(E / f"risks_train-{ep}_eval-{ep}.npz")); t, e = z["time"], z["event"]
    v2 = np.load(E / f"risk_ext12_V2_{ep}.npy")
    models = {"CoxPH clinical (core)": z["CoxPH clinical (core)"], "CoxNet multimodal": z["CoxNet multimodal"],
              "Ensemble 4-cohort joint + CoxNet": z["Ensemble: joint (linear clin) + CoxNet"],
              "SE-BioPath 12-cohort V2": v2,
              "Ensemble V2 + CoxNet": (stats.rankdata(v2) + stats.rankdata(z["CoxNet multimodal"])) / (2 * len(t))}
    clin = z["CoxPH clinical (core)"]
    df = pd.DataFrame(dict(t=t, e=e, clin=stats.zscore(clin), omic=stats.zscore(v2)))
    comb = CoxPHFitter().fit(df, "t", "e").predict_partial_hazard(df[["clin", "omic"]]).values.ravel()
    for k, r in list(models.items()) + [("Clinical + V2 (Cox on both scores)", np.log(comb))]:
        row = dict(endpoint=ep.upper(), model=k, C=concordance_index(t, -r, e),
                   C_ERpos=concordance_index(t[er == "Positive"], -r[er == "Positive"], e[er == "Positive"]),
                   C_ERneg=concordance_index(t[er == "Negative"], -r[er == "Negative"], e[er == "Negative"]))
        uno, auc = uno_auc(t, e, r, [60.0, 120.0], tau=120.0)
        row.update(uno_C_10y=uno, AUC_5y=auc.get(60.0), AUC_10y=auc.get(120.0))
        rows.append(row)
    for nm, om in [("SE-BioPath 12-cohort V2", v2), ("CoxNet multimodal", z["CoxNet multimodal"])]:
        st, p, hr, ci = lrt(t, e, clin, om)
        rows.append(dict(endpoint=ep.upper(), model=f"LRT clinical + {nm}", LR_chi2=st, LR_p=p, HR_per_SD=hr, HR_lo=ci[0], HR_hi=ci[1]))
out = pd.DataFrame(rows)
out.to_csv("../results/report/ext12_metabric_extra.csv", index=False, float_format="%.4g")
pd.set_option("display.width", 250)
print(out.round(4).to_string())
