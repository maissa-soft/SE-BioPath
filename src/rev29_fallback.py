"""Revision 29: fallback for diverged per-cohort CoxNet fits, applied to the saved fold predictions.

With a clinical penalty factor of 0.1, some CoxNet fits still diverge in one or two outer folds (risk scores up to
|1e3|). For each endpoint, cohort, CoxNet variant and outer fold, a fit is called divergent when its held-out risk
scores exceed DIVERGE in absolute value, are not finite, or are constant; its risks in that fold are then replaced by
those of the ridge clinical Cox of the same fold (CoxPH clinical). The ridge clinical Cox is a model of the same
per-cohort family, fitted on the same training patients, so the replacement uses no test labels.

Input/output: ../results/TXT33{,_DSS,_PFS}/baselines_wide/fold{f}.json (originals kept in baselines_wide_rev28_backup)
Log: ../results/report/rev29_fallbacks.csv
Then run assemble_baselines_wide.py [os|dss|pfs].
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

DIVERGE = 20.0
NETS = ["CoxNet multimodal", "CoxNet multimodal + R1 + R2"]
R = Path("../results")
rows = []
for ep, d in [("os", "TXT33"), ("dss", "TXT33_DSS"), ("pfs", "TXT33_PFS")]:
    src = R / d / "baselines_wide"
    bak = R / d / "baselines_wide_rev28_backup"
    if not bak.exists():
        bak.mkdir()
        for f in range(5):
            shutil.copy(src / f"fold{f}.json", bak / f"fold{f}.json")
    for f in range(5):
        F = json.load(open(bak / f"fold{f}.json"))           # always start from the untouched predictions
        for c, v in F.items():
            for m in NETS:
                r = np.asarray(v["risks"][m], float)
                mx = float(np.nanmax(np.abs(r))) if np.isfinite(r).any() else np.inf
                bad = (not np.all(np.isfinite(r))) or mx > DIVERGE or float(np.std(r)) == 0.0
                if bad:
                    v["risks"][m] = list(v["risks"]["CoxPH clinical"])
                rows.append(dict(endpoint=ep, cohort=c, fold=f, model=m, max_abs_risk=mx, replaced=bad))
        json.dump(F, open(src / f"fold{f}.json", "w"))
df = pd.DataFrame(rows)
df.to_csv(R / "report" / "rev29_fallbacks.csv", index=False)
rep = df[df.replaced]
print(f"{len(rep)} of {len(df)} fold fits replaced")
print(rep[["endpoint", "cohort", "model", "fold", "max_abs_risk"]].to_string(index=False))
