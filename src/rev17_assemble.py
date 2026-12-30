import json
import numpy as np
def assemble(d, cohorts):
    """fold files -> P1/<cohort>.json (out-of-fold risks in cohort order)"""
    if (d / "P1").exists() or not (d / "fold4.json").exists():
        return
    (d / "P1").mkdir()
    F = [json.load(open(d / f"fold{f}.json"))["variants"]["P1"] for f in range(5)]
    for c in cohorts:
        n = sum(len(F[f][c]["test_idx"]) for f in range(5)); r = np.full(n, np.nan)
        for f in range(5):
            r[np.array(F[f][c]["test_idx"])] = F[f][c]["risk"]
        json.dump(dict(cohort=c, oof_risk=r.tolist()), open(d / "P1" / f"{c}.json", "w"))
