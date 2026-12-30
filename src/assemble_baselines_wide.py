"""Assemble TXT33/baselines_wide/fold*.json into per-cohort OOF files TXT33/baselines_wide/<cohort>/<model>.json
(same format as TXT33/baselines/<cohort>/<model>.json) and summarise how often each grid selected a bound."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
EP = sys.argv[1] if len(sys.argv) > 1 else "os"
R = Path("../results/TXT33/baselines_wide" if EP == "os" else f"../results/TXT33_{EP.upper()}/baselines_wide")
COH = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
F = [json.load(open(R / f"fold{f}.json")) for f in range(5)]
for c in COH:
    n = sum(len(F[f][c]["test_idx"]) for f in range(5))
    for m in F[0][c]["risks"]:
        r = np.full(n, np.nan)
        for f in range(5):
            r[F[f][c]["test_idx"]] = F[f][c]["risks"][m]
        assert not np.isnan(r).any(), (c, m)
        (R / c).mkdir(exist_ok=True)
        out = {"oof_risk": r.tolist()}
        if all("train_stats" in F[f][c] for f in range(5)):      # rev29: per-fold mean/SD of the training risks
            fold_of = np.zeros(n, int)
            for f in range(5):
                fold_of[F[f][c]["test_idx"]] = f
            out.update(fold_of=fold_of.tolist(), train_mean=[F[f][c]["train_stats"][m][0] for f in range(5)],
                       train_sd=[F[f][c]["train_stats"][m][1] for f in range(5)])
        json.dump(out, open(R / c / (m.replace(" ", "_") + ".json"), "w"))
P = pd.read_csv("../results/report/percohort_penalties" + ("" if EP == "os" else "_" + EP) + ".csv")
print(P.groupby("model")[["orig_at_bound", "wide_at_bound"]].sum().astype(int).assign(n=P.groupby("model").size()))
if "pf_selected" in P:
    print(P[P.model.str.startswith("CoxNet")].groupby("model").pf_selected.value_counts().unstack(fill_value=0))
    print("fallbacks / divergences:"); print(P[P.note.fillna("") != ""][["fold", "cohort", "model", "note"]].to_string())
print(P.groupby("model").alpha_wide.value_counts().unstack(fill_value=0))
