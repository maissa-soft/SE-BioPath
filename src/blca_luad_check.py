"""Diagnostic for the BLCA/LUAD coincidence of Table main (OS, seed 2024): distinct patients, distinct
risk vectors, C recomputed with two implementations from the raw out-of-fold risks, fold-wise values, and the
same contrast on the other outer-fold seeds (7, 99)."""
import json, os
import numpy as np
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored as cic
R = "../results"
S = {c: json.load(open(f"{R}/{c}/_split.json")) for c in ["BLCA", "LUAD"]}
print("patients", {c: len(s["patients"]) for c, s in S.items()}, "overlap", len(set(S["BLCA"]["patients"]) & set(S["LUAD"]["patients"])))
def oof(d, c, n):
    r = np.full(n, np.nan)
    for k in range(5):
        v = json.load(open(f"{d}/fold{k}.json"))["variants"]["P1"][c]; r[np.array(v["test_idx"])] = v["risk"]
    return r
for seed, runs in [("2024", {"final": "TXT33/T3", "no report": "PRE33", "ridge": "POOLED/ridge_33", "ridge no report": "POOLED/ridge_33_norep"}),
                   ("7", {"final": "TXT33_seed7/T3", "ridge": "POOLED_seed7/ridge_33"}),
                   ("99", {"final": "TXT33_seed99/T3", "ridge": "POOLED_seed99/ridge_33"})]:
    for nm, d in runs.items():
        out = []
        for c, s in S.items():
            t, e = np.array(s["time"], float), np.array(s["event"], float); r = oof(f"{R}/{d}", c, len(t))
            if seed == "2024":
                folds = [np.array(f) for f in s["folds"]]
            else:
                folds = [np.array(json.load(open(f"{R}/{d}/fold{k}.json"))["variants"]["P1"][c]["test_idx"]) for k in range(5)]
            a = [concordance_index(t[f], -r[f], e[f]) for f in folds]; b = [cic(e[f].astype(bool), t[f], r[f])[0] for f in folds]
            assert np.allclose(a, b)
            out.append(f"{c} {np.mean(a):.4f} (folds {', '.join(f'{x:.3f}' for x in a)})")
        print(f"seed {seed:>4} {nm:<16}", " | ".join(out))
