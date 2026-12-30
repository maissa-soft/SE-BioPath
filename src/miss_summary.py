"""
23 - Summary of the missing-modality study: per-cohort metrics, shortcut index, pooled comparisons (H2-H4).

Metrics per outer fold and cohort, averaged over folds:
  C_within  : pair-weighted mean of C within missingness patterns (primary)
  C_global  : Harrell's C on all test patients;  C_complete / C_incomplete : on each subgroup
  shortcut  : C_global - C_within
Usage: python miss_summary.py
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from pretrain33 import TARGETS

R = Path("../results/MISS33"); OUTR = Path("../results/report")
BASE = ["CoxPH age+stage(+grade)", "CoxPH clinical", "CoxNet multimodal", "S: missingness pattern only"]
VARS = ["M0", "M1", "M2", "M3"]
rng = np.random.default_rng(0)


def c(t, e, r):
    try:
        return concordance_index(t, -r, e)
    except ZeroDivisionError:
        return np.nan


def npairs(t, e):
    return sum((t > ti).sum() for ti, ei in zip(t, e) if ei)


def c_within(t, e, r, p):
    num = den = 0.0
    for k in np.unique(p):
        m = p == k; n = npairs(t[m], e[m])
        if n:
            num += c(t[m], e[m], r[m]) * n; den += n
    return num / den if den else np.nan


def metrics(t, e, r, p, inc):
    out = dict(C_within=c_within(t, e, r, p), C_global=c(t, e, r),
               C_complete=c(t[~inc], e[~inc], r[~inc]) if (~inc).sum() > 5 else np.nan,
               C_incomplete=c(t[inc], e[inc], r[inc]) if inc.sum() > 5 and e[inc].sum() > 1 else np.nan)
    out["shortcut"] = out["C_global"] - out["C_within"]
    return out


def main():
    lab = {}
    for co in TARGETS:
        d = pickle.load(open(f"../data/processed_full/{co}.pkl", "rb"))
        av = d["avail"][["expr", "mut", "cna"]].values
        lab[co] = (d["labels"]["os_time"].values.astype(float), d["labels"]["os_event"].values.astype(float),
                   av[:, 0] * 4 + av[:, 1] * 2 + av[:, 2], av.min(1) == 0)
    risks = {co: {} for co in TARGETS}; folds = {co: [] for co in TARGETS}
    for f in range(5):
        pb = R / "baselines" / f"fold{f}.json"
        if not pb.exists():
            continue
        b = json.load(open(pb))
        for co in TARGETS:
            te = np.array(b[co]["test_idx"]); folds[co].append(te)
            for m, r in b[co]["risks"].items():
                risks[co].setdefault(m, {})[f] = np.array(r)
        for v in VARS:
            p = R / v / f"fold{f}.json"
            if p.exists():
                o = json.load(open(p))
                for co in TARGETS:
                    risks[co].setdefault(v, {})[f] = np.array(o["cohorts"][co]["risk"])
    models = [m for m in BASE + VARS if all(len(risks[co].get(m, {})) == 5 for co in TARGETS)]
    print("complete models:", models)
    rows = []
    for co in TARGETS:
        t, e, p, inc = lab[co]
        for m in models:
            per = []
            for f, te in enumerate(folds[co]):
                r = risks[co][m][f]; tt, ee, pp, ii = t[te], e[te], p[te], inc[te]
                if m == "M0":                     # complete-case model: complete test patients only
                    k = ~ii; per.append(dict(C_complete=c(tt[k], ee[k], r[k])))
                else:
                    per.append(metrics(tt, ee, r, pp, ii))
            row = dict(cohort=co, model=m, **pd.DataFrame(per).mean().to_dict())
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUTR / "miss_metrics.csv", index=False, float_format="%.4f")
    for col in ["C_within", "C_global", "C_complete", "C_incomplete", "shortcut"]:
        tab = T.pivot(index="cohort", columns="model", values=col).loc[TARGETS, models]
        tab.loc["Mean"] = tab.mean()
        print(f"\n=== {col} ===\n{tab.round(3).to_string()}")
        tab.to_csv(OUTR / f"miss_{col}.csv", float_format="%.4f")

    # ---------------- pooled comparisons (hierarchical bootstrap over patients within folds within cohorts)
    def stat(m, col, co, idxs):
        t, e, p, inc = lab[co]; vals = []
        for f, te in enumerate(folds[co]):
            sel = te[idxs[f]] if idxs is not None else te
            pos = np.searchsorted(te, sel) if idxs is None else idxs[f]
            r = risks[co][m][f][pos if idxs is not None else slice(None)]
            tt, ee, pp, ii = t[sel], e[sel], p[sel], inc[sel]
            if col == "C_complete":
                k = ~ii; vals.append(c(tt[k], ee[k], r[k]))
            elif col == "C_within":
                vals.append(c_within(tt, ee, r, pp))
            else:
                vals.append(c(tt, ee, r))
        return np.nanmean(vals)

    comps = [("M2", "M1", "C_within"), ("M2", "M1", "C_global"), ("M1", "M0", "C_complete"), ("M2", "M0", "C_complete"),
             ("M3", "M2", "C_within"), ("M3", "M0", "C_complete")]
    comps += [(v, b, "C_within") for v in ["M1", "M2", "M3"] for b in BASE[:3]]
    out = []
    for a_, b_, col in comps:
        if a_ not in models or b_ not in models:
            continue
        d0 = np.mean([stat(a_, col, co, None) - stat(b_, col, co, None) for co in TARGETS])
        bs = []
        for _ in range(200):
            acc = []
            for co in TARGETS:
                idxs = [rng.integers(0, len(te), len(te)) for te in folds[co]]
                acc.append(stat(a_, col, co, idxs) - stat(b_, col, co, idxs))
            bs.append(np.nanmean(acc))
        bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5]); pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        out.append(dict(a=a_, b=b_, metric=col, delta=d0, lo=lo, hi=hi, p=pv))
        print(f"{a_} vs {b_} [{col}]: Δ={d0:+.4f} [{lo:+.4f}; {hi:+.4f}] p={pv:.3f}", flush=True)
    pd.DataFrame(out).to_csv(OUTR / "miss_pooled.csv", index=False, float_format="%.4f")
    inner = {v: np.mean([json.load(open(R / v / f"fold{f}.json"))["inner_best"] for f in range(5)]) for v in VARS if v in models}
    print("inner C (within patterns):", {k: round(x, 4) for k, x in inner.items()})
    json.dump(inner, open(OUTR / "miss_inner.json", "w"), indent=1)


if __name__ == "__main__":
    main()
