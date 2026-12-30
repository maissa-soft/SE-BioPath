"""
30 - Pathology report as privileged information (teacher -> student rank distillation).

Teacher : T3 (P1 + report features R1 + R2), configuration and number of epochs chosen for the same outer fold
          (results/TXT33/T3/fold{f}.json). Its targets for the outer-training patients of the 12 evaluated
          cohorts are CROSS-FITTED: the outer-training part is split in 3 (stratified on cohort x event); each
          third is predicted by a teacher trained on the two other thirds (+ the 20 auxiliary studies). The outer
          test fold is never seen by any teacher. Targets are standardised within cohort.
Student : P1 (no report input at all), with exactly P1's configuration, epochs and seeds of the same fold
          (results/PRE33/fold{f}.json), trained with  L = L_Cox+rank + lambda * L_distill  (lambda = 1, tau = 1,
          fixed in advance; no selection on test folds). Auxiliary patients have no teacher target (ignored in
          L_distill). The only difference from P1 is the distillation term -> direct paired comparison with P1.
Usage: python priv33.py --folds 0 1 2 3 4        python priv33.py --metabric
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
from joint_cv import JointFeaturizer, cat
from train_utils import cindex, predict, subset, train_model
from txt33 import SPEC, TextJF

OUT = Path("../results/PRIV33")
LAMBDA, TAU, N_CROSS = 1.0, 1.0, 3
SMOKE_EP = None


def teacher_targets(f, data, folds, tjf):
    """Cross-fitted T3 risks for the outer-training patients of the 12 evaluated cohorts (TARGETS order)."""
    tf = json.load(open(f"../results/TXT33/T3/fold{f}.json"))
    cfg, n_ep = tf["cfg"], (SMOKE_EP or tf["n_epochs"])
    tr = {c: (folds[c][f][0] if c in P.TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
    tjf.fit(tr); meta = tjf.meta()
    D12 = cat([tjf.transform(c, tr[c]) for c in P.TARGETS])
    Daux = cat([tjf.transform(c, tr[c]) for c in data if c in P.AUX])
    se = D12["strata"] * 2 + D12["event"].astype(int)
    tgt = np.full(len(se), np.nan)
    for itr, iva in StratifiedKFold(N_CROSS, shuffle=True, random_state=P.OUTER_SEED + 7).split(se, se):
        rs = []
        for s in P.SEEDS[:2]:
            m, _, _ = train_model("sebiopath_cond", cfg, meta, cat([subset(D12, itr), Daux]), None, seed=s, max_epochs=n_ep)
            r = predict(m, subset(D12, iva), cfg=cfg)
            rs.append((r - r.mean()) / (r.std() + 1e-8))
        tgt[iva] = np.mean(rs, 0)
    for k in np.unique(D12["strata"]):                 # standardise within cohort
        m = D12["strata"] == k
        tgt[m] = (tgt[m] - tgt[m].mean()) / (tgt[m].std() + 1e-8)
    qual = {c: cindex(D12["time"][D12["strata"] == k], D12["event"][D12["strata"] == k], tgt[D12["strata"] == k])
            for k, c in enumerate(P.TARGETS)}
    return tgt, qual, cfg, n_ep, D12["time"]


def run_fold(f, data, folds, jf, tjf):
    t0 = time.time()
    tgt, qual, tcfg, tep, ttime = teacher_targets(f, data, folds, tjf)
    pf = json.load(open(f"../results/PRE33/fold{f}.json"))
    cfg = {**pf["cfg"], "distill": LAMBDA, "distill_tau": TAU}; n_ep = SMOKE_EP or pf["n_epochs"]
    tr = {c: (folds[c][f][0] if c in P.TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
    jf.fit(tr); meta = jf.meta()
    D12 = cat([jf.transform(c, tr[c]) for c in P.TARGETS])
    Daux = cat([jf.transform(c, tr[c]) for c in data if c in P.AUX])
    assert len(D12["time"]) == len(tgt) and np.allclose(D12["time"], ttime)
    D12["teacher"] = tgt.astype(np.float32)
    Daux["teacher"] = np.full(len(Daux["time"]), np.nan, np.float32)
    Dtr = cat([D12, Daux])
    Dte = {c: jf.transform(c, folds[c][f][1]) for c in P.TARGETS}
    res = {c: [] for c in P.TARGETS}
    for s in P.SEEDS:
        m, _, _ = train_model("sebiopath_cond", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
        for k, c in enumerate(P.TARGETS):
            Dc = subset(D12, np.where(D12["strata"] == k)[0])
            rtr = predict(m, Dc, cfg=cfg); mu, sd = rtr.mean(), rtr.std() + 1e-8
            res[c].append((predict(m, Dte[c], cfg=cfg) - mu) / sd)
    out = dict(fold=f, lambda_=LAMBDA, tau=TAU, cfg=cfg, n_epochs=n_ep, teacher_cfg=tcfg, teacher_epochs=tep,
               teacher_crossfit_C=qual, seconds=round(time.time() - t0), variants={"S": {}})
    for c in P.TARGETS:
        r = np.mean(res[c], 0)
        out["variants"]["S"][c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                       cindex=cindex(Dte[c]["time"], Dte[c]["event"], r),
                                       cindex_P1=pf["variants"]["P1"][c]["cindex"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    data = P.load("os")
    joint_cv.COHORTS = P.ALL
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=P.OUTER_SEED)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in P.TARGETS}
    tjf = TextJF({c: data[c] for c in P.TARGETS}).set_text(*SPEC["T3"])
    jf = JointFeaturizer({c: data[c] for c in P.TARGETS})
    assert tjf.expr_genes == jf.expr_genes
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v))
    tjf.data = data; jf.data = data
    if a.smoke:
        global SMOKE_EP
        P.SEEDS[:] = P.SEEDS[:2]; SMOKE_EP = 2
    d = OUT if not a.smoke else Path("../results/PRIV33_smoke"); d.mkdir(parents=True, exist_ok=True)
    for f in a.folds:
        p = d / f"fold{f}.json"
        if p.exists():
            continue
        o = run_fold(f, data, folds, jf, tjf)
        json.dump(o, open(p, "w"))
        S = o["variants"]["S"]
        print(f"fold {f} ({o['seconds']}s) teacher-xfit C {np.mean(list(o['teacher_crossfit_C'].values())):.3f} | "
              f"student {np.mean([S[c]['cindex'] for c in P.TARGETS]):.4f} vs P1 {np.mean([S[c]['cindex_P1'] for c in P.TARGETS]):.4f} | "
              + " ".join(f"{c}={S[c]['cindex'] - S[c]['cindex_P1']:+.3f}" for c in P.TARGETS), flush=True)


if __name__ == "__main__":
    main()
