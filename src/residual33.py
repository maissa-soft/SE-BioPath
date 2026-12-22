"""
Idea 2 -- "learn what the clinic does not know".

Variant S1 (same data, features, folds, grid and seeds as the final four-modality model T3):
  risk_i = o_i + f(x_i),
  o_i   = linear predictor of a ridge clinical Cox fitted per cohort on the training part only
          (refitted inside every inner split; auxiliary cohorts: fitted on all their patients),
          kept FIXED (no gradient),
  f     = SE-BioPath (4 modalities, cohort adapters), trained with the hybrid Cox + rank loss
          STRATIFIED BY COHORT x STAGE GROUP (I, II, III, IV, missing).
Because risk sets never mix stages, f cannot re-learn stage; because o is in the risk, f is pushed
towards information that the clinical model (age, grade, TNM, ...) does not already carry.
Early stopping and the configuration choice use the inner within-(cohort x stage) C.

Output: ../results/TXT33/S1/fold{f}.json, variant key "P1" so that txt_oof.py / ext12_stats.py work unchanged.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

import joint_cv
import models
import pretrain33 as P
from joint_cv import cat
from missing33 import fit_select, surv_y
from text_feats import R1_NAMES
from train_utils import cindex, predict, subset, train_model
from txt33 import SPEC, TextJF

OUT = Path("../results/TXT33/S1")
N_STAGE = 5
BATCH = 512                      # larger batches: cohort x stage strata are small


class OffsetWrap(nn.Module):
    def __init__(self, meta, **cfg):
        super().__init__()
        self.base = models.MODELS["sebiopath_cond"](meta, **cfg)

    def forward(self, b, return_extras=False):
        if return_extras:
            r, ex = self.base(b, return_extras=True)
            return r + b["offset"], ex
        return self.base(b) + b["offset"]


models.MODELS["sebiopath_offset"] = OffsetWrap


def stage_of(data, c, idx):
    cl = data[c]["clin"]
    if "stage" not in cl.columns:
        return np.zeros(len(idx), np.int64)
    s = cl["stage"].values[idx]
    return np.where(np.isnan(s), 0, s).astype(np.int64)


def clin_cols(D):
    n0 = D["onehot"].shape[1] - 1 - 2 * len(R1_NAMES) - 64
    return np.where(D["onehot"][:, :n0].std(0) > 0)[0]


def clin_cox(Dfit):
    cols = clin_cols(Dfit)
    m, _ = fit_select(Dfit["onehot"][:, cols], surv_y(Dfit), "cox", 0)
    return (lambda D: m.predict(D["onehot"][:, cols]).astype(np.float32)) if m is not None else (lambda D: np.zeros(len(D["time"]), np.float32))


def with_keys(D, stage, cohort_pos, offset):
    D = dict(D)
    D["lstrata"] = (cohort_pos * N_STAGE + stage).astype(np.int64)
    D["offset"] = offset.astype(np.float32)
    D["stage"] = stage
    return D


def run_fold(f, data, folds, jf):
    t0 = time.time()
    T, A = P.TARGETS, [c for c in data if c in P.AUX]
    tr = {c: (folds[c][f][0] if c in T else np.arange(len(data[c]["patients"]))) for c in data}
    jf.fit(tr); meta = jf.meta()
    Dc = {c: jf.transform(c, tr[c]) for c in data}
    Dte = {c: jf.transform(c, folds[c][f][1]) for c in T}
    st_tr = {c: stage_of(data, c, tr[c]) for c in data}
    st_te = {c: stage_of(data, c, folds[c][f][1]) for c in T}
    pos = {c: P.ALL.index(c) for c in data}
    aux_cox = {c: clin_cox(Dc[c]) for c in A}                 # auxiliary cohorts: always fully in training
    Daux = cat([with_keys(Dc[c], st_tr[c], pos[c], aux_cox[c](Dc[c])) for c in A])
    # inner splits identical to P1/T3 (stratified on cohort x event over the 12 targets)
    D12 = cat([Dc[c] for c in T]); cid = np.concatenate([np.full(len(tr[c]), k) for k, c in enumerate(T)])
    loc = np.concatenate([np.arange(len(tr[c])) for c in T])
    strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
    skf = StratifiedKFold(P.N_INNER, shuffle=True, random_state=P.OUTER_SEED + 1)
    splits = list(skf.split(strat_ev, strat_ev))
    inner_sets = []
    for itr, iva in splits:                                     # clinical offset refitted on the inner-train part
        parts_tr, parts_va = [], []
        for k, c in enumerate(T):
            ti = loc[itr[cid[itr] == k]]; vi = loc[iva[cid[iva] == k]]
            cox = clin_cox(subset(Dc[c], ti))
            parts_tr.append(with_keys(subset(Dc[c], ti), st_tr[c][ti], pos[c], cox(subset(Dc[c], ti))))
            parts_va.append(with_keys(subset(Dc[c], vi), st_tr[c][vi], pos[c], cox(subset(Dc[c], vi))))
        inner_sets.append((cat(parts_tr + [Daux]), cat(parts_va)))
    scores = []
    for cfg0 in P.GRID:
        cfg = {**P.BASE, **cfg0, "batch_size": BATCH}
        cis, eps = [], []
        for Di, Dv in inner_sets:
            _, ci, ep = train_model("sebiopath_offset", cfg, meta, Di, Dv, seed=0, max_epochs=P.MAX_EPOCHS, patience=P.PATIENCE)
            cis.append(ci); eps.append(ep)
        scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg))
    inner_best, n_ep, cfg = max(scores, key=lambda s: s[0]); n_ep = max(n_ep, 3)
    # final: clinical offset fitted on the whole outer-train part of each target cohort
    cox = {c: clin_cox(Dc[c]) for c in T}
    Dtr = cat([with_keys(Dc[c], st_tr[c], pos[c], cox[c](Dc[c])) for c in T] + [Daux])
    Dte = {c: with_keys(Dte[c], st_te[c], pos[c], cox[c](Dte[c])) for c in T}
    Dtrc = {c: with_keys(Dc[c], st_tr[c], pos[c], cox[c](Dc[c])) for c in T}
    res = {c: [] for c in T}; thr = {c: [] for c in T}; resid = {c: [] for c in T}
    for s in P.SEEDS:
        m, _, _ = train_model("sebiopath_offset", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
        for c in T:
            rte = predict(m, Dte[c], cfg=cfg); res[c].append(rte); resid[c].append(rte - Dte[c]["offset"])
            thr[c].append(predict(m, Dtrc[c], cfg=cfg))
    out = dict(fold=f, cfg=cfg, n_epochs=n_ep, inner_best=inner_best, inner_scores=[(a, b) for a, b, _ in scores],
               seconds=round(time.time() - t0), variants={"P1": {}})
    for c in T:
        r = np.mean(res[c], 0)
        out["variants"]["P1"][c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                        resid=np.mean(resid[c], 0).tolist(), offset=Dte[c]["offset"].tolist(),
                                        stage=st_te[c].tolist(), threshold=float(np.median(np.mean(thr[c], 0))),
                                        cindex=cindex(Dte[c]["time"], Dte[c]["event"], r))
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
    jf = TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    jf.set_text(*SPEC["T3"])
    out = OUT
    if a.smoke:
        P.GRID[:] = P.GRID[:1]; P.SEEDS[:] = P.SEEDS[:1]; P.MAX_EPOCHS = 2; out = Path("../results/TXT33_smoke/S1")
    out.mkdir(parents=True, exist_ok=True)
    for f in a.folds:
        p = out / f"fold{f}.json"
        if p.exists():
            continue
        o = run_fold(f, data, folds, jf)
        json.dump(o, open(p, "w"))
        print(f"S1 fold {f} ({o['seconds']}s, inner {o['inner_best']:.4f}, d={o['cfg']['d']}, ep={o['n_epochs']}) "
              + " ".join(f"{c}={o['variants']['P1'][c]['cindex']:.3f}" for c in P.TARGETS), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
