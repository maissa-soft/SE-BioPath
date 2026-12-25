"""Benchmark of strong linear comparators (revision 3), outer-fold seed 2024, same outer folds, same inner
splits (3-fold, seed 2025) and same cohort-stratified Cox likelihood as the pooled ridge of the article.
All models are trained on the 32 studies (33 types) unless stated, and evaluated on the 12 cohorts.

  ridge_altpw      clinical + report + expression (Hallmark PCA) + alterations summarised by pathway
                   (fraction of altered genes per alteration gene set, plus the instability scores)
  ridge_pw         clinical + report + Hallmark pathway scores (mean z-score of the genes of each set)
  ridge_pw_altpw   ridge_pw + alterations summarised by pathway
  block_ridge      clinical + report + expression (PCA) + alterations (gene level), one penalty per block
                   (IPF-style: block multipliers chosen on the inner splits; the clinical block is the reference)
  coxboost         componentwise likelihood-based boosting (CoxBoost-type, Binder & Schumacher 2008):
                   mandatory clinical offset (pooled ridge on the clinical block), then boosting over the report,
                   expression (PCA) and gene-level alteration features with penalty 9 x events; number of
                   steps chosen on the inner splits
  percohort_ridge  one ridge Cox per evaluated cohort (its own training patients only), clinical + report +
                   expression; lambda chosen on 3 inner splits of that cohort (to separate pooling from model class)

Output: ../results/BENCH/<model>/fold{f}.json  (variants.P1.<cohort>.{test_idx, risk})
Usage (from src/): python bench_linear.py --models ridge_altpw ridge_pw ... [--folds 0 1 2 3 4]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import pretrain33 as P
from fastc import cindex
from pooled_baselines import N_REP, fit_ridge
from review2_linear import LAMS, fold_data, setup

ROOT = Path("../results/BENCH")
MODELS = ["ridge_full", "ridge_noalt", "ridge_norep", "ridge_altpw", "ridge_pw", "ridge_pw_altpw", "block_ridge", "coxboost", "percohort_ridge", "pooled12_norep", "percohort_norep", "pooled12_noalt_norep", "percohort_noalt_norep", "pooled12_clin_norep", "percohort_clin_norep",
          "pooled12_blk_norep", "percohort_blk_norep", "pooled12_blk_noalt_norep", "percohort_blk_noalt_norep",
          "pooled12_rep", "percohort_rep", "pooled12_noalt_rep", "percohort_noalt_rep",
          "pooled12_blk_rep", "percohort_blk_rep", "pooled12_blk_noalt_rep", "percohort_blk_noalt_rep",
          "pooled12_b3_noalt_rep", "percohort_b3_noalt_rep", "pooled12_b3_noalt_r1", "percohort_b3_noalt_r1",
          "pooled12_b3x_noalt_rep", "percohort_b3x_noalt_rep", "pooled12_b3x_noalt_r1", "percohort_b3x_noalt_r1"]
# rev40: *_rep = same designs with the report; in the block-penalty versions the report shares the clinical penalty factor
# (CLINBLK), since R1 holds clinico-pathological fields and R2 the report text.
# rev38: *_blk_* = same designs with a block penalty: the clinical block gets a penalty factor chosen by inner CV
# (CLIN_PF, jointly with lambda), as in the per-cohort CoxNet, for the joint and the per-cohort ridge alike.
CLIN_PF = [1.0, 0.1, 0.01]
BLK = {"pooled12_blk_norep": "ridge_norep", "percohort_blk_norep": "ridge_norep", "pooled12_blk_noalt_norep": "noalt_norep", "percohort_blk_noalt_norep": "noalt_norep",
       "pooled12_blk_rep": "ridge_full", "percohort_blk_rep": "ridge_full", "pooled12_blk_noalt_rep": "noalt", "percohort_blk_noalt_rep": "noalt"}
CLINBLK = ("clin", "rep")
# rev41: three separate penalty factors (clinical, R1 = rule-based report fields with indicators and report-absent flag,
# R2 = 64 report text components), chosen by inner C with lambda, identically in the joint and per-cohort regimes.
B3 = {"pooled12_b3_noalt_rep": "noalt_r1r2", "percohort_b3_noalt_rep": "noalt_r1r2",
      "pooled12_b3_noalt_r1": "noalt_r1", "percohort_b3_noalt_r1": "noalt_r1"}
B3_PF = {"clin": [1.0, 0.1], "r1": [1.0, 0.1], "r2": [1.0, 10.0]}
# rev42: *_b3x_* = same models with the clinical factor grid of the block-penalty models without report (1, 0.1, 0.01)
B3X_PF = {"clin": [1.0, 0.1, 0.01], "r1": [1.0, 0.1], "r2": [1.0, 10.0]}
for _k, _v in list(B3.items()): B3[_k.replace("_b3_", "_b3x_")] = _v
B3_LAMS_JOINT = [0.1, 0.3, 1.0, 3.0]
import itertools
def b3_grid(names, m=""):
    PF = B3X_PF if "_b3x_" in m else B3_PF
    keys = [n for n in names if n in PF]
    return [dict(zip(keys, v)) for v in itertools.product(*[PF[k] for k in keys])]

def _pc_b3_task(a):
    """Per-cohort three-penalty ridge for one cohort; runs in a spawned worker (explicit arguments, no shared state)."""
    import torch
    torch.set_num_threads(1)
    c, Xtr, Xte, widths, names, grid, lams, tc, ec, seed = a
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    sc0 = np.zeros(len(tc), np.int64)
    inn = list(StratifiedKFold(3, shuffle=True, random_state=seed + 1).split(ec, ec))
    Z0 = ((Xtr - mu) / sd).clip(-6, 6)
    sc = lambda g: np.concatenate([np.full(w, 1 / np.sqrt(g.get(n, 1.0))) for n, w in zip(names, widths)])
    best = (-1, None, None)
    for g in grid:
        Xs = (Z0 * sc(g)).astype(np.float32)
        for lam in lams:
            cs = []
            for itr, iva in inn:
                bb = fit_ridge(Xs[itr], tc[itr], ec[itr], sc0[itr], lam)
                try:
                    cs.append(cindex(tc[iva], Xs[iva] @ bb, ec[iva].astype(bool)))
                except ZeroDivisionError:
                    pass
            if np.mean(cs) > best[0]:
                best = (float(np.mean(cs)), g, lam)
    _, g, lam = best
    Z = lambda M: (((M - mu) / sd).clip(-6, 6) * sc(g)).astype(np.float32)
    b = fit_ridge(Z(Xtr), tc, ec, sc0, lam)
    return c, Z(Xte) @ b, dict(lam=lam, pf=g)




def make_blocks(D, meta, n_inst):
    clin = D["onehot"][:, :-N_REP]; rep = D["onehot"][:, -N_REP:]
    pw = np.stack([D["expr"][:, ix].mean(1) for ix in meta["expr_sets"]], 1)
    A = D["alt"][:, :-n_inst] if n_inst else D["alt"]; inst = D["alt"][:, -n_inst:] if n_inst else np.zeros((len(A), 0))
    apw = np.stack([A[:, ix].mean(1) for ix in meta["alt_sets"] if len(ix) and ix.max() < A.shape[1]], 1)
    return dict(clin=clin, rep=rep, r1=rep[:, :19], r2=rep[:, 19:], pc=D["expr_pc"], pw=pw, alt=D["alt"], altpw=np.concatenate([apw, inst], 1))


DESIGNS = {"ridge_altpw": ("clin", "rep", "pc", "altpw"), "ridge_pw": ("clin", "rep", "pw"),
           "ridge_pw_altpw": ("clin", "rep", "pw", "altpw"), "block_ridge": ("clin", "rep", "pc", "alt"),
           "noalt": ("clin", "rep", "pc"), "ridge_full": ("clin", "rep", "pc", "alt"), "ridge_noalt": ("clin", "rep", "pc"),
           "ridge_norep": ("clin", "pc", "alt"), "noalt_norep": ("clin", "pc"), "clin_norep": ("clin",),
           "noalt_r1r2": ("clin", "r1", "r2", "pc"), "noalt_r1": ("clin", "r1", "pc")}


def mean_c(D, risk, idx_by_cohort):
    return float(np.mean([cindex(D["time"][i], risk[i], D["event"][i].astype(bool)) for i in idx_by_cohort]))


# ------------------------------------------------------------------ CoxBoost-type componentwise boosting
def stratified_score_info(X, t, e, s, eta):
    """Score U_j and observed information I_j of each single feature at linear predictor eta (Breslow)."""
    U = np.zeros(X.shape[1]); I = np.zeros(X.shape[1])
    for k in np.unique(s):
        m = np.where(s == k)[0]
        o = m[np.lexsort((-e[m], -t[m]))]          # time descending; among ties, censored after events
        w = np.exp(eta[o] - eta[o].max()); Xo = X[o]
        S0 = np.cumsum(w); S1 = np.cumsum(w[:, None] * Xo, 0); S2 = np.cumsum(w[:, None] * Xo * Xo, 0)
        ev = e[o].astype(bool)
        mean = S1[ev] / S0[ev, None]
        U += (Xo[ev] - mean).sum(0); I += (S2[ev] / S0[ev, None] - mean ** 2).sum(0)
    return U, I


def coxboost_path(X, t, e, s, offset, steps, pen):
    beta = np.zeros(X.shape[1]); eta = offset.copy(); path = {}
    for k in range(1, max(steps) + 1):
        U, I = stratified_score_info(X, t, e, s, eta)
        j = int(np.argmax(U ** 2 / (I + pen)))
        d = U[j] / (I[j] + pen); beta[j] += d; eta += d * X[:, j]
        if k in steps:
            path[k] = beta.copy()
    return path


# ------------------------------------------------------------------ main loop
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"])
    # rev30: other outer-fold seeds and folds grouped by tissue source site (as txt33.py --site)
    ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED); ap.add_argument("--site", action="store_true")
    ap.add_argument("--root", default=None); a = ap.parse_args()
    global ROOT
    if a.endpoint != "os":
        ROOT = Path(f"../results/BENCH_{a.endpoint.upper()}")
    if a.root:
        ROOT = Path(a.root)
    elif a.site:
        ROOT = Path("../results/BENCH_SITE")
    elif a.fold_seed != P.OUTER_SEED:
        ROOT = Path(f"../results/BENCH_seed{a.fold_seed}")
    data, jf, folds = setup(endpoint=a.endpoint, fold_seed=a.fold_seed)
    if a.site:
        from sklearn.model_selection import StratifiedGroupKFold
        folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=P.OUTER_SEED).split(
            data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values,
            [p[5:7] for p in data[c]["patients"]])) for c in P.TARGETS}
    for f in a.folds:
        todo = [m for m in a.models if not (ROOT / m / f"fold{f}.json").exists()]
        if not todo:
            continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        meta = jf.meta(); n_inst = len(jf.inst_cols)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        t, e, s = Dtr["time"].astype(np.float64), Dtr["event"].astype(np.float64), Dtr["strata"].astype(np.int64)
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        Btr = make_blocks(Dtr, meta, n_inst); Bte = {c: make_blocks(Dte[c], meta, n_inst) for c in P.TARGETS}
        by_c = lambda idx: [idx[D12["strata"][idx] == P.ALL.index(c)] for c in P.TARGETS if (D12["strata"][idx] == P.ALL.index(c)).any()]

        def standardise(names, mult=None):
            X = np.concatenate([Btr[n] for n in names], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
            scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(mult.get(n, 1.0)) if mult else 1.0) for n in names])
            Z = lambda M: (((M - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
            return Z(X), (lambda B: Z(np.concatenate([B[n] for n in names], 1)))

        def inner_c(Xs, fit):
            cs = []
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(t))]
                b = fit(Xs[ia], ia)
                cs.append(mean_c(D12, Xs[:n12] @ b, by_c(iva)))
            return float(np.mean(cs))

        def ridge_lam(Xs):
            sc = [inner_c(Xs, lambda X, ia, lam=lam: fit_ridge(X, t[ia].astype(np.float32), e[ia].astype(np.float32), s[ia], lam)) for lam in LAMS]
            return LAMS[int(np.argmax(sc))], sc

        out = {}
        for m in todo:
            info = {}
            if m in ("ridge_altpw", "ridge_pw", "ridge_pw_altpw", "ridge_full", "ridge_noalt", "ridge_norep"):
                Xs, Zte = standardise(DESIGNS[m]); lam, sc = ridge_lam(Xs)
                b = fit_ridge(Xs, t.astype(np.float32), e.astype(np.float32), s, lam)
                risk = {c: Zte(Bte[c]) @ b for c in P.TARGETS}; info = dict(lam=lam, inner=sc)
            elif m == "block_ridge":
                Xs0, _ = standardise(DESIGNS[m]); lam, _ = ridge_lam(Xs0)
                grid = [dict(rep=r, pc=x, alt=al) for r in (0.3, 1, 3) for x in (0.3, 1, 3) for al in (1, 10, 100)]
                sc = []
                for g in grid:
                    Xs, _ = standardise(DESIGNS[m], g)
                    sc.append(inner_c(Xs, lambda X, ia: fit_ridge(X, t[ia].astype(np.float32), e[ia].astype(np.float32), s[ia], lam)))
                g = grid[int(np.argmax(sc))]; Xs, Zte = standardise(DESIGNS[m], g)
                b = fit_ridge(Xs, t.astype(np.float32), e.astype(np.float32), s, lam)
                risk = {c: Zte(Bte[c]) @ b for c in P.TARGETS}; info = dict(lam=lam, mult=g, inner=max(sc))
            elif m == "coxboost":
                Xc, Zc = standardise(("clin",)); lamc, _ = ridge_lam(Xc)
                Xb, Zb = standardise(("rep", "pc", "alt"))
                steps = [25, 50, 100, 150, 200, 300, 400]
                pen = 9 * e.sum()
                sc = np.zeros(len(steps))
                for itr, iva in inner:
                    ia = np.r_[itr, np.arange(n12, len(t))]
                    bc = fit_ridge(Xc[ia], t[ia].astype(np.float32), e[ia].astype(np.float32), s[ia], lamc)
                    path = coxboost_path(Xb[ia].astype(np.float64), t[ia], e[ia], s[ia], Xc[ia] @ bc, steps, 9 * e[ia].sum())
                    for k, st_ in enumerate(steps):
                        sc[k] += mean_c(D12, Xc[:n12] @ bc + Xb[:n12] @ path[st_], by_c(iva)) / len(inner)
                kbest = steps[int(np.argmax(sc))]
                bc = fit_ridge(Xc, t.astype(np.float32), e.astype(np.float32), s, lamc)
                bb = coxboost_path(Xb.astype(np.float64), t, e, s, Xc @ bc, [kbest], pen)[kbest]
                risk = {c: Zc(Bte[c]) @ bc + Zb(Bte[c]) @ bb for c in P.TARGETS}
                info = dict(lam_clin=lamc, steps=kbest, inner=sc.tolist(), n_selected=int((bb != 0).sum()))
            elif m in ("pooled12_norep", "pooled12_noalt_norep", "pooled12_clin_norep", "pooled12_rep", "pooled12_noalt_rep"):
                dz = DESIGNS[{"pooled12_norep": "ridge_norep", "pooled12_noalt_norep": "noalt_norep", "pooled12_clin_norep": "clin_norep",
                              "pooled12_rep": "ridge_full", "pooled12_noalt_rep": "noalt"}[m]]
                # pooled over the 12 evaluated cohorts only (no auxiliary studies), clinical + expression + alterations
                X = np.concatenate([Btr[n][:n12] for n in dz], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
                Z = lambda M, mu=mu, sd=sd: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
                Xs = Z(X); t12, e12, s12 = t[:n12].astype(np.float32), e[:n12].astype(np.float32), s[:n12]
                sc = []
                for lam in LAMS:
                    cs = []
                    for itr, iva in inner:
                        b = fit_ridge(Xs[itr], t12[itr], e12[itr], s12[itr], lam)
                        cs.append(mean_c(D12, Xs @ b, by_c(iva)))
                    sc.append(float(np.mean(cs)))
                lam = LAMS[int(np.argmax(sc))]; b = fit_ridge(Xs, t12, e12, s12, lam)
                risk = {c: Z(np.concatenate([Bte[c][n] for n in dz], 1)) @ b for c in P.TARGETS}
                info = dict(lam=lam, inner=sc)
            elif m in ("percohort_ridge", "percohort_norep", "percohort_noalt_norep", "percohort_clin_norep", "percohort_rep", "percohort_noalt_rep"):
                risk = {}; info = {}
                for c in P.TARGETS:
                    k = P.ALL.index(c); ic = np.where(D12["strata"] == k)[0]
                    names = DESIGNS[{"percohort_ridge": "noalt", "percohort_norep": "ridge_norep", "percohort_noalt_norep": "noalt_norep", "percohort_clin_norep": "clin_norep",
                                      "percohort_rep": "ridge_full", "percohort_noalt_rep": "noalt"}[m]]
                    X = np.concatenate([Btr[n][ic] for n in names], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
                    Z = lambda M, mu=mu, sd=sd: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
                    Xs = Z(X); tc, ec = t[ic].astype(np.float32), e[ic].astype(np.float32); sc0 = np.zeros(len(ic), np.int64)
                    inn = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(ec, ec))
                    lams = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]  # widened (was 1..300)
                    scs = []
                    for lam in lams:
                        cs = []
                        for itr, iva in inn:
                            b = fit_ridge(Xs[itr], tc[itr], ec[itr], sc0[itr], lam)
                            try:
                                cs.append(cindex(tc[iva], Xs[iva] @ b, ec[iva].astype(bool)))
                            except ZeroDivisionError:
                                pass
                        scs.append(np.mean(cs))
                    lam = lams[int(np.argmax(scs))]; b = fit_ridge(Xs, tc, ec, sc0, lam)
                    risk[c] = Z(np.concatenate([Bte[c][n] for n in names], 1)) @ b; info[c] = lam
            elif m in ("pooled12_b3_noalt_rep", "pooled12_b3_noalt_r1", "pooled12_b3x_noalt_rep", "pooled12_b3x_noalt_r1"):
                dz = DESIGNS[B3[m]]
                X = np.concatenate([Btr[n][:n12] for n in dz], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
                t12, e12, s12 = t[:n12].astype(np.float32), e[:n12].astype(np.float32), s[:n12]
                Z0 = ((X - mu) / sd).clip(-6, 6)
                best = (-1, None, None)
                for g in b3_grid(dz, m):
                    scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(g.get(n, 1.0))) for n in dz])
                    Xs = (Z0 * scale).astype(np.float32)
                    for lam in B3_LAMS_JOINT:
                        cs = [mean_c(D12, Xs @ fit_ridge(Xs[itr], t12[itr], e12[itr], s12[itr], lam), by_c(iva)) for itr, iva in inner]
                        if np.mean(cs) > best[0]:
                            best = (float(np.mean(cs)), g, lam)
                _, g, lam = best
                scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(g.get(n, 1.0))) for n in dz])
                Z = lambda M, mu=mu, sd=sd, scale=scale: (((M - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
                b = fit_ridge(Z(X), t12, e12, s12, lam)
                risk = {c: Z(np.concatenate([Bte[c][n] for n in dz], 1)) @ b for c in P.TARGETS}
                info = dict(lam=lam, pf=g, inner=best[0])
            elif m in ("percohort_b3_noalt_rep", "percohort_b3_noalt_r1", "percohort_b3x_noalt_rep", "percohort_b3x_noalt_r1"):
                risk = {}; info = {}
                names = DESIGNS[B3[m]]
                lams = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
                tasks = []
                for c in P.TARGETS:
                    k = P.ALL.index(c); ic = np.where(D12["strata"] == k)[0]
                    tasks.append((c, np.concatenate([Btr[n][ic] for n in names], 1), np.concatenate([Bte[c][n] for n in names], 1),
                                  [Btr[n].shape[1] for n in names], names, b3_grid(names, m), lams,
                                  t[ic].astype(np.float32), e[ic].astype(np.float32), P.OUTER_SEED))
                import multiprocessing as _mp
                with _mp.get_context("spawn").Pool(2) as _pool:
                    for c, r_, i_ in _pool.map(_pc_b3_task, tasks, chunksize=1):
                        risk[c] = r_; info[c] = i_
            elif m in ("pooled12_blk_norep", "pooled12_blk_noalt_norep", "pooled12_blk_rep", "pooled12_blk_noalt_rep"):
                dz = DESIGNS[BLK[m]]
                X = np.concatenate([Btr[n][:n12] for n in dz], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
                t12, e12, s12 = t[:n12].astype(np.float32), e[:n12].astype(np.float32), s[:n12]
                best = (-1, None, None)
                for pf in CLIN_PF:
                    scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(pf) if n in CLINBLK else 1.0) for n in dz])
                    Xs = (((X - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
                    for lam in LAMS:
                        cs = [mean_c(D12, Xs @ fit_ridge(Xs[itr], t12[itr], e12[itr], s12[itr], lam), by_c(iva)) for itr, iva in inner]
                        if np.mean(cs) > best[0]:
                            best = (float(np.mean(cs)), pf, lam)
                _, pf, lam = best
                scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(pf) if n in CLINBLK else 1.0) for n in dz])
                Z = lambda M, mu=mu, sd=sd, scale=scale: (((M - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
                Xs = Z(X); b = fit_ridge(Xs, t12, e12, s12, lam)
                risk = {c: Z(np.concatenate([Bte[c][n] for n in dz], 1)) @ b for c in P.TARGETS}
                info = dict(lam=lam, clin_pf=pf, inner=best[0])
            elif m in ("percohort_blk_norep", "percohort_blk_noalt_norep", "percohort_blk_rep", "percohort_blk_noalt_rep"):
                risk = {}; info = {}
                names = DESIGNS[BLK[m]]
                lams = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
                for c in P.TARGETS:
                    k = P.ALL.index(c); ic = np.where(D12["strata"] == k)[0]
                    X = np.concatenate([Btr[n][ic] for n in names], 1); mu, sd = X.mean(0), X.std(0) + 1e-6
                    tc, ec = t[ic].astype(np.float32), e[ic].astype(np.float32); sc0 = np.zeros(len(ic), np.int64)
                    inn = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(ec, ec))
                    best = (-1, None, None)
                    for pf in CLIN_PF:
                        scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(pf) if n in CLINBLK else 1.0) for n in names])
                        Xs = (((X - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
                        for lam in lams:
                            cs = []
                            for itr, iva in inn:
                                bb = fit_ridge(Xs[itr], tc[itr], ec[itr], sc0[itr], lam)
                                try:
                                    cs.append(cindex(tc[iva], Xs[iva] @ bb, ec[iva].astype(bool)))
                                except ZeroDivisionError:
                                    pass
                            if np.mean(cs) > best[0]:
                                best = (float(np.mean(cs)), pf, lam)
                    _, pf, lam = best
                    scale = np.concatenate([np.full(Btr[n].shape[1], 1 / np.sqrt(pf) if n in CLINBLK else 1.0) for n in names])
                    Z = lambda M, mu=mu, sd=sd, scale=scale: (((M - mu) / sd).clip(-6, 6) * scale).astype(np.float32)
                    b = fit_ridge(Z(X), tc, ec, sc0, lam)
                    risk[c] = Z(np.concatenate([Bte[c][n] for n in names], 1)) @ b; info[c] = dict(lam=lam, clin_pf=pf)
            outv = {c: dict(test_idx=folds[c][f][1].tolist(), risk=np.asarray(risk[c], float).tolist(),
                            cindex=cindex(Dte[c]["time"], risk[c], Dte[c]["event"].astype(bool))) for c in P.TARGETS}
            d = ROOT / m; d.mkdir(parents=True, exist_ok=True)
            json.dump(dict(fold=f, info=info, variants={"P1": outv}), open(d / f"fold{f}.json", "w"))
            print(f"{m} fold {f}: mean C {np.mean([v['cindex'] for v in outv.values()]):.4f} {info if not m.startswith('percohort') else ''} "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
