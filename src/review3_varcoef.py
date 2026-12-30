"""
Protocol "Cox a coefficients conditionnes par le cancer" (claude/protocole_coefficients_conditionnes.md).

Linear Cox models stratified by cohort, trained on the 32 TCGA studies with the inputs of the final model
(clinical one-hot + report R1/R2 + PCA activity tokens of the expression + alterations), same folds and inner
splits as SE-BioPath. Variants (see varcoef_core.py):
  R0       pooled ridge Cox (reference; re-fitted here so every variant shares the same features)
  H        hierarchical ridge: beta + delta_s, delta penalised more (statistical control of heterogeneity)
  L        low-rank multi-task Cox: beta + U v_s, v_s learned (architecture without external description)
  HM       hypernetwork Cox: beta + U g(e_s), e_s = label-free molecular profile of cancer s
  HT       hypernetwork Cox: beta + U g(e_s), e_s = text embedding of the description of cancer s
Each deviation variant searches the deviation columns (all inputs, or clinical + report only) on the inner splits.

Subcommands
  cv     nested CV on the 12 evaluated cohorts             -> ../results/REV3_VARCOEF[_seed<k>]/<variant>/fold{f}.json
  loco   zero-shot: one evaluated cohort held out at a time, never seen in training (hyper-parameters frozen
         from the cv run); label-free preprocessing fitted on all patients (as for METABRIC)
                                                          -> ../results/REV3_VARCOEF/loco.json
  stats  out-of-fold files, paired comparisons, decision table, coefficient figure
                                                          -> ../results/report/review3_*.csv / fig_varcoef.png
Usage (from src/):
  python varcoef_selftest.py                  # synthetic check of the core (1 min, no data)
  python embed_cancer_text.py                 # once: text embeddings of the cancer descriptions (HT)
  python review3_varcoef.py cv
  python review3_varcoef.py loco
  python review3_varcoef.py stats
  python review3_varcoef.py cv --fold-seed 31 # confirmatory split, only after the decision of the protocol
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
import varcoef_core as V
from joint_cv import NUM
from review2_linear import N_REP, SETS, design, fold_data, setup
from text_feats import R1_NAMES

LAMS = [3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0]
RESOURCES = Path("../resources")


# ------------------------------------------------------------------ cohort descriptions
def cohort_profiles(data, jf, idx_of):
    """Label-free profile of every study from the patients idx_of[c]: mean expression of the 50 Hallmark sets,
    fraction of patients with a mutation in each Sanchez-Vega pathway, median instability scores, mean age."""
    rows = []
    for c in P.ALL:
        if c not in data:                                  # study not available: row filled with the column means
            rows.append([np.nan] * (len(jf.expr_sets) + len(jf.sv) + len(jf.inst_cols) + 1)); continue
        d, idx = data[c], idx_of[c]
        ex = d["expr"].iloc[idx]
        hall = [ex[[g for g in genes if g in ex.columns]].mean(1).mean() if len(genes) else np.nan
                for genes in jf.expr_sets.values()]
        mut = d["mut"].iloc[idx]
        sv = [(mut[[g for g in genes if g in mut.columns]].fillna(0).sum(1) > 0).mean() for genes in jf.sv.values()]
        inst = d["instab"].iloc[idx][jf.inst_cols].median().values.tolist()
        age = [d["clin"].iloc[idx]["age"].mean() if "age" in d["clin"] else np.nan]
        rows.append(hall + sv + inst + age)
    A = np.array(rows, float)
    col_mean = np.nanmean(A, 0)
    A = np.where(np.isnan(A), col_mean, A)
    return V.cohort_codes(A, k=8)


def text_codes():
    f = RESOURCES / "cancer_text_emb.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return V.cohort_codes(np.stack([z[c] for c in P.ALL]), k=8)


# ------------------------------------------------------------------ helpers
def masks(Dtr):
    p_all = design(Dtr, SETS["full"]).shape[1]
    n_cr = Dtr["onehot"].shape[1]                       # clinical one-hot + report block come first in design()
    return {"all": np.ones(p_all, np.float32), "clinrep": np.r_[np.ones(n_cr), np.zeros(p_all - n_cr)].astype(np.float32)}


def grids(lam):
    g = {"H": [dict(mode="hier", lam_d=lam * f, dev=dv) for dv in ("all", "clinrep") for f in (1, 3, 10, 30, 100)]}
    for name, mode in (("L", "lowrank"), ("HM", "hyper"), ("HT", "hyper")):      # identical grids for L, HM, HT
        g[name] = [dict(mode=mode, lam_d=lam * f, rank=r, lam_g=lg, dev=dv)
                   for dv in ("all", "clinrep") for r in (2, 4) for f in (0.3, 3) for lg in (0.01, 0.03)]
    return g


def fit_cfg(cfg, X, t, e, s, lam, mk, E, beta0, seed=0):
    kw = dict(lam=lam, lam_d=cfg["lam_d"], dev_mask=mk[cfg["dev"]], beta0=beta0, seed=seed)
    if cfg["mode"] in ("lowrank", "hyper"):
        kw.update(rank=cfg["rank"], lam_g=cfg["lam_g"])
    if cfg["mode"] == "hyper":
        kw["E"] = E
    return V.fit(X, t, e, s, len(P.ALL), cfg["mode"], **kw)


def std_by_cohort(r_tr, s_tr, r, s):
    out = r.copy()
    for k in np.unique(s):
        m = s_tr == k
        mu, sd = (r_tr[m].mean(), r_tr[m].std() + 1e-8) if m.any() else (0.0, 1.0)
        out[s == k] = (r[s == k] - mu) / sd
    return out


# ------------------------------------------------------------------ cv
def run_cv(a):
    data, jf, folds = setup(fold_seed=a.fold_seed)
    root = Path("../results/REV3_VARCOEF" + ("" if a.fold_seed == P.OUTER_SEED else f"_seed{a.fold_seed}"))
    Etxt = text_codes()
    variants = ["R0", "H", "L", "HM"] + (["HT"] if Etxt is not None else [])
    if Etxt is None:
        print("resources/cancer_text_emb.npz missing: HT skipped (run embed_cancer_text.py)")
    T = P.TARGETS
    for f in range(5):
        todo = [v for v in variants if not (root / v / f"fold{f}.json").exists()]
        if not todo:
            continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        tr_idx = {c: (folds[c][f][0] if c in T else np.arange(len(data[c]["patients"]))) for c in data}
        Emol = cohort_profiles(data, jf, tr_idx)
        E = {"HM": Emol, "HT": Etxt}
        X = design(Dtr, SETS["full"]); mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
        Xs, t, e, s = Z(X), Dtr["time"], Dtr["event"], Dtr["strata"]
        mk = masks(Dtr)
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        splits = [(np.r_[itr, np.arange(n12, len(t))], iva) for itr, iva in inner]     # aux always in training

        def inner_c(fitter):
            return float(np.mean([V.mean_c(t[iv], e[iv], s[iv], V.predict(fitter(it), Xs[iv], s[iv]), range(len(T)))
                                  for it, iv in splits]))
        # R0: penalty
        sc0 = [inner_c(lambda it, lam=lam: V.fit(Xs[it], t[it], e[it], s[it], len(P.ALL), "pooled", lam=lam)) for lam in LAMS]
        lam = LAMS[int(np.argmax(sc0))]
        warm = {i: V.fit(Xs[it], t[it], e[it], s[it], len(P.ALL), "pooled", lam=lam).beta.detach().numpy()
                for i, (it, _) in enumerate(splits)}
        base_full = V.fit(Xs, t, e, s, len(P.ALL), "pooled", lam=lam)
        b_full = base_full.beta.detach().numpy()
        chosen = {"R0": (dict(mode="pooled"), max(sc0), sc0)}
        G = grids(lam)
        for v in [v for v in variants[1:] if v in todo]:
            scores = []
            for cfg in G[v]:
                cs = []
                for i, (it, iv) in enumerate(splits):
                    m = fit_cfg(cfg, Xs[it], t[it], e[it], s[it], lam, mk, E.get(v), warm[i])
                    cs.append(V.mean_c(t[iv], e[iv], s[iv], V.predict(m, Xs[iv], s[iv]), range(len(T))))
                scores.append(float(np.mean(cs)))
            k = int(np.argmax(scores))
            chosen[v] = (G[v][k], scores[k], scores)
        for v in todo:
            cfg, ib, sc = chosen[v]
            seeds = (0,) if cfg["mode"] in ("pooled", "hier") else (0, 1, 2)
            ms = [base_full] if v == "R0" else [fit_cfg(cfg, Xs, t, e, s, lam, mk, E.get(v), b_full, seed=sd_) for sd_ in seeds]
            outv = {}
            for c in T:
                Xc = Z(design(Dte[c], SETS["full"])); sc_ = Dte[c]["strata"]
                r = np.mean([std_by_cohort(V.predict(m, Xs, s), s, V.predict(m, Xc, sc_), sc_) for m in ms], 0)
                outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                               cindex=V.cindex(Dte[c]["time"], Dte[c]["event"], r))
            d = root / v; d.mkdir(parents=True, exist_ok=True)
            json.dump(dict(fold=f, lam=lam, cfg=cfg, inner_best=ib, inner_scores=sc, variants={"P1": outv}),
                      open(d / f"fold{f}.json", "w"))
            m0 = ms[0]
            np.savez(d / f"fold{f}_coef.npz", beta=m0.beta.detach().numpy(), dev=m0.deviations().detach().numpy(),
                     onehot_width=Dtr["onehot"].shape[1], n_rep=N_REP, cohorts=np.array(P.ALL))
            print(f"{v} fold {f}: inner {ib:.4f} test mean C {np.mean([o['cindex'] for o in outv.values()]):.4f} "
                  f"cfg {cfg} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ loco (zero-shot)
def frozen_cfg(v, root):
    fs = [json.load(open(root / v / f"fold{f}.json")) for f in range(5) if (root / v / f"fold{f}.json").exists()]
    if not fs:
        return None, None
    key = Counter(json.dumps(x["cfg"], sort_keys=True) for x in fs).most_common(1)[0][0]
    lam = Counter(x["lam"] for x in fs).most_common(1)[0][0]
    return json.loads(key), lam


def run_loco(a):
    data, jf, _ = setup()
    root = Path("../results/REV3_VARCOEF")
    allidx = {c: np.arange(len(data[c]["patients"])) for c in data}
    jf.fit(allidx)                                         # label-free preprocessing on all patients
    D = {c: jf.transform(c, allidx[c]) for c in data}
    Etxt = text_codes()
    Emol = cohort_profiles(data, jf, allidx)
    cfgs = {v: frozen_cfg(v, root) for v in ("R0", "HM", "HT")}
    lam = cfgs["R0"][1] or 1.0
    out = {}
    for c in P.TARGETS:
        t0 = time.time()
        Dtr = P.cat([D[k] for k in data if k != c])
        X = design(Dtr, SETS["full"]); mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
        Xs, t, e, s = Z(X), Dtr["time"], Dtr["event"], Dtr["strata"]
        mk = masks(Dtr)
        Xc, tc, ec, scc = Z(design(D[c], SETS["full"])), D[c]["time"], D[c]["event"], D[c]["strata"]
        base = V.fit(Xs, t, e, s, len(P.ALL), "pooled", lam=lam); b0 = base.beta.detach().numpy()
        res = {"R0": V.predict(base, Xc, scc)}
        for v, E in (("HM", Emol), ("HT", Etxt)):
            cfg = cfgs[v][0]
            if cfg is None or E is None:
                continue
            res[v] = np.mean([V.predict(fit_cfg(cfg, Xs, t, e, s, lam, mk, E, b0, seed=sd_), Xc, scc) for sd_ in (0, 1, 2)], 0)
        out[c] = dict(time=tc.tolist(), event=ec.tolist(), risks={k: r.tolist() for k, r in res.items()},
                      cindex={k: V.cindex(tc, ec, r) for k, r in res.items()})
        print(c, {k: round(x, 4) for k, x in out[c]["cindex"].items()}, f"({time.time() - t0:.0f}s)", flush=True)
    json.dump(dict(cfg={k: v[0] for k, v in cfgs.items()}, lam=lam, cohorts=out), open(root / "loco.json", "w"))


# ------------------------------------------------------------------ stats
def run_stats(a):
    import pandas as pd
    import review_stats as RS
    from review2_stats import build_oof
    RS.B = a.B
    sfx = "" if a.fold_seed == P.OUTER_SEED else f"_seed{a.fold_seed}"
    root = Path(f"../results/REV3_VARCOEF{sfx}")
    names = {"R0": "VC pooled ridge", "H": "VC hierarchical ridge", "L": "VC low-rank", "HM": "VC hyper (molecular)",
             "HT": "VC hyper (text)"}
    inner = {}
    for v, n in names.items():
        if build_oof(root / v):
            RS.SRC[n] = (lambda d: lambda c: d / "P1" / f"{c}.json")(root / v)
            inner[v] = np.mean([json.load(open(root / v / f"fold{f}.json"))["inner_best"] for f in range(5)])
    data = {c: RS.load(c) for c in RS.COHORTS}
    if sfx:
        for c in RS.COHORTS:
            t, e_, _ = data[c]
            data[c] = (t, e_, [np.array(json.load(open(root / "R0" / f"fold{f}.json"))["variants"]["P1"][c]["test_idx"]) for f in range(5)])
    best_h = "VC hierarchical ridge"
    arch = [v for v in ("L", "HM", "HT") if v in inner]
    best_arch = names[max(arch, key=lambda v: inner[v])] if arch else None
    pairs = [(n, "VC pooled ridge") for v, n in names.items() if v != "R0" and v in inner]
    if best_arch and "H" in inner:
        pairs.append((best_arch, best_h))
    if best_arch and all(RS.SRC["T3 (final)"](c).exists() for c in RS.COHORTS):
        pairs.append((best_arch, "T3 (final)"))
    rows, rng = [], np.random.default_rng(0)
    for x, y in pairs:
        for n in (x, y):
            for c in RS.COHORTS:
                RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
        obs, bt, per = RS.compare(x, y, data, rng)
        for j, met in enumerate(["Harrell C", "Uno C (60 mo)", "AUC 36 mo", "AUC 60 mo"]):
            bj = bt[:, j][~np.isnan(bt[:, j])]
            lo95, hi95 = np.percentile(bj, [2.5, 97.5]); lo90, hi90 = np.percentile(bj, [5, 95])
            rows.append(dict(A=x, B=y, metric=met, diff=obs[j], lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90,
                             p=float(min(1, 2 * min((bj <= 0).mean(), (bj >= 0).mean()))),
                             cohorts_A_ge_B=int(sum(per[c][j] >= 0 for c in RS.COHORTS))))
        print(f"{x} vs {y}: {rows[-4]['diff']:+.4f} [{rows[-4]['lo95']:+.4f}; {rows[-4]['hi95']:+.4f}] p={rows[-4]['p']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"../results/report/review3_varcoef_cv{sfx}.csv", index=False)
    print("inner C:", {k: round(v, 4) for k, v in inner.items()}, "| best architecture by inner C:", best_arch)
    # zero-shot
    lf = root / "loco.json"
    if lf.exists() and not sfx:
        L = json.load(open(lf))["cohorts"]
        for v in ("HM", "HT"):
            if not all(v in L[c]["risks"] for c in L):
                continue
            d_obs = [L[c]["cindex"][v] - L[c]["cindex"]["R0"] for c in L]
            bs = []
            for _ in range(1000):
                ds = []
                for c in L:
                    t_, e_ = np.array(L[c]["time"]), np.array(L[c]["event"]); i = rng.integers(0, len(t_), len(t_))
                    ds.append(V.cindex(t_[i], e_[i], np.array(L[c]["risks"][v])[i]) - V.cindex(t_[i], e_[i], np.array(L[c]["risks"]["R0"])[i]))
                bs.append(np.mean(ds))
            print(f"zero-shot {v} vs pooled ridge: {np.mean(d_obs):+.4f} [{np.percentile(bs, 2.5):+.4f}; {np.percentile(bs, 97.5):+.4f}] "
                  f">= in {sum(x >= 0 for x in d_obs)}/12", flush=True)
            pd.DataFrame(dict(cohort=list(L), delta=d_obs)).to_csv(f"../results/report/review3_loco_{v}.csv", index=False)
    # coefficient figure: cohort-specific coefficients of interpretable columns (best architecture, mean over folds)
    if best_arch:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        v = [k for k, n in names.items() if n == best_arch][0]
        B = []
        for f in range(5):
            z = np.load(root / v / f"fold{f}_coef.npz")
            ow, nr = int(z["onehot_width"]), int(z["n_rep"])
            cols = list(range(len(NUM))) + [ow - nr + 1 + i for i in range(len(R1_NAMES))]
            B.append((z["beta"][cols][None, :] + z["dev"][:, cols])[:len(P.TARGETS)])
        B = np.mean(B, 0)
        labels = [f"clin: {n}" for n in NUM] + [f"report: {n}" for n in R1_NAMES]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        lim = np.abs(B).max()
        im = ax.imshow(B.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(P.TARGETS))); ax.set_xticklabels(P.TARGETS, rotation=60, fontsize=7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
        fig.colorbar(im, ax=ax, label="coefficient (standardised input)")
        ax.set_title(f"{best_arch}: cancer-specific coefficients (mean over outer folds)", fontsize=9)
        fig.tight_layout(); fig.savefig(f"../results/report/fig_varcoef{sfx}.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cv", "loco", "stats"])
    ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED)
    ap.add_argument("--B", type=int, default=1000, help="bootstrap replicates (stats)")
    a = ap.parse_args()
    {"cv": run_cv, "loco": run_loco, "stats": run_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
