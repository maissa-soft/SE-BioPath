"""
Revision 2 -- pooled linear / tree baselines (M2, M3, M5). Fast: minutes to about one hour on CPU.

  modalities : M2. Pooled ridge Cox and pooled MLP (33 types, cohort-stratified Cox likelihood, same folds and inner
               splits as the final model) on nested modality sets:
                 clin            clinical variables only
                 clin_rep        + pathology report (R1 + R2)
                 clin_rep_expr   + expression (PCA activity tokens)
                 clin_rep_alt    + alterations / instability
                 full            clinical + report + expression + alterations (= POOLED/ridge_33)
                 clin_expr_alt   omics + clinical, no report (= POOLED/ridge_33_norep)
               -> ../results/REV2_POOLED_MOD/<model>_<set>/fold{f}.json

  gbm        : M5. Gradient-boosted Cox trees (XGBoost, objective survival:cox) on the same inputs as the final model,
               pooled over the 33 types with cohort indicators, hyper-parameters tuned by the same 3 inner splits with
               an Optuna budget of --trials trials (default 20, TPE, seed 0). Optionally per cohort (--per-cohort).
               -> ../results/REV2_GBM/xgb_33[_norep]/fold{f}.json

  metabric   : M3. Pooled ridge Cox and pooled MLP trained on ALL TCGA patients of the 32 studies (no report: METABRIC
               has none), feature space restricted to what METABRIC measures (as pre33_metabric.py), lambda / epochs
               = most frequent choice in the TCGA outer folds; evaluated once on METABRIC (OS and DSS).
               -> ../results/EXTERNAL/metabric_pooled_<endpoint>.json and risk_pooled_<model>_<endpoint>.npy

Usage (from src/):
  python review2_linear.py modalities --models ridge mlp
  python review2_linear.py gbm --trials 20 [--no-report]
  python review2_linear.py metabric --endpoint os ; python review2_linear.py metabric --endpoint dss
"""
import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
from joint_cv import JointFeaturizer
from pooled_baselines import N_REP, fit_ridge, mean_c, train_mlp
from txt33 import SPEC, TextJF

torch.set_num_threads(2)
LAMS = [3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0]
SETS = {"clin": ("clin",), "clin_rep": ("clin", "rep"), "clin_rep_expr": ("clin", "rep", "expr"),
        "clin_rep_alt": ("clin", "rep", "alt"), "full": ("clin", "rep", "expr", "alt"),
        "clin_expr_alt": ("clin", "expr", "alt"),
        # information audit (leave-one-modality-out and single modalities)
        "rep_expr_alt": ("rep", "expr", "alt"), "rep": ("rep",), "expr": ("expr",), "alt": ("alt",),
        "clin_expr": ("clin", "expr"), "clin_alt": ("clin", "alt")}


def design(D, blocks, has_report=True):
    parts = []
    base = D["onehot"][:, :-N_REP] if has_report else D["onehot"]
    if "clin" in blocks:
        parts.append(base)
    if "rep" in blocks:
        parts.append(D["onehot"][:, -N_REP:])
    if "expr" in blocks:
        parts.append(D["expr_pc"])
    if "alt" in blocks:
        parts.append(D["alt"])
    return np.concatenate(parts, 1).astype(np.float32)


def setup(endpoint="os", fold_seed=P.OUTER_SEED):
    data = P.load(endpoint); joint_cv.COHORTS = P.ALL
    jf = TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    jf.set_text(*SPEC["T3"])
    ev = {c: data[c]["labels"]["os_event"].values for c in P.TARGETS}
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(ev[c], ev[c])) for c in P.TARGETS}
    return data, jf, folds


def fold_data(data, jf, folds, f):
    tr = {c: (folds[c][f][0] if c in P.TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
    jf.fit(tr)
    D12 = P.cat([jf.transform(c, tr[c]) for c in P.TARGETS])
    Daux = P.cat([jf.transform(c, tr[c]) for c in data if c in P.AUX])
    Dte = {c: jf.transform(c, folds[c][f][1]) for c in P.TARGETS}
    return D12, Daux, Dte


def save(d, f, out_variants, info, inner_best):
    d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(fold=f, info=info, inner_best=inner_best, variants={"P1": out_variants}), open(d / f"fold{f}.json", "w"))


# ------------------------------------------------------------------ M2: modality sets, pooled linear / MLP
def run_modalities(a):
    data, jf, folds = setup()
    root = Path("../results/REV2_POOLED_MOD")
    for f in getattr(a, 'folds', None) or range(5):
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        for set_name in a.sets:
            X = design(Dtr, SETS[set_name]); mu, sd = X.mean(0), X.std(0) + 1e-6
            Z = lambda M, mu=mu, sd=sd: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
            Xs = Z(X)
            for mname in a.models:
                d = root / f"{mname}_{set_name}"
                if (d / f"fold{f}.json").exists():
                    continue
                if mname == "ridge":
                    sc = []
                    for lam in LAMS:
                        cs = []
                        for itr, iva in inner:
                            ia = np.r_[itr, np.arange(n12, len(t))]
                            b = fit_ridge(Xs[ia], t[ia], e[ia], s[ia], lam)
                            cs.append(mean_c({k: v[iva] for k, v in D12.items()}, Xs[iva] @ b, P.TARGETS))
                        sc.append(float(np.mean(cs)))
                    lam = LAMS[int(np.argmax(sc))]; b = fit_ridge(Xs, t, e, s, lam)
                    pred = lambda M, b=b, Z=Z, sn=set_name: Z(design(M, SETS[sn])) @ b
                    info, ib = dict(lam=lam, inner=sc), max(sc)
                else:
                    eps, cs = [], []
                    for itr, iva in inner:
                        ia = np.r_[itr, np.arange(n12, len(t))]
                        _, c, ep = train_mlp(Xs[ia], t[ia], e[ia], s[ia], 100, 0, Xs[iva], {k: v[iva] for k, v in D12.items()}, P.TARGETS)
                        eps.append(ep); cs.append(c)
                    n_ep = max(3, int(np.median(eps)))
                    ms = [train_mlp(Xs, t, e, s, n_ep, sd_)[0].eval() for sd_ in (42, 123, 456)]

                    def pred(M, ms=ms, Z=Z, sn=set_name):
                        with torch.no_grad():
                            return np.mean([mm(torch.as_tensor(Z(design(M, SETS[sn])))).numpy() for mm in ms], 0)
                    info, ib = dict(n_epochs=n_ep, inner=float(np.mean(cs))), float(np.mean(cs))
                outv = {}
                for c in P.TARGETS:
                    r = pred(Dte[c])
                    outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                   cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
                save(d, f, outv, info, ib)
                print(f"{mname}_{set_name} fold {f}: mean C={np.mean([v['cindex'] for v in outv.values()]):.4f} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ M5: gradient-boosted Cox trees, Optuna budget
def run_gbm(a):
    import optuna
    import xgboost as xgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    data, jf, folds = setup()
    blocks = ("clin", "expr", "alt") if a.no_report else ("clin", "rep", "expr", "alt")
    root = Path("../results/REV2_GBM") / ("xgb_33" + ("_norep" if a.no_report else ""))
    n_coh = len(P.ALL)

    def X_of(D):
        oh = np.eye(n_coh, dtype=np.float32)[D["strata"].astype(int)]     # cohort indicators (trees cannot stratify)
        return np.c_[design(D, blocks), oh]

    def y_of(D):   # xgboost Cox: negative time = censored
        return np.where(D["event"] > 0, D["time"], -D["time"]).astype(np.float32)

    for f in range(5):
        if (root / f"fold{f}.json").exists():
            continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        X, y = X_of(Dtr), y_of(Dtr)
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))

        def params(tr):
            return dict(objective="survival:cox", eval_metric="cox-nloglik", tree_method="hist", nthread=2,
                        eta=tr.suggest_float("eta", 0.01, 0.2, log=True),
                        max_depth=tr.suggest_int("max_depth", 2, 6),
                        min_child_weight=tr.suggest_float("min_child_weight", 1, 50, log=True),
                        subsample=tr.suggest_float("subsample", 0.5, 1.0),
                        colsample_bytree=tr.suggest_float("colsample_bytree", 0.2, 1.0),
                        reg_lambda=tr.suggest_float("reg_lambda", 1e-2, 50, log=True))

        def objective(tr):
            p = params(tr); nr = tr.suggest_int("n_rounds", 50, 800, step=50); cs = []
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(y))]
                bst = xgb.train(p, xgb.DMatrix(X[ia], label=y[ia]), num_boost_round=nr)
                cs.append(mean_c({k: v[iva] for k, v in D12.items()}, bst.predict(xgb.DMatrix(X[iva]), output_margin=True), P.TARGETS))
            return float(np.mean(cs))
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(objective, n_trials=a.trials)
        bp = dict(st.best_params); nr = bp.pop("n_rounds")
        p = dict(objective="survival:cox", tree_method="hist", nthread=2, **bp)
        bsts = [xgb.train({**p, "seed": sd}, xgb.DMatrix(X, label=y), num_boost_round=nr) for sd in (42, 123, 456)]
        outv = {}
        for c in P.TARGETS:
            r = np.mean([b.predict(xgb.DMatrix(X_of(Dte[c])), output_margin=True) for b in bsts], 0)
            outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                           cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
        save(root, f, outv, dict(best=st.best_params, trials=a.trials), float(st.best_value))
        print(f"xgb fold {f}: inner {st.best_value:.4f} mean C={np.mean([v['cindex'] for v in outv.values()]):.4f} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ M3: pooled linear / MLP on METABRIC
def run_metabric(a):
    data = P.load(a.endpoint); joint_cv.COHORTS = P.ALL
    ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
    if a.endpoint != "os":
        L = ext["labels"]; ext["labels"] = L.assign(os_time=L[f"{a.endpoint}_time"], os_event=L[f"{a.endpoint}_event"].fillna(0))
    jf = JointFeaturizer({c: data[c] for c in P.TARGETS}, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    tr = {c: np.arange(len(data[c]["patients"])) for c in data}
    jf.fit(tr)
    Dall = P.cat([jf.transform(c, tr[c]) for c in data])
    Dext = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=jf.external_stats(ext, "BRCA"))
    blocks = ("clin", "expr", "alt")
    X = design(Dall, blocks, has_report=False); mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
    Xs, t, e, s = Z(X), Dall["time"].astype(np.float32), Dall["event"].astype(np.float32), Dall["strata"].astype(np.int64)
    Xe = Z(design(Dext, blocks, has_report=False)); te, ee = Dext["time"].astype(float), Dext["event"].astype(float)
    # hyper-parameters: most frequent choice in the TCGA outer folds of the no-report pooled models (nothing tuned on METABRIC)
    src = Path("../results/POOLED")
    lam = Counter(json.load(open(src / "ridge_33_norep" / f"fold{f}.json"))["info"]["lam"] for f in range(5)).most_common(1)[0][0]
    mlp_dir = src / "mlp_33_norep"
    n_ep = int(np.median([json.load(open(mlp_dir / f"fold{f}.json"))["info"]["n_epochs"] for f in range(5)])) if (mlp_dir / "fold0.json").exists() else 10
    b = fit_ridge(Xs, t, e, s, lam)
    risks = {"Pooled ridge Cox, 33 types (no report)": Xe @ b}
    ms = [train_mlp(Xs, t, e, s, n_ep, sd_)[0].eval() for sd_ in (42, 123, 456)]
    with torch.no_grad():
        risks["Pooled MLP, 33 types (no report)"] = np.mean([m(torch.as_tensor(Xe)).numpy() for m in ms], 0)
    OUT = Path("../results/EXTERNAL")
    old = dict(np.load(OUT / f"risks_train-{a.endpoint}_eval-{a.endpoint}.npz"))
    assert np.allclose(old["time"], te) and np.allclose(old["event"], ee)
    risks["SE-BioPath, 33 types (no report)"] = np.load(OUT / f"risk_pre33_P2_{a.endpoint}.npy")
    risks["CoxNet multimodal (TCGA-BRCA)"] = old["CoxNet multimodal"]
    risks["CoxPH clinical (TCGA-BRCA)"] = old["CoxPH clinical (core)"]
    rng = np.random.default_rng(0); n = len(te); bs = {k: [] for k in risks}
    for _ in range(1000):
        i = rng.integers(0, n, n)
        for k in risks:
            bs[k].append(concordance_index(te[i], -risks[k][i], ee[i]))
    res = dict(endpoint=a.endpoint, lam=lam, mlp_epochs=n_ep, models={})
    for k in risks:
        res["models"][k] = dict(C=float(concordance_index(te, -risks[k], ee)), ci=np.percentile(bs[k], [2.5, 97.5]).tolist())
        np.save(OUT / f"risk_pooled_{k.split(',')[0].replace(' ', '_')}_{a.endpoint}.npy", risks[k])
    ref = "SE-BioPath, 33 types (no report)"
    for k in risks:
        if k != ref:
            d = np.array(bs[ref]) - np.array(bs[k])
            res["models"][ref][f"vs {k}"] = dict(delta=res["models"][ref]["C"] - res["models"][k]["C"],
                                                ci=np.percentile(d, [2.5, 97.5]).tolist(),
                                                p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    json.dump(res, open(OUT / f"metabric_pooled_{a.endpoint}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("modalities"); m.add_argument("--models", nargs="+", default=["ridge", "mlp"])
    m.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    m.add_argument("--folds", nargs="+", type=int, default=None)
    g = sub.add_parser("gbm"); g.add_argument("--trials", type=int, default=20); g.add_argument("--no-report", action="store_true")
    x = sub.add_parser("metabric"); x.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"])
    a = ap.parse_args()
    {"modalities": run_modalities, "gbm": run_gbm, "metabric": run_metabric}[a.cmd](a)


if __name__ == "__main__":
    main()
