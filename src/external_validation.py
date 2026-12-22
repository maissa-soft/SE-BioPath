"""
11 - External validation on METABRIC (independent breast cohort, never used for training or selection).

Training data : ALL patients of the 4 TCGA cohorts (joint models) or of TCGA-BRCA (single-cohort models / baselines).
Hyper-parameters: the configuration most often chosen by the inner CV in the TCGA joint nested CV, with the
median number of epochs of those folds -> nothing is tuned on METABRIC.
Feature space restricted to what METABRIC measures: genes on its expression array, mutations of its 173-gene panel,
instability = log TMB + FGA.
Metrics: Harrell's C (full follow-up and truncated at 120 months), 1000-sample bootstrap 95% CI, paired bootstrap
of the difference vs each baseline, KM split at the median risk of TCGA-BRCA training predictions.

Usage: python external_validation.py      -> results/EXTERNAL/metabric.json, results/report/fig_external.png
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis

from joint_cv import COHORTS, JointFeaturizer, cat, BASE
from train_utils import predict, train_model

SEEDS = [42, 123, 456, 789, 2024]
OUT = Path("../results/EXTERNAL"); OUT.mkdir(parents=True, exist_ok=True)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TRUNC = 120.0


def chosen_cfg(tag):
    folds = [f for c in COHORTS for f in json.load(open(f"../results/{tag}/{c}.json"))["folds"]][:5]
    keys = [json.dumps({k: v for k, v in f["cfg"].items()}, sort_keys=True) for f in folds]
    best = Counter(keys).most_common(1)[0][0]
    eps = [f["n_epochs"] for f, k in zip(folds, keys) if k == best]
    return json.loads(best), int(np.median(eps))


def cidx(t, e, r, trunc=None):
    if trunc is not None:
        e = np.where(t > trunc, 0, e); t = np.minimum(t, trunc)
    return concordance_index(t, -r, e)


def boot(t, e, risks, B=1000, seed=0, trunc=None):
    """Bootstrap CIs for each model and for the paired differences vs the first model."""
    rng = np.random.default_rng(seed); n = len(t); names = list(risks)
    vals = {k: [] for k in names}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k in names:
            vals[k].append(cidx(t[i], e[i], risks[k][i], trunc))
    return {k: np.array(v) for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_endpoint", default="os", choices=["os", "dss"])
    ap.add_argument("--eval_endpoint", default="os", choices=["os", "dss"])
    args = ap.parse_args()
    tag = f"train-{args.train_endpoint}_eval-{args.eval_endpoint}"
    data = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb")) for c in COHORTS}
    ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
    from run_cv import swap_endpoint
    if args.train_endpoint != "os":
        for c, d in data.items():
            swap_endpoint(d, args.train_endpoint)
    if args.eval_endpoint != "os":       # keep the same patients (1 unknown cause of death -> censored)
        L = ext["labels"]
        ext["labels"] = L.assign(os_time=L[f"{args.eval_endpoint}_time"], os_event=L[f"{args.eval_endpoint}_event"].fillna(0))
    jf = JointFeaturizer(data, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
    tr = {c: np.arange(len(data[c]["patients"])) for c in COHORTS}
    jf.fit(tr); meta = jf.meta()
    Dall = cat([jf.transform(c, tr[c]) for c in COHORTS])
    Dbrca = jf.transform("BRCA", tr["BRCA"])
    est = jf.external_stats(ext, "BRCA")
    Dext = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=est)
    t, e = Dext["time"].astype(float), Dext["event"].astype(float)
    print(f"features: {meta['n_expr']} genes (common TCGA+METABRIC), {meta['n_alt']} alteration columns, {Dall['onehot'].shape[1]} clinical columns")

    risks, info = {}, {}
    # ---------------- neural models
    ctag = "JOINT_linclin" if args.train_endpoint == "os" else "JOINT_DSS_linclin"
    specs = [("SE-BioPath joint, linear clinical", ctag, dict(clin_encoder="linear"), Dall),
             ("SE-BioPath joint, FT clinical", "JOINT", dict(clin_encoder="ft"), Dall),
             ("SE-BioPath TCGA-BRCA only, linear clinical", ctag, dict(clin_encoder="linear"), Dbrca)]
    cache = OUT / f"neural_cache_train-{args.train_endpoint}.pkl"
    old = OUT / "neural_cache.pkl"
    if args.train_endpoint == "os" and old.exists() and not cache.exists():
        old.rename(cache)
    cached = pickle.load(open(cache, "rb")) if cache.exists() else {}
    for name, cfg_tag, over, Dtr in specs:
        if name in cached:
            risks[name], info[name] = cached[name]; print(f"{name}: cached"); continue
        cfg0, n_ep = chosen_cfg(cfg_tag)
        cfg = {**BASE, **cfg0, **over, "fusion": "se"}
        rs, rtr_b = [], []
        for s in SEEDS:
            m, _, _ = train_model("sebiopath", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
            rb = predict(m, Dbrca, cfg=cfg); mu, sd = rb.mean(), rb.std() + 1e-8
            rs.append((predict(m, Dext, cfg=cfg) - mu) / sd); rtr_b.append((rb - mu) / sd)
        risks[name] = np.mean(rs, 0)
        info[name] = dict(cfg=cfg, epochs=n_ep, threshold=float(np.median(np.mean(rtr_b, 0))),
                          single_seed_C=[cidx(t, e, r) for r in rs])
        print(f"{name}: C={cidx(t, e, risks[name]):.4f}  (cfg {cfg['expr_mode']}-d{cfg['d']}, {n_ep} ep)", flush=True)
        cached[name] = (risks[name], info[name]); pickle.dump(cached, open(cache, "wb"))

    # ---------------- baselines trained on TCGA-BRCA (all 981 patients), tuned by 5-fold CV on TCGA-BRCA
    y = np.array(list(zip(Dbrca["event"].astype(bool), Dbrca["time"])), dtype=[("e", bool), ("t", float)])
    v = Dbrca["expr"].var(0); top = np.argsort(-v)[:1000]
    X = {"CoxPH age+stage": (Dbrca["num"][:, :2], Dext["num"][:, :2]),
         "CoxPH clinical (core)": (Dbrca["onehot"], Dext["onehot"]),
         "CoxNet multimodal": (np.concatenate([Dbrca["onehot"], Dbrca["expr"][:, top], Dbrca["alt"]], 1),
                               np.concatenate([Dext["onehot"], Dext["expr"][:, top], Dext["alt"]], 1))}
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for name, (Xtr, Xte) in X.items():
        if name == "CoxNet multimodal":
            pf = np.r_[np.full(Dbrca["onehot"].shape[1], 1e-3), np.ones(Xtr.shape[1] - Dbrca["onehot"].shape[1])]
            fit = lambda X_, y_, a: CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[a], penalty_factor=pf, max_iter=20000).fit(X_, y_)
            grid = [0.3, 0.1, 0.05, 0.02]
        else:
            fit = lambda X_, y_, a: CoxPHSurvivalAnalysis(alpha=a, n_iter=200).fit(X_, y_)
            grid = [0.1, 1.0, 10.0]
        def safe(it, iv, a):
            try:
                return cidx(Dbrca["time"][iv], Dbrca["event"][iv], fit(Xtr[it], y[it], a).predict(Xtr[iv]))
            except ArithmeticError:            # numerically unstable fit -> worst score for that alpha
                return 0.5
        sc = [np.mean([safe(it, iv, a) for it, iv in skf.split(Xtr, y["e"])]) for a in grid]
        a = grid[int(np.argmax(sc))]
        for a_try in [a] + sorted([g for g in grid if g > a]) + [1.0]:     # fall back to stronger penalty if unstable
            try:
                m = fit(Xtr, y, a_try); a = a_try; break
            except ArithmeticError:
                continue
        rb = m.predict(Xtr)
        risks[name] = m.predict(Xte); info[name] = dict(hyper=a, threshold=float(np.median(rb)))
        print(f"{name}: C={cidx(t, e, risks[name]):.4f} (hyper {a})", flush=True)

    # ---------------- pre-specified ensemble (rank average), as in the TCGA analysis
    nm = "Ensemble: joint (linear clin) + CoxNet"
    risks[nm] = (stats.rankdata(risks["SE-BioPath joint, linear clinical"]) + stats.rankdata(risks["CoxNet multimodal"])) / (2 * len(t))
    info[nm] = dict(threshold=0.5)

    # ---------------- metrics
    ref = "SE-BioPath joint, linear clinical"
    res = dict(n=int(len(t)), deaths=int(e.sum()), median_followup=float(np.median(t)), models={})
    for trunc, lab in [(None, "full"), (TRUNC, "10y")]:
        bs = boot(t, e, risks, B=1000, trunc=trunc)
        for k in risks:
            r = res["models"].setdefault(k, dict(info[k]))
            r[f"C_{lab}"] = float(cidx(t, e, risks[k], trunc))
            r[f"C_{lab}_ci"] = np.percentile(bs[k], [2.5, 97.5]).tolist()
            if k != ref:
                d = bs[ref] - bs[k]
                r[f"delta_vs_ref_{lab}"] = float(cidx(t, e, risks[ref], trunc) - r[f"C_{lab}"])
                r[f"delta_vs_ref_{lab}_ci"] = np.percentile(d, [2.5, 97.5]).tolist()
                r[f"p_boot_{lab}"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        ens = "Ensemble: joint (linear clin) + CoxNet"
        for k in risks:
            if k == ens:
                continue
            d = bs[ens] - bs[k]; r = res["models"][k]
            r[f"ensemble_minus_this_{lab}"] = float(res["models"][ens][f"C_{lab}"] - r[f"C_{lab}"])
            r[f"ensemble_minus_this_{lab}_ci"] = np.percentile(d, [2.5, 97.5]).tolist()
            r[f"ensemble_p_boot_{lab}"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    # subgroups (ER status) and KM groups
    er = ext["clin"]["ER"].values
    for k in risks:
        sub = {}
        for g in ["Positive", "Negative"]:
            mk = er == g
            sub[g] = float(cidx(t[mk], e[mk], risks[k][mk]))
        res["models"][k]["C_by_ER"] = sub
        hi = risks[k] > info[k]["threshold"]
        res["models"][k]["logrank_p"] = float(logrank_test(t[hi], t[~hi], e[hi], e[~hi]).p_value)
        res["models"][k]["n_high"] = int(hi.sum())
    json.dump(res, open(OUT / f"metabric_{tag}.json", "w"), indent=1)
    np.savez(OUT / f"risks_{tag}.npz", time=t, event=e, **{k: v for k, v in risks.items()})

    # ---------------- figure: C-index with bootstrap CI + KM of the reference model
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    names = list(risks)
    for i, k in enumerate(names):
        r = res["models"][k]
        a1.errorbar(r["C_full"], i, xerr=[[r["C_full"] - r["C_full_ci"][0]], [r["C_full_ci"][1] - r["C_full"]]],
                    fmt="o", color=PAL[0] if k.startswith("Ensemble") else "#8c8c8c", ms=6, capsize=2, lw=1.5)
        a1.text(r["C_full_ci"][1] + 0.004, i, f"{r['C_full']:.3f}", va="center", fontsize=8, color="#333333")
    a1.set_yticks(range(len(names))); a1.set_yticklabels(names, fontsize=8); a1.invert_yaxis()
    a1.set_xlabel("Harrell's C on METABRIC (95% bootstrap CI)"); a1.set_xlim(0.60, 0.70)
    a1.set_title(f"External validation, METABRIC (n={len(t)}, {int(e.sum())} deaths)", fontsize=9)
    hi = risks[ref] > info[ref]["threshold"]
    for g, lab_, col in [(~hi, "low risk", PAL[0]), (hi, "high risk", PAL[1])]:
        KaplanMeierFitter().fit(t[g], e[g], label=f"{lab_} (n={int(g.sum())})").plot_survival_function(ax=a2, color=col, lw=1.5)
    a2.set_title(f"{ref}\nthreshold from TCGA-BRCA, log-rank p = {res['models'][ref]['logrank_p']:.1e}", fontsize=8)
    a2.set_xlabel("months"); a2.set_ylabel("overall survival"); a2.legend(frameon=False, fontsize=8)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e6", lw=0.6)
    a1.set_title(f"External validation, METABRIC, {args.eval_endpoint.upper()} (train {args.train_endpoint.upper()}; n={len(t)}, {int(e.sum())} events)", fontsize=9)
    fig.savefig(f"../results/report/fig_external_{tag}.png", dpi=200, bbox_inches="tight")
    for k, r in res["models"].items():
        print(f"{k:45s} C={r['C_full']:.3f} [{r['C_full_ci'][0]:.3f},{r['C_full_ci'][1]:.3f}]  C10y={r['C_10y']:.3f}  "
              f"ER+={r['C_by_ER']['Positive']:.3f} ER-={r['C_by_ER']['Negative']:.3f}  "
              f"Δjoint={r.get('delta_vs_ref_full', 0):+.3f} p={r.get('p_boot_full', float('nan')):.3f}  "
              f"Δens={r.get('ensemble_minus_this_full', 0):+.3f} {np.round(r.get('ensemble_minus_this_full_ci', [0, 0]), 3)} p={r.get('ensemble_p_boot_full', float('nan')):.3f}  logrank={r['logrank_p']:.1e}")


if __name__ == "__main__":
    main()
