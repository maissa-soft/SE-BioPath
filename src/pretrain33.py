"""
19 - Pre-registered 33-type pre-training (claude/protocole_preentrainement_33types.md).

P1: SE-BioPath V2 (cohort adapters) trained on the 12 evaluated cohorts + 20 auxiliary TCGA studies (always in
    training, never evaluated). Inner splits are computed on the 12 evaluated cohorts exactly as for V2
    (same Dtr order, same StratifiedKFold seed) -> same inner splits, comparable inner C.
P2: P1 + per-cohort fine-tuning (lr x 0.1, E in {0, 3, 6} epochs chosen per cohort and outer fold by inner CV).
Gene universe = genes common to the 12 evaluated cohorts (as V2); genes missing in an auxiliary cohort are set to
a constant (-> z = 0 after within-cohort standardisation).

Usage: python pretrain33.py --folds 0 1 2 3 4 [--endpoint dss]      python pretrain33.py --summarise
"""
import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

import joint_cv
import joint_ext  # noqa: F401  (CAT for the 12-cohort setting)
from joint_cv import JointFeaturizer, cat
from joint_ext import BASE as BASE12, GRID, MAX_EPOCHS, N_INNER, N_OUTER, OUTER_SEED, PATIENCE, SEEDS, VARIANTS
from train_utils import cindex, cindex_strat, predict, prep_eval, strat_loss, subset, to_tensors, train_model

TARGETS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
AUX = ["ACC", "CHOL", "DLBC", "ESCA", "GBM", "KICH", "KIRC", "KIRP", "LAML", "LGG", "MESO", "PAAD", "PCPG", "PRAD",
       "SARC", "TGCT", "THCA", "THYM", "UCS", "UVM"]
ALL = TARGETS + AUX
FT_EPOCHS = [0, 3, 6]
BASE = dict(BASE12, n_cohorts=len(ALL), **VARIANTS["V2"])
OUT = Path("../results/PRE33")


def load(endpoint):
    from run_cv import swap_endpoint
    data = {}
    for c in ALL:
        p = Path(f"../data/processed/{c}.pkl")
        if not p.exists():
            print(f"  {c}: not available, skipped"); continue
        d = pickle.load(open(p, "rb"))
        if endpoint != "os":
            swap_endpoint(d, endpoint)
        if c in AUX and (len(d["patients"]) < 10):
            continue
        data[c] = d
    return data


def trim(data, genes, sv_genes):
    """Memory: keep only the columns the featurizer can use."""
    for c, d in data.items():
        ex = d["expr"]
        if c in AUX:
            ex = ex.reindex(columns=genes, fill_value=0.0)
        else:
            ex = ex[genes]
        d["expr"] = ex.astype(np.float32)
        d["cna"] = d["cna"][[g for g in d["cna"].columns if g in sv_genes]]
        d["mut"] = d["mut"].loc[:, d["mut"].mean() >= 0.005]


def finetune_path(model, cfg, Dc, Dval=None, epochs=6, seed=0, checkpoints=(0, 3, 6)):
    """Continue training a copy of `model` on one cohort; returns {E: model copy} or {E: val C}."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"] * 0.1, weight_decay=cfg["wd"])
    T = to_tensors(prep_eval(cfg, Dc)); n = len(Dc["time"]); bs = cfg["batch_size"]; bs = n if n < 2 * bs else bs
    Tv = to_tensors(prep_eval(cfg, Dval)) if Dval is not None else None
    out = {}

    def record(e):
        m.eval()
        if Dval is not None:
            with torch.no_grad():
                out[e] = cindex_strat(Dval, m(Tv).numpy())
        else:
            out[e] = copy.deepcopy(m)
    if 0 in checkpoints:
        record(0)
    for e in range(1, epochs + 1):
        m.train(); perm = rng.permutation(n)
        for i in range(0, n, bs):
            bi = perm[i:i + bs]
            if len(bi) < 8 or T["event"][bi].sum() < 1:
                continue
            b = {k: v[bi] for k, v in T.items()}
            loss = strat_loss(m(b), b, cfg["rank_weight"], cfg["margin"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if e in checkpoints:
            record(e)
    return out


def by_stratum(D, k):
    return subset(D, np.where(D["strata"] == k)[0])


def run_fold(f, data, folds, jf):
    t0 = time.time()
    tr = {c: (folds[c][f][0] if c in TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
    jf.fit(tr); meta = jf.meta()
    Dtr12 = cat([jf.transform(c, tr[c]) for c in TARGETS])
    Daux = cat([jf.transform(c, tr[c]) for c in data if c in AUX])
    Dte = {c: jf.transform(c, folds[c][f][1]) for c in TARGETS}
    strat_ev = Dtr12["strata"] * 2 + Dtr12["event"].astype(int)
    skf = StratifiedKFold(N_INNER, shuffle=True, random_state=OUTER_SEED + 1)   # = V2 inner splits
    scores = []
    for cfg0 in GRID:
        cfg = {**BASE, **cfg0}
        cis, eps, ft = [], [], {c: {e: [] for e in FT_EPOCHS} for c in TARGETS}
        for itr, iva in skf.split(strat_ev, strat_ev):
            Di, Dv = cat([subset(Dtr12, itr), Daux]), subset(Dtr12, iva)
            m, ci, ep = train_model("sebiopath_cond", cfg, meta, Di, Dv, seed=0, max_epochs=MAX_EPOCHS, patience=PATIENCE)
            cis.append(ci); eps.append(ep)
            for k, c in enumerate(TARGETS):      # fine-tuning path evaluated on the cohort's inner validation part
                Dci, Dcv = by_stratum(subset(Dtr12, itr), k), by_stratum(Dv, k)
                if Dcv["event"].sum() < 2:
                    continue
                for e, v in finetune_path(m, cfg, Dci, Dcv, epochs=max(FT_EPOCHS), checkpoints=FT_EPOCHS).items():
                    ft[c][e].append(v)
        scores.append((float(np.mean(cis)), int(np.median(eps)) + 1, cfg, ft))
    inner_best, n_ep, cfg, ft = max(scores, key=lambda s: s[0]); n_ep = max(n_ep, 3)
    ft_choice, ft_inner = {}, {}
    for c in TARGETS:
        means = {e: float(np.mean(v)) for e, v in ft[c].items() if v}
        best = max(means.values()); ft_choice[c] = min(e for e, v in means.items() if v >= best - 1e-9)
        ft_inner[c] = means
    # inner C of P2 = mean over cohorts of the chosen fine-tuning value, scaled like cindex_strat? -> report both
    Dtr = cat([Dtr12, Daux])
    res = {v: {c: [] for c in TARGETS} for v in ["P1", "P2"]}; thr = {v: {c: [] for c in TARGETS} for v in ["P1", "P2"]}
    for s in SEEDS:
        m, _, _ = train_model("sebiopath_cond", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
        for k, c in enumerate(TARGETS):
            Dc = by_stratum(Dtr12, k)
            models = {"P1": m}
            if ft_choice[c] > 0:
                models["P2"] = finetune_path(m, cfg, Dc, None, epochs=ft_choice[c], seed=s, checkpoints=(ft_choice[c],))[ft_choice[c]]
            else:
                models["P2"] = m
            for v, mm in models.items():
                rtr = predict(mm, Dc, cfg=cfg); mu, sd = rtr.mean(), rtr.std() + 1e-8
                res[v][c].append((predict(mm, Dte[c], cfg=cfg) - mu) / sd); thr[v][c].append((rtr - mu) / sd)
    out = dict(fold=f, cfg={k: v for k, v in cfg.items()}, n_epochs=n_ep, inner_best=inner_best,
               inner_scores=[(a, b) for a, b, _, _ in scores], ft_choice=ft_choice, ft_inner=ft_inner,
               n_train=int(len(Dtr["time"])), n_aux=int(len(Daux["time"])), seconds=round(time.time() - t0), variants={})
    for v in ["P1", "P2"]:
        out["variants"][v] = {}
        for c in TARGETS:
            r = np.mean(res[v][c], 0)
            out["variants"][v][c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                         threshold=float(np.median(np.mean(thr[v][c], 0))),
                                         cindex=cindex(Dte[c]["time"], Dte[c]["event"], r))
    return out


def summarise(data, out_dir):
    folds = [json.load(open(out_dir / f"fold{f}.json")) for f in range(N_OUTER)]
    print(f"inner C (P1 selection, same splits as V2): {np.mean([fo['inner_best'] for fo in folds]):.4f}  (V2: 0.6815)")
    p2_inner = np.mean([np.mean([max(fo["ft_inner"][c].values()) for c in TARGETS if fo["ft_inner"][c]]) for fo in folds])
    p1_inner_pc = np.mean([np.mean([fo["ft_inner"][c]["0"] for c in TARGETS if fo["ft_inner"][c]]) for fo in folds])
    print(f"per-cohort inner C: E=0 {p1_inner_pc:.4f}, chosen E {p2_inner:.4f} (optimistic: max over 3 values)")
    print("fine-tuning epochs chosen:", {c: [fo["ft_choice"][c] for fo in folds] for c in TARGETS})
    for v in ["P1", "P2"]:
        d = out_dir / v; d.mkdir(exist_ok=True); per = {}
        for c in TARGETS:
            n = len(data[c]["patients"]); risk, grp = [None] * n, [None] * n
            for fo in folds:
                x = fo["variants"][v][c]
                for i, r in zip(x["test_idx"], x["risk"]):
                    risk[i] = r; grp[i] = int(r > x["threshold"])
            cis = [fo["variants"][v][c]["cindex"] for fo in folds]
            per[c] = (float(np.mean(cis)), float(np.std(cis, ddof=1)))
            json.dump(dict(model=f"SE-BioPath 33-type {v}", cohort=c, oof_risk=risk, oof_group=grp, mean=per[c][0], std=per[c][1],
                           folds=[dict(fold=fo["fold"], cindex=fo["variants"][v][c]["cindex"]) for fo in folds]),
                      open(d / f"{c}.json", "w"))
        print(v, " ".join(f"{c}={m:.3f}" for c, (m, s) in per.items()), f"| mean {np.mean([m for m, _ in per.values()]):.4f}")
        json.dump(dict(per_cohort=per), open(d / "_summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(N_OUTER)))
    ap.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"])
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out_dir = OUT if a.endpoint == "os" else Path(f"../results/PRE33_{a.endpoint.upper()}")
    data = load(a.endpoint)
    joint_cv.COHORTS = ALL                                  # strata = position in ALL (targets keep 0..11)
    folds = {c: list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in TARGETS}
    if a.summarise:
        return summarise(data, out_dir)
    jf = JointFeaturizer({c: data[c] for c in TARGETS})    # gene universe of the 12 evaluated cohorts (= V2)
    ref = data["BRCA"]
    trim(data, jf.expr_genes, set(g for v in ref["sanchez_vega"].values() for g in v))
    jf.data = data
    print(f"cohorts: {len(data)} ({sum(c in AUX for c in data)} auxiliary, {sum(len(data[c]['patients']) for c in data if c in AUX)} auxiliary patients)", flush=True)
    if a.smoke:
        global GRID, SEEDS, MAX_EPOCHS
        joint_ext.GRID[:] = joint_ext.GRID[:1]
        GRID, SEEDS, MAX_EPOCHS = GRID[:1], SEEDS[:1], 2
    d = out_dir if not a.smoke else out_dir.with_name(out_dir.name + "_smoke"); d.mkdir(parents=True, exist_ok=True)
    for f in a.folds:
        p = d / f"fold{f}.json"
        if p.exists():
            print(f"fold {f}: already done"); continue
        o = run_fold(f, data, folds, jf)
        json.dump(o, open(p, "w"))
        msg = {v: " ".join(f"{c}={o['variants'][v][c]['cindex']:.3f}" for c in TARGETS) for v in ["P1", "P2"]}
        print(f"fold {f} ({o['seconds']}s, inner {o['inner_best']:.3f}, d={o['cfg']['d']}, ep={o['n_epochs']}, ft={o['ft_choice']})\n  P1: {msg['P1']}\n  P2: {msg['P2']}", flush=True)


if __name__ == "__main__":
    main()
