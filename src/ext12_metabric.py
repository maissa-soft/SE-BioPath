"""
16 - Single pre-specified METABRIC test of the selected 12-cohort variant (V2, cohort adapters).

Training: ALL patients of the 12 TCGA cohorts; METABRIC patients are routed through the BRCA adapter.
Hyper-parameters: the configuration most often chosen by the inner CV in the 5 outer folds of V2, median epochs.
Feature space restricted to what METABRIC measures (as external_validation.py). Nothing is tuned on METABRIC.
Compared with the baselines and the earlier models whose METABRIC risks are stored in results/EXTERNAL/risks_*.npz.
Usage: python ext12_metabric.py --endpoint os|dss   (trained and evaluated on the same endpoint)
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from lifelines.utils import concordance_index
from scipy import stats

import joint_ext  # noqa: F401  (sets joint_cv.COHORTS / CAT for 12 cohorts)
from joint_cv import JointFeaturizer, cat
from joint_ext import BASE, COHORTS, VARIANTS
from train_utils import predict, train_model

SEEDS = [42, 123, 456, 789, 2024]
OUT = Path("../results/EXTERNAL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="os", choices=["os", "dss"])
    ap.add_argument("--variant", default="V2")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    src = Path("../results/EXT12" if a.endpoint == "os" else "../results/EXT12_DSS") / a.variant
    folds = [json.load(open(src / f"fold{f}.json")) for f in range(5)]
    keys = [json.dumps(f["cfg"], sort_keys=True) for f in folds]
    best = Counter(keys).most_common(1)[0][0]
    cfg = json.loads(best); n_ep = int(np.median([f["n_epochs"] for f, k in zip(folds, keys) if k == best]))
    data = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb")) for c in COHORTS}
    ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
    if a.endpoint != "os":
        from run_cv import swap_endpoint
        for d in data.values():
            swap_endpoint(d, a.endpoint)
        L = ext["labels"]
        ext["labels"] = L.assign(os_time=L[f"{a.endpoint}_time"], os_event=L[f"{a.endpoint}_event"].fillna(0))
    jf = JointFeaturizer(data, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
    tr = {c: np.arange(len(data[c]["patients"])) for c in COHORTS}
    jf.fit(tr); meta = jf.meta()
    Dall = cat([jf.transform(c, tr[c]) for c in COHORTS])
    Dbrca = jf.transform("BRCA", tr["BRCA"])
    Dext = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=jf.external_stats(ext, "BRCA"))
    t, e = Dext["time"].astype(float), Dext["event"].astype(float)
    print(f"cfg d={cfg['d']} epochs={n_ep}; {meta['n_expr']} genes, {meta['n_alt']} alt cols; METABRIC n={len(t)} events={int(e.sum())}", flush=True)
    seeds = SEEDS[:1] if a.smoke else SEEDS
    rs = []
    for s in seeds:
        m, _, _ = train_model("sebiopath_cond", cfg, meta, Dall, None, seed=s, max_epochs=1 if a.smoke else n_ep)
        rb = predict(m, Dbrca, cfg=cfg); mu, sd = rb.mean(), rb.std() + 1e-8
        rs.append((predict(m, Dext, cfg=cfg) - mu) / sd)
        print(f"  seed {s}: C={concordance_index(t, -rs[-1], e):.4f}", flush=True)
    if a.smoke:
        return
    risk = np.mean(rs, 0)
    old = dict(np.load(OUT / f"risks_train-{a.endpoint}_eval-{a.endpoint}.npz"))
    assert np.allclose(old["time"], t) and np.allclose(old["event"], e), "patient order differs from stored risks"
    risks = {f"SE-BioPath 12-cohort {a.variant}": risk}
    for k, v in old.items():
        if k not in ("time", "event"):
            risks[k] = v
    risks[f"Ensemble {a.variant} + CoxNet"] = (stats.rankdata(risk) + stats.rankdata(old["CoxNet multimodal"])) / (2 * len(t))
    rng = np.random.default_rng(0); B = 1000; n = len(t)
    bs = {k: [] for k in risks}
    for _ in range(B):
        i = rng.integers(0, n, n)
        for k in risks:
            bs[k].append(concordance_index(t[i], -risks[k][i], e[i]))
    bs = {k: np.array(v) for k, v in bs.items()}
    res = dict(endpoint=a.endpoint, cfg=cfg, epochs=n_ep, n=int(n), events=int(e.sum()),
               single_seed_C=[float(concordance_index(t, -r, e)) for r in rs], models={})
    for k in risks:
        res["models"][k] = dict(C=float(concordance_index(t, -risks[k], e)), ci=np.percentile(bs[k], [2.5, 97.5]).tolist())
    for pm in [f"SE-BioPath 12-cohort {a.variant}", f"Ensemble {a.variant} + CoxNet"]:
        for k in risks:
            if k == pm:
                continue
            d = bs[pm] - bs[k]
            res["models"][pm][f"vs {k}"] = dict(delta=res["models"][pm]["C"] - res["models"][k]["C"],
                                                ci=np.percentile(d, [2.5, 97.5]).tolist(),
                                                p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
    json.dump(res, open(OUT / f"metabric_ext12_{a.variant}_{a.endpoint}.json", "w"), indent=1)
    np.save(OUT / f"risk_ext12_{a.variant}_{a.endpoint}.npy", risk)
    for k, r in res["models"].items():
        print(f"{k:45s} C={r['C']:.4f} [{r['ci'][0]:.3f}; {r['ci'][1]:.3f}]")
    for pm in [f"SE-BioPath 12-cohort {a.variant}", f"Ensemble {a.variant} + CoxNet"]:
        for k, v in res["models"][pm].items():
            if k.startswith("vs "):
                print(f"  {pm} {k}: Δ={v['delta']:+.4f} [{v['ci'][0]:+.4f}; {v['ci'][1]:+.4f}] p={v['p']:.3f}")


if __name__ == "__main__":
    main()
