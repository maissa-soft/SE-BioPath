"""
20 - Single METABRIC test of the 33-type model (P2), as pre-registered.

Training: all patients of the 32 TCGA studies (12 evaluated + 20 auxiliary); METABRIC routed through the BRCA
adapter; fine-tuning on TCGA-BRCA with the number of epochs most often chosen for BRCA in the outer folds
(ties -> smaller). Configuration / epochs: most frequent in the outer folds of the same endpoint (falls back to the
OS run for DSS when no DSS run exists, stated in the output). Feature space restricted to what METABRIC measures.
Usage: python pre33_metabric.py --endpoint os|dss
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from lifelines.utils import concordance_index
from scipy import stats

import joint_cv
import pretrain33 as P
from joint_cv import JointFeaturizer, cat
from train_utils import predict, subset, train_model

SEEDS = [42, 123, 456, 789, 2024]
OUT = Path("../results/EXTERNAL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="os", choices=["os", "dss"])
    a = ap.parse_args()
    src = P.OUT if a.endpoint == "os" else Path("../results/PRE33_DSS")
    note = ""
    if not (src / "fold0.json").exists():
        src, note = P.OUT, "cfg/epochs taken from the OS run (no DSS run)"
    folds = [json.load(open(src / f"fold{f}.json")) for f in range(5)]
    keys = [json.dumps(f["cfg"], sort_keys=True) for f in folds]
    best = Counter(keys).most_common(1)[0][0]
    cfg = json.loads(best); n_ep = int(np.median([f["n_epochs"] for f, k in zip(folds, keys) if k == best]))
    cnt = Counter(f["ft_choice"]["BRCA"] for f in folds); top = max(cnt.values()); e_ft = min(e for e, v in cnt.items() if v == top)

    data = P.load(a.endpoint)
    joint_cv.COHORTS = P.ALL
    ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
    if a.endpoint != "os":
        L = ext["labels"]
        ext["labels"] = L.assign(os_time=L[f"{a.endpoint}_time"], os_event=L[f"{a.endpoint}_event"].fillna(0))
    jf = JointFeaturizer({c: data[c] for c in P.TARGETS}, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v))
    jf.data = data
    tr = {c: np.arange(len(data[c]["patients"])) for c in data}
    jf.fit(tr); meta = jf.meta()
    Dall = cat([jf.transform(c, tr[c]) for c in data])
    Dbrca = jf.transform("BRCA", tr["BRCA"])
    Dext = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=jf.external_stats(ext, "BRCA"))
    t, e = Dext["time"].astype(float), Dext["event"].astype(float)
    print(f"{note} cfg d={cfg['d']} epochs={n_ep} BRCA fine-tuning={e_ft} ({dict(cnt)}); {len(Dall['time'])} training patients", flush=True)
    rs = {"P1": [], "P2": []}
    for s in SEEDS:
        m, _, _ = train_model("sebiopath_cond", cfg, meta, Dall, None, seed=s, max_epochs=n_ep)
        mods = {"P1": m, "P2": P.finetune_path(m, cfg, Dbrca, None, epochs=e_ft, seed=s, checkpoints=(e_ft,))[e_ft] if e_ft else m}
        for v, mm in mods.items():
            rb = predict(mm, Dbrca, cfg=cfg); rs[v].append((predict(mm, Dext, cfg=cfg) - rb.mean()) / (rb.std() + 1e-8))
        print(f"  seed {s}: P2 C={concordance_index(t, -rs['P2'][-1], e):.4f}", flush=True)
    old = dict(np.load(OUT / f"risks_train-{a.endpoint}_eval-{a.endpoint}.npz"))
    assert np.allclose(old["time"], t) and np.allclose(old["event"], e)
    v2 = np.load(OUT / f"risk_ext12_V2_{a.endpoint}.npy")
    risks = {"SE-BioPath 33-type P2": np.mean(rs["P2"], 0), "SE-BioPath 33-type P1": np.mean(rs["P1"], 0),
             "SE-BioPath 12-cohort V2": v2, "CoxPH clinical (core)": old["CoxPH clinical (core)"],
             "CoxNet multimodal": old["CoxNet multimodal"]}
    risks["Ensemble P2 + CoxNet"] = (stats.rankdata(risks["SE-BioPath 33-type P2"]) + stats.rankdata(old["CoxNet multimodal"])) / (2 * len(t))
    np.save(OUT / f"risk_pre33_P2_{a.endpoint}.npy", risks["SE-BioPath 33-type P2"])
    rng = np.random.default_rng(0); n = len(t); bs = {k: [] for k in risks}
    for _ in range(1000):
        i = rng.integers(0, n, n)
        for k in risks:
            bs[k].append(concordance_index(t[i], -risks[k][i], e[i]))
    bs = {k: np.array(v) for k, v in bs.items()}
    er = ext["clin"]["ER"].values
    res = dict(endpoint=a.endpoint, note=note, cfg=cfg, epochs=n_ep, ft_epochs_brca=e_ft, models={})
    for k in risks:
        res["models"][k] = dict(C=float(concordance_index(t, -risks[k], e)), ci=np.percentile(bs[k], [2.5, 97.5]).tolist(),
                                C_ERpos=float(concordance_index(t[er == "Positive"], -risks[k][er == "Positive"], e[er == "Positive"])),
                                C_ERneg=float(concordance_index(t[er == "Negative"], -risks[k][er == "Negative"], e[er == "Negative"])))
        print(f"{k:28s} C={res['models'][k]['C']:.4f} [{res['models'][k]['ci'][0]:.3f}; {res['models'][k]['ci'][1]:.3f}]  ER+ {res['models'][k]['C_ERpos']:.3f}  ER- {res['models'][k]['C_ERneg']:.3f}")
    pm = "SE-BioPath 33-type P2"
    for k in risks:
        if k != pm:
            d = bs[pm] - bs[k]
            res["models"][pm][f"vs {k}"] = dict(delta=res["models"][pm]["C"] - res["models"][k]["C"], ci=np.percentile(d, [2.5, 97.5]).tolist(),
                                                p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
            x = res["models"][pm][f"vs {k}"]; print(f"  P2 vs {k}: Δ={x['delta']:+.4f} [{x['ci'][0]:+.4f}; {x['ci'][1]:+.4f}] p={x['p']:.3f}")
    json.dump(res, open(OUT / f"metabric_pre33_{a.endpoint}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
