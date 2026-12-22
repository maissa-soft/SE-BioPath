"""24 - Single METABRIC test of the selected missing-data variant (M2), trained on all 10,695 patients (OS)."""
import json, pickle
from collections import Counter
from pathlib import Path
import numpy as np
from lifelines.utils import concordance_index
import joint_cv
import missing33 as M
from joint_cv import cat
from pretrain33 import ALL, AUX, TARGETS

V = "M2"; SEEDS = [42, 123, 456, 789, 2024]
folds = [json.load(open(M.OUT / V / f"fold{f}.json")) for f in range(5)]
keys = [json.dumps({k: v for k, v in f["cfg"].items()}, sort_keys=True) for f in folds]
cfg = json.loads(Counter(keys).most_common(1)[0][0]); n_ep = int(np.median([f["n_epochs"] for f, k in zip(folds, keys) if k == json.dumps(cfg, sort_keys=True)]))
data = M.load(); joint_cv.COHORTS = ALL
ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
jf = M.FullFeaturizer({c: data[c] for c in TARGETS}, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
M.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
tr = {c: np.arange(len(data[c]["patients"])) for c in data}
jf.fit(tr); meta = jf.meta()
Dall = cat([M.add_keys(jf.transform(c, tr[c]), True) for c in data])
Dbrca = M.add_keys(jf.transform("BRCA", tr["BRCA"]), True)
Dx = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=jf.external_stats(ext, "BRCA"))
Dx["avail"] = np.ones((len(Dx["time"]), 3), np.float32); Dx["pattern"] = np.full(len(Dx["time"]), 7, np.int64); M.add_keys(Dx, True)
t, e = Dx["time"].astype(float), Dx["event"].astype(float)
print(f"cfg d={cfg['d']} epochs={n_ep}; train {len(Dall['time'])}", flush=True)
rs = []
for s in SEEDS:
    m, _, _ = M.train_miss(cfg, meta, Dall, None, seed=s, max_epochs=n_ep)
    rb = M.predict_miss(m, Dbrca, cfg); rs.append((M.predict_miss(m, Dx, cfg) - rb.mean()) / (rb.std() + 1e-8))
    print(f"  seed {s}: C={concordance_index(t, -rs[-1], e):.4f}", flush=True)
r = np.mean(rs, 0); old = dict(np.load("../results/EXTERNAL/risks_train-os_eval-os.npz"))
p2 = np.load("../results/EXTERNAL/risk_pre33_P2_os.npy")
rng = np.random.default_rng(0); n = len(t); bs = {k: [] for k in ["M2", "P2", "CoxNet", "Clin"]}
risks = dict(M2=r, P2=p2, CoxNet=old["CoxNet multimodal"], Clin=old["CoxPH clinical (core)"])
for _ in range(1000):
    i = rng.integers(0, n, n)
    for k in bs: bs[k].append(concordance_index(t[i], -risks[k][i], e[i]))
res = {k: dict(C=concordance_index(t, -v, e), ci=np.percentile(bs[k], [2.5, 97.5]).tolist()) for k, v in risks.items()}
for k in ["P2", "CoxNet", "Clin"]:
    d = np.array(bs["M2"]) - np.array(bs[k]); res["M2"][f"vs {k}"] = dict(delta=res["M2"]["C"] - res[k]["C"], ci=np.percentile(d, [2.5, 97.5]).tolist(), p=float(2 * min((d <= 0).mean(), (d >= 0).mean())))
print(json.dumps(res, indent=1)); json.dump(res, open("../results/EXTERNAL/metabric_miss_M2_os.json", "w"), indent=1)
