"""METABRIC: pooled ridge Cox without alterations (clinical + expression, no report), trained on the 33 TCGA types.
Penalty = most frequent choice of the TCGA outer folds of the same input set (nothing tuned on METABRIC).
Paired bootstrap (1000, seed 0) against SE-BioPath without report and the pooled ridge model with alterations."""
import json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np
from lifelines.utils import concordance_index
import joint_cv, pretrain33 as P
from joint_cv import JointFeaturizer
from pooled_baselines import fit_ridge
from review2_linear import design

ep = sys.argv[1] if len(sys.argv) > 1 else "os"
data = P.load(ep); joint_cv.COHORTS = P.ALL
ext = pickle.load(open("../data/processed/METABRIC.pkl", "rb"))
if ep != "os":
    L = ext["labels"]; ext["labels"] = L.assign(os_time=L[f"{ep}_time"], os_event=L[f"{ep}_event"].fillna(0))
jf = JointFeaturizer({c: data[c] for c in P.TARGETS}, external=[ext], mut_whitelist=ext["panel_genes"], inst_cols=["log_TMB", "FGA"])
P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
tr = {c: np.arange(len(data[c]["patients"])) for c in data}
jf.fit(tr)
Dall = P.cat([jf.transform(c, tr[c]) for c in data])
Dext = jf.transform("BRCA", np.arange(len(ext["patients"])), dext=ext, stats=jf.external_stats(ext, "BRCA"))
blocks = ("clin", "expr")
X = design(Dall, blocks, has_report=False); mu, sd = X.mean(0), X.std(0) + 1e-6
Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
lam = Counter(json.load(open(f"../results/REV2_POOLED_MOD/ridge_clin_expr/fold{f}.json"))["info"]["lam"] for f in range(5)).most_common(1)[0][0]
b = fit_ridge(Z(X), Dall["time"].astype(np.float32), Dall["event"].astype(np.float32), Dall["strata"].astype(np.int64), lam)
r = Z(design(Dext, blocks, has_report=False)) @ b
te, ee = Dext["time"].astype(float), Dext["event"].astype(float)
OUT = Path("../results/EXTERNAL")
np.save(OUT / f"risk_pooled_Pooled_ridge_noalt_{ep}.npy", r)
risks = {"noalt": r, "SE": np.load(OUT / f"risk_pre33_P2_{ep}.npy"),
         "ridge": np.load(OUT / f"risk_pooled_Pooled_ridge_Cox_{ep}.npy") if (OUT / f"risk_pooled_Pooled_ridge_Cox_{ep}.npy").exists() else None}
risks = {k: v for k, v in risks.items() if v is not None}
rng = np.random.default_rng(0); n = len(te); bs = {k: [] for k in risks}
for _ in range(1000):
    i = rng.integers(0, n, n)
    for k in risks:
        bs[k].append(concordance_index(te[i], -risks[k][i], ee[i]))
res = dict(endpoint=ep, lam=lam, C=float(concordance_index(te, -r, ee)), ci=np.percentile(bs["noalt"], [2.5, 97.5]).tolist())
for k in risks:
    if k != "noalt":
        d = np.array(bs[k]) - np.array(bs["noalt"])
        res[f"{k}_minus_noalt"] = dict(delta=float(concordance_index(te, -risks[k], ee) - res["C"]), ci=np.percentile(d, [2.5, 97.5]).tolist(),
                                       ci90=np.percentile(d, [5, 95]).tolist(), p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
json.dump(res, open(OUT / f"metabric_noalt_{ep}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
