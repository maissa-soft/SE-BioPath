"""Final SE-BioPath model (four modalities, report R1 + R2 = variant T3), trained once on ALL patients of the
32 PanCanAtlas studies, for release. Configuration = the one selected in 4 of the 5 outer folds
(d = 32, PCA activity tokens, 1 layer, dropout 0.2, lr 1e-3, wd 1e-3), epochs = median of their selected epochs (8),
3 seeds (42, 123, 456); the released risk is the mean of the per-seed risks standardised per cohort.
Outputs: ../final_model/{seed42,seed123,seed456}.pt, featurizer.pkl (fitted preprocessing, no patient data), config.json
"""
import json, pickle, copy, time
from pathlib import Path
import numpy as np, torch
import pretrain33 as P, joint_cv
from txt33 import TextJF, SPEC
from train_utils import train_model

OUT = Path("../final_model"); OUT.mkdir(exist_ok=True)
data = P.load("os")
joint_cv.COHORTS = P.ALL
jf = TextJF({c: data[c] for c in P.TARGETS})
P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
jf.set_text(*SPEC["T3"])
tr = {c: np.arange(len(data[c]["patients"])) for c in data}
jf.fit(tr); meta = jf.meta()
D = P.cat([jf.transform(c, tr[c]) for c in P.TARGETS] + [jf.transform(c, tr[c]) for c in data if c in P.AUX])
cfg = {**P.BASE, **dict(expr_mode="pca", d=32, n_layers=1, dropout=0.2, input_dropout=0.1, wd=1e-3, lr=1e-3)}
N_EP = 8
t0 = time.time()
for s in [42, 123, 456]:
    m, _, _ = train_model("sebiopath_cond", cfg, meta, D, None, seed=s, max_epochs=N_EP)
    torch.save(m.state_dict(), OUT / f"seed{s}.pt")
    print(f"seed {s} done {time.time() - t0:.0f}s", flush=True)
json.dump(dict(model="sebiopath_cond", variant="T3 (four modalities, report R1 + R2)", cfg=cfg, n_epochs=N_EP,
               seeds=[42, 123, 456], n_train=int(len(D["time"])), meta={k: (v if isinstance(v, (int, float, str, list, dict)) else str(v)) for k, v in meta.items() if k != "expr_sets" and k != "alt_sets" and k != "pc_sets"}),
          open(OUT / "config.json", "w"), indent=1, default=str)
f = copy.copy(jf); f.data = None
if hasattr(f, "rf"):
    f.rf = copy.copy(jf.rf); f.rf.rep = None; f.rf.cache = {}
pickle.dump(dict(featurizer=f, meta=meta, cfg=cfg), open(OUT / "featurizer.pkl", "wb"))
print("saved", OUT)
