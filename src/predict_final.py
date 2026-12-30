"""Apply the released SE-BioPath model to a processed cohort (data/processed/<COHORT>.pkl).
Usage: python predict_final.py BRCA  -> writes ../final_model/predictions_<COHORT>.csv (patient, risk)
Note: TCGA patients were all used to train the released model, so C-indices computed on them are in-sample;
use the cross-validated results (results/TXT33/T3) for performance estimates."""
import sys, pickle, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import pretrain33 as P
from text_feats import load_reports
from models import MODELS
from train_utils import predict, prep

M = Path("../final_model")
c = sys.argv[1]
bundle = pickle.load(open(M / "featurizer.pkl", "rb"))
jf, meta, cfg = bundle["featurizer"], bundle["meta"], bundle["cfg"]
data = P.load("os")
P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v))
jf.data = data; jf.rf.rep = load_reports()
D = jf.transform(c, np.arange(len(data[c]["patients"])))
meta_m, _ = prep(meta, D, cfg)        # PCA activity tokens: same input layout as in training
risks = []
for s in json.load(open(M / "config.json"))["seeds"]:
    m = MODELS["sebiopath_cond"](meta_m, **cfg); m.load_state_dict(torch.load(M / f"seed{s}.pt")); m.eval()
    r = predict(m, D, cfg=cfg); risks.append((r - r.mean()) / (r.std() + 1e-8))
risk = np.mean(risks, 0)
pd.DataFrame(dict(patient=data[c]["patients"], risk=risk)).to_csv(M / f"predictions_{c}.csv", index=False)
from lifelines.utils import concordance_index
print(c, "n =", len(risk), "in-sample C =", round(concordance_index(D["time"], -risk, D["event"]), 3))
