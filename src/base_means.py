"""Per-cohort mean-over-folds C of report baselines in a TXT33 baselines directory."""
import json, sys, numpy as np, pandas as pd
from lifelines.utils import concordance_index
C = ["BRCA","UCEC","CESC","OV","HNSC","LUSC","SKCM","BLCA","LUAD","STAD","LIHC","COADREAD"]
d, base = sys.argv[1], sys.argv[2]          # e.g. ../results/TXT33/baselines_r1x ../results
B = [json.load(open(f"{d}/fold{f}.json")) for f in range(5)]
rows = {}
for c in C:
    s = json.load(open(f"{base}/{c}/_split.json")); t, e = np.array(s["time"]), np.array(s["event"])
    for k in B[0][c]["risks"]:
        cs = [concordance_index(t[np.array(b[c]["test_idx"])], -np.array(b[c]["risks"][k]), e[np.array(b[c]["test_idx"])]) for b in B]
        rows.setdefault(k, {})[c] = np.mean(cs)
df = pd.DataFrame(rows).T[C]; df["Mean"] = df.mean(1)
print(df.round(3).to_string()); df.to_csv(sys.argv[3])
