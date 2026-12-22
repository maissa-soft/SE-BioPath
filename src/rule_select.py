"""Input rule applied to both families with comparable budgets (OS, seed 2024).
Network: in each outer fold, the configuration with the highest inner C among 12 trained candidates
(10 random-search configurations with the four modalities + 2 grid configurations without alterations).
Ridge: 7 penalties x 2 input sets (with / without alterations), highest inner C (the set without alterations wins in all folds).
Writes ../results/RULE/net_rule/P1/<cohort>.json and the contrast with the ridge model without alterations
(and with the four-modality ridge) to ../results/report/rule_select.csv (keys RULE.*)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import review_stats as RS
R = RS.R
A, B = R / "TXT33_RS/T3", R / "REV2_ABL33/M_clinrep_expr"
out = R / "RULE/net_rule"; (out / "P1").mkdir(parents=True, exist_ok=True)
choice = []
oof = {}
for f in range(5):
    a, b = json.load(open(A / f"fold{f}.json")), json.load(open(B / f"fold{f}.json"))
    src = a if a["inner_best"] >= b["inner_best"] else b
    choice.append(dict(fold=f, inner_rs=a["inner_best"], inner_noalt=b["inner_best"], chosen="RS, four modalities" if src is a else "grid, no alterations"))
    for c, v in src["variants"]["P1"].items():
        oof.setdefault(c, {})[f] = v
for c in RS.COHORTS:
    n = sum(len(oof[c][f]["test_idx"]) for f in range(5)); r = np.full(n, np.nan)
    for f in range(5):
        r[np.array(oof[c][f]["test_idx"])] = oof[c][f]["risk"]
    json.dump(dict(cohort=c, oof_risk=r.tolist()), open(out / "P1" / f"{c}.json", "w"))
print(pd.DataFrame(choice).to_string())
RS.SRC["NetRule"] = lambda c: out / "P1" / f"{c}.json"
RS.SRC["RidgeNoalt"] = lambda c: R / "REV2_POOLED_MOD/ridge_clin_rep_expr/P1" / f"{c}.json"
data = {c: RS.load(c) for c in RS.COHORTS}
rows = []
cs = []
for c in RS.COHORTS:
    t, e, folds = data[c]; r = np.array(json.load(open(RS.SRC["NetRule"](c)))["oof_risk"]); RS.CACHE[("NetRule", c)] = r
    cs.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
rows.append(dict(key="RULE.C.net", value=float(np.mean(cs))))
for b in ["RidgeNoalt", "Pooled ridge 33", "T3 (final)"]:
    for c in RS.COHORTS:
        RS.CACHE[(b, c)] = np.array(json.load(open(RS.SRC[b](c)))["oof_risk"], float)
    obs, bt, per = RS.compare("NetRule", b, data, np.random.default_rng(0)); bj = bt[:, 0]
    rows.append(dict(key=f"RULE.net-{b}", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                     lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                     ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
pd.DataFrame(rows).to_csv(R / "report" / "rule_select.csv", index=False)
pd.DataFrame(choice).to_csv(R / "report" / "rule_select_choice.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string())
