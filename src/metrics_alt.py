"""Alternative metrics on the held-out folds (OS, seed 2024): Uno's C (truncated at 60 months, censoring
distribution from the training part of each fold) and cumulative/dynamic AUC at 36 months; mean over cohorts
unweighted and weighted by OS deaths, for Harrell's C as well. Contrasts: report (network), architecture with the
input rule and comparable budgets (network rule - ridge without alterations), architecture with the same inputs.
Cohort-level bootstrap (2000) of the weighted and unweighted mean differences."""
import json
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv
import review_stats as RS
R = RS.R
SRC = {"net": RS.SRC["T3 (final)"], "net_norep": RS.SRC["T0 no report"], "ridge": RS.SRC["Pooled ridge 33"],
       "ridge_noalt": lambda c: R / "REV2_POOLED_MOD/ridge_clin_rep_expr/P1" / f"{c}.json",
       "net_rule": lambda c: R / "RULE/net_rule/P1" / f"{c}.json", "coxnet": lambda c: R / "TXT33/baselines_wide" / c / "CoxNet_multimodal.json", "ridge_norep": RS.SRC["Pooled ridge 33 no report"]}
rows = []
for c in RS.COHORTS:
    s = json.load(open(R / c / "_split.json")); t, e = np.array(s["time"], float), np.array(s["event"], bool)
    for m, src in SRC.items():
        r = np.array(json.load(open(src(c)))["oof_risk"], float); h, u, a = [], [], []
        for f in s["folds"]:
            te = np.array(f); tr = np.setdiff1d(np.arange(len(t)), te)
            h.append(concordance_index(t[te], -r[te], e[te]))
            te = te[t[te] < t[tr].max()]   # IPCW needs test times inside the training follow-up
            ytr, yte = Surv.from_arrays(e[tr], t[tr]), Surv.from_arrays(e[te], t[te])
            tau = min(60.0, t[tr][e[tr]].max() - 1e-6, t[te].max() - 1e-6)
            u.append(concordance_index_ipcw(ytr, yte, r[te], tau=tau)[0])
            t36 = 36.0 if (t[te].min() < 36 < t[te].max() and t[tr].max() > 36) else np.median(t[te][e[te]])
            a.append(cumulative_dynamic_auc(ytr, yte, r[te], [t36])[0][0])
        rows.append(dict(cohort=c, model=m, harrell=np.mean(h), uno=np.mean(u), auc36=np.mean(a), deaths=int(e.sum())))
df = pd.DataFrame(rows); df.to_csv(R / "report" / "metrics_alt_cohort.csv", index=False)
W = df.groupby("cohort").deaths.first()
def means(m, k):
    v = df[df.model == m].set_index("cohort")[k].loc[RS.COHORTS]
    return v.mean(), np.average(v, weights=W.loc[RS.COHORTS])
out = []
for m in SRC:
    for k in ["harrell", "uno", "auc36"]:
        u, w = means(m, k); out.append(dict(key=f"MET.{k}.{m}", unweighted=u, weighted=w))
rng = np.random.default_rng(0)
for a, b, nm in [("net", "net_norep", "report"), ("ridge", "ridge_norep", "report_ridge"), ("net_rule", "ridge_noalt", "rule"), ("net", "ridge", "sameinputs")]:
    for k in ["harrell", "uno", "auc36"]:
        d = (df[df.model == a].set_index("cohort")[k] - df[df.model == b].set_index("cohort")[k]).loc[RS.COHORTS].values
        w = W.loc[RS.COHORTS].values; bs_u, bs_w = [], []
        for _ in range(2000):
            i = rng.integers(0, 12, 12); bs_u.append(d[i].mean()); bs_w.append(np.average(d[i], weights=w[i]))
        out.append(dict(key=f"MET.d.{nm}.{k}", unweighted=d.mean(), weighted=np.average(d, weights=w),
                        u_lo=np.percentile(bs_u, 2.5), u_hi=np.percentile(bs_u, 97.5), w_lo=np.percentile(bs_w, 2.5), w_hi=np.percentile(bs_w, 97.5)))
o = pd.DataFrame(out); o.to_csv(R / "report" / "metrics_alt.csv", index=False); print(o.round(4).to_string())
