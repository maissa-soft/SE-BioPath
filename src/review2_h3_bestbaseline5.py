"""H5 (code key H1/H3): final model vs the best of FIVE per-cohort baselines, including the two with report features
(Cox age+stage(+grade), ridge clinical Cox, CoxNet of the final feature set), hierarchical bootstrap.
Output: ../results/report/review2_h3_bestbaseline5.csv (read by review2_primary.py)."""
import sys; sys.path.insert(0,'.')
import json, numpy as np, pandas as pd, review_stats as RS
from pathlib import Path
R=RS.R
cand={"age":lambda c: R/c/"CoxPH_age+stage+grade.json","clin":RS.SRC["CoxPH clinical"],"net":RS.SRC["CoxNet multimodal"],"clin_r1":RS.SRC["CoxPH clinical + R1"],"net_r1r2":RS.SRC["CoxNet multimodal + R1 + R2"]}
best={}
for c in RS.COHORTS:
    m={k:json.load(open(f(c))).get("mean") for k,f in cand.items()}
    if m["clin"] is None or m["net"] is None:
        t,e,folds=RS.load(c)
        from lifelines.utils import concordance_index
        for k in m:
            r=np.array(json.load(open(cand[k](c)))["oof_risk"],float)
            m[k]=np.mean([concordance_index(t[f],-r[f],e[f]) for f in folds])
    best[c]=max(m,key=m.get); print(c,{k:round(v,3) for k,v in m.items()},best[c])
RS.SRC["best"]=lambda c: cand[best[c]](c)
RS.B=1000
data={c:RS.load(c) for c in RS.COHORTS}; rng=np.random.default_rng(0)
for n in ("T3 (final)","best"):
    for c in RS.COHORTS: RS.CACHE[(n,c)]=np.array(json.load(open(RS.SRC[n](c)))["oof_risk"],float)
obs,bt,per=RS.compare("T3 (final)","best",data,rng)
bj=bt[:,0]; print("H3", obs[0], np.percentile(bj,[2.5,97.5]), 2*min((bj<=0).mean(),(bj>=0).mean()), sum(per[c][0]>=0 for c in RS.COHORTS))
pd.DataFrame([dict(diff=obs[0],lo95=np.percentile(bj,2.5),hi95=np.percentile(bj,97.5),p=2*min((bj<=0).mean(),(bj>=0).mean()),ge=int(sum(per[c][0]>=0 for c in RS.COHORTS)))]).to_csv('../results/report/review2_h3_bestbaseline5.csv',index=False)
