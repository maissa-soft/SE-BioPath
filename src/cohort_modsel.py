"""Pre-test: does choosing the modality set PER COHORT (on inner splits) beat one pooled set?
For each outer fold and input set, refit the pooled ridge Cox (penalty already chosen on the inner
splits, REV2_POOLED_MOD) on each inner split and record the inner C of every cohort. Then, per cohort,
the set with the best inner C is selected and its outer-test C (already computed) is used.
Usage: python cohort_modsel.py  -> ../results/REV2_POOLED_MOD/cohort_inner.json, prints summary"""
import json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index
import pretrain33 as P
from review2_linear import setup, fold_data, design, SETS
from pooled_baselines import fit_ridge

CANDS = ["clin", "clin_rep", "clin_expr", "clin_alt", "clin_rep_expr", "clin_rep_alt", "clin_expr_alt", "full"]
PM = Path("../results/REV2_POOLED_MOD"); OUT = PM / "cohort_inner.json"

def main():
    res = json.load(open(OUT)) if OUT.exists() else {}
    data, jf, folds = setup()
    for f in range(5):
        if str(f) in res: continue
        t0 = time.time(); D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        res[str(f)] = {}
        for sn in CANDS:
            lam = json.load(open(PM / f"ridge_{sn}" / f"fold{f}.json"))["info"]["lam"]
            X = design(Dtr, SETS[sn]); mu, sd = X.mean(0), X.std(0) + 1e-6
            Xs = ((X - mu) / sd).clip(-6, 6).astype(np.float32)
            per = {c: [] for c in P.TARGETS}
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(t))]
                r = Xs[iva] @ fit_ridge(Xs[ia], t[ia], e[ia], s[ia], lam)
                for k, c in enumerate(P.TARGETS):
                    m = D12["strata"][iva] == k
                    per[c].append(concordance_index(D12["time"][iva][m], -r[m], D12["event"][iva][m]))
            res[str(f)][sn] = {c: float(np.mean(v)) for c, v in per.items()}
        json.dump(res, open(OUT, "w")); print(f"fold {f} ({time.time()-t0:.0f}s)", flush=True)
    # selection
    test = {sn: [json.load(open(PM / f"ridge_{sn}" / f"fold{f}.json"))["variants"]["P1"] for f in range(5)] for sn in CANDS}
    def tc(sn, f, c): return test[sn][f][c]["cindex"]
    rows = {}
    for c in P.TARGETS:
        sel = [max(CANDS, key=lambda sn: res[str(f)][sn][c]) for f in range(5)]
        rows[c] = dict(selected=sel, C_sel=float(np.mean([tc(sel[f], f, c) for f in range(5)])),
                       C_pooledset=float(np.mean([tc("clin_rep_expr", f, c) for f in range(5)])),
                       C_full=float(np.mean([tc("full", f, c) for f in range(5)])))
    for c, r in rows.items():
        print(f"{c:9s} sel {r['C_sel']:.3f} | clin_rep_expr {r['C_pooledset']:.3f} | full {r['C_full']:.3f} | {r['selected']}")
    cs = np.array([[r["C_sel"], r["C_pooledset"], r["C_full"]] for r in rows.values()])
    print("MEAN sel %.4f  clin_rep_expr %.4f  full %.4f" % tuple(cs.mean(0)))
    d = cs[:, 0] - cs[:, 1]
    print("sel - clin_rep_expr: %+.4f, cohorts >=0: %d/12" % (d.mean(), (d >= 0).sum()))
    json.dump(rows, open(PM / "cohort_modsel_summary.json", "w"), indent=1)

if __name__ == "__main__":
    main()
