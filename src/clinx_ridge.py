"""Pooled ridge Cox with the enriched clinical block (build_clinx.py), same folds/inner splits as SE-BioPath.
The enriched variables are cohort-specific columns (zero for other cohorts and for the 20 auxiliary studies);
within each training fold, missing values are imputed by the training median of that cohort and a
missing-indicator column is added. Penalty chosen on the inner splits.
Usage: python clinx_ridge.py [--sets clin_rep_expr full clin] -> ../results/REV2_CLINX/ridge_<set>[_x]/fold<f>.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
import pretrain33 as P
from review2_linear import setup, fold_data, design, SETS, LAMS, mean_c, save
from pooled_baselines import fit_ridge

ROOT = Path("../results/REV2_CLINX")

def clinx_matrices(data, folds, f, CX):
    cols = [f"{c}:{v}" for c in P.TARGETS for v in CX[c].columns]
    pos = {k: i for i, k in enumerate(cols)}
    def block(c, idx, med):
        X = np.zeros((len(idx), 2 * len(cols)), np.float32)
        pats = np.asarray(data[c]["patients"])[idx]
        V = CX[c].reindex(pats)
        for v in CX[c].columns:
            j = pos[f"{c}:{v}"]; x = V[v].values.astype(float); m = np.isnan(x)
            X[:, j] = np.where(m, med[c][v], x); X[:, len(cols) + j] = m
        return X
    med = {}
    for c in P.TARGETS:
        tr = folds[c][f][0]; V = CX[c].reindex(np.asarray(data[c]["patients"])[tr])
        med[c] = V.median().fillna(0).to_dict()
    tr12 = np.concatenate([block(c, folds[c][f][0], med) for c in P.TARGETS])
    te = {c: block(c, folds[c][f][1], med) for c in P.TARGETS}
    keep = tr12.std(0) > 0
    return tr12[:, keep], {c: v[:, keep] for c, v in te.items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=["clin_rep_expr", "full", "clin"]); ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED); ap.add_argument("--site", action="store_true"); ap.add_argument("--no-x", action="store_true"); a = ap.parse_args()
    XS = ("",) if a.no_x else ("", "_x")
    global ROOT
    if a.fold_seed != P.OUTER_SEED: ROOT = Path(f"../results/REV2_CLINX_seed{a.fold_seed}")
    if a.site: ROOT = Path("../results/REV2_CLINX_SITE")
    CX = pd.read_pickle("../data/processed/clinx.pkl")
    data, jf, folds = setup(fold_seed=a.fold_seed)
    if a.site:
        from sklearn.model_selection import StratifiedGroupKFold
        ev = {c: data[c]["labels"]["os_event"].values for c in P.TARGETS}
        folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=a.fold_seed).split(ev[c], ev[c], [p[5:7] for p in data[c]["patients"]])) for c in P.TARGETS}
    for f in range(5):
        if all((ROOT / f"ridge_{sn}{x}" / f"fold{f}.json").exists() for sn in a.sets for x in XS): continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        Xx12, Xxte = clinx_matrices(data, folds, f, CX)
        Xxtr = np.concatenate([Xx12, np.zeros((len(t) - n12, Xx12.shape[1]), np.float32)])
        for sn in a.sets:
            for with_x in ((False,) if a.no_x else (False, True)):
                d = ROOT / f"ridge_{sn}{'_x' if with_x else ''}"
                if (d / f"fold{f}.json").exists(): continue
                X = design(Dtr, SETS[sn]); X = np.concatenate([X, Xxtr], 1) if with_x else X
                mu, sd = X.mean(0), X.std(0) + 1e-6
                Xs = ((X - mu) / sd).clip(-6, 6).astype(np.float32)
                sc = []
                for lam in LAMS:
                    cs = []
                    for itr, iva in inner:
                        ia = np.r_[itr, np.arange(n12, len(t))]
                        b = fit_ridge(Xs[ia], t[ia], e[ia], s[ia], lam)
                        cs.append(mean_c({k: v[iva] for k, v in D12.items()}, Xs[iva] @ b, P.TARGETS))
                    sc.append(float(np.mean(cs)))
                lam = LAMS[int(np.argmax(sc))]; b = fit_ridge(Xs, t, e, s, lam)
                outv = {}
                for c in P.TARGETS:
                    M = design(Dte[c], SETS[sn]); M = np.concatenate([M, Xxte[c]], 1) if with_x else M
                    r = (((M - mu) / sd).clip(-6, 6) @ b).astype(float)
                    from lifelines.utils import concordance_index
                    outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                   cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
                save(d, f, outv, dict(lam=lam, inner=sc), max(sc))
                print(f"fold {f} {d.name}: mean C={np.mean([v['cindex'] for v in outv.values()]):.4f} inner={max(sc):.4f} lam={lam}", flush=True)
        print(f"fold {f} done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
