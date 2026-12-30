"""Piecewise (time-varying) pooled ridge Cox: separate coefficients before / after TAU months.
The piecewise partial likelihood factorises: early model = all patients censored at TAU;
late model = patients still at risk at TAU (their event times > TAU). Per period, the input set
(clin_rep_expr or full) and the penalty are chosen on the inner splits (inner C of that period).
Usage (from src/): python tv_ridge.py [--tau 24] [--folds 0 1 ...] -> ../results/TV_RIDGE/fold<f>.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
import pretrain33 as P
from review2_linear import setup, fold_data, design, SETS, LAMS, mean_c
from pooled_baselines import fit_ridge

CANDS = ["clin_rep_expr", "full"]

def period(t, e, tau, which):
    if which == "early":
        return np.minimum(t, tau), (e * (t <= tau)).astype(np.float32), np.ones(len(t), bool)
    m = t > tau
    return t, e, m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tau", type=float, default=24.0)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5))); a = ap.parse_args()
    out = Path(f"../results/TV_RIDGE_tau{int(a.tau)}"); out.mkdir(parents=True, exist_ok=True)
    data, jf, folds = setup()
    for f in a.folds:
        if (out / f"fold{f}.json").exists(): continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        res = dict(fold=f, sel={}, pred={})
        for per in ("early", "late"):
            tp, ep, keep = period(t, e, a.tau, per)
            best = (-1, None)
            for sn in CANDS:
                X = design(Dtr, SETS[sn]); mu, sd = X.mean(0), X.std(0) + 1e-6
                Xs = ((X - mu) / sd).clip(-6, 6).astype(np.float32)
                for lam in LAMS:
                    cs = []
                    for itr, iva in inner:
                        ia = np.r_[itr, np.arange(n12, len(t))]; ia = ia[keep[ia]]
                        iv = iva[keep[iva]]
                        b = fit_ridge(Xs[ia], tp[ia], ep[ia], s[ia], lam)
                        Dv = {k: v[iv] for k, v in D12.items()}; Dv["time"] = tp[iv]; Dv["event"] = ep[iv]
                        cs.append(mean_c(Dv, Xs[iv] @ b, P.TARGETS))
                    sc = float(np.nanmean(cs))
                    res["sel"].setdefault(per, {})[f"{sn}|{lam}"] = sc
                    if sc > best[0]: best = (sc, (sn, lam, mu, sd))
                # also keep a fixed-set version for each candidate (best lam)
            for sn in CANDS + ["selected"]:
                if sn == "selected":
                    sn_, lam, mu, sd = best[1]
                else:
                    sc_ = {k: v for k, v in res["sel"][per].items() if k.startswith(sn + "|")}
                    lam = float(max(sc_, key=sc_.get).split("|")[1]); sn_ = sn
                    X = design(Dtr, SETS[sn_]); mu, sd = X.mean(0), X.std(0) + 1e-6
                X = design(Dtr, SETS[sn_]); Xs = ((X - mu) / sd).clip(-6, 6).astype(np.float32)
                b = fit_ridge(Xs[keep], tp[keep], ep[keep], s[keep], lam)
                for c in P.TARGETS:
                    r = ((design(Dte[c], SETS[sn_]) - mu) / sd).clip(-6, 6) @ b
                    res["pred"].setdefault(sn, {}).setdefault(per, {})[c] = dict(risk=r.tolist(), set=sn_, lam=lam)
        res["test_idx"] = {c: folds[c][f][1].tolist() for c in P.TARGETS}
        json.dump(res, open(out / f"fold{f}.json", "w"))
        print(f"fold {f} done ({time.time()-t0:.0f}s) early-best {max(res['sel']['early'], key=res['sel']['early'].get)} late-best {max(res['sel']['late'], key=res['sel']['late'].get)}", flush=True)

if __name__ == "__main__":
    main()
