"""Evaluate piecewise ridge (tv_ridge.py) vs static models with a time-dependent concordance:
for a comparable pair (i has an event at t_i < t_j), compare the scores both models give at time t_i.
For a static score this is Harrell's C on pooled out-of-fold predictions.
Usage: python tv_eval.py [--tau 24] [--B 500]"""
import argparse, json
from pathlib import Path
import numpy as np
import review_stats as RS

def tdc(t, e, s_early, s_late, tau, idx=None):
    if idx is not None: t, e, s_early, s_late = t[idx], e[idx], s_early[idx], s_late[idx]
    o = np.argsort(t); t, e, a, b = t[o], e[o], s_early[o], s_late[o]
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        j = np.where(t > t[i])[0]
        if len(j) == 0: continue
        si = a[i] if t[i] <= tau else b[i]; sj = (a if t[i] <= tau else b)[j]
        num += (si > sj).sum() + 0.5 * (si == sj).sum(); den += len(j)
    return num / den if den else np.nan

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tau", type=float, default=24); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(); d = Path(f"../results/TV_RIDGE_tau{int(a.tau)}"); F = [json.load(open(d / f"fold{f}.json")) for f in range(5)]
    PM = Path("../results/REV2_POOLED_MOD"); models = {}
    for c in RS.COHORTS:
        t, e, _ = RS.load(c); n = len(t)
        for v in ("clin_rep_expr", "full", "selected"):
            E = np.zeros(n); L = np.zeros(n)
            for fo in F:
                ix = fo["test_idx"][c]; E[ix] = fo["pred"][v]["early"][c]["risk"]; L[ix] = fo["pred"][v]["late"][c]["risk"]
            models.setdefault("piecewise " + v, {})[c] = (E, L)
        for name, src in [("static ridge clin_rep_expr", PM / "ridge_clin_rep_expr/P1"), ("static ridge full", PM / "ridge_full/P1"), ("SE-BioPath", None)]:
            r = np.array(json.load(open(RS.SRC["T3 (final)"](c) if src is None else src / f"{c}.json"))["oof_risk"], float)
            models.setdefault(name, {})[c] = (r, r)
    lab = {c: tuple(np.asarray(x, float) for x in RS.load(c)[:2]) for c in RS.COHORTS}
    obs = {m: np.mean([tdc(*lab[c], *models[m][c], a.tau) for c in RS.COHORTS]) for m in models}
    for m in models: print(f"{m:32s} tdC {obs[m]:.4f}")
    rng = np.random.default_rng(0); refs = ["static ridge clin_rep_expr", "SE-BioPath"]
    pairs = [(x, y) for x in ("piecewise selected", "piecewise clin_rep_expr", "piecewise full") for y in refs]
    bt = {p: [] for p in pairs}
    for _ in range(a.B):
        idx = {c: rng.integers(0, len(lab[c][0]), len(lab[c][0])) for c in RS.COHORTS}
        cache = {}
        for m in set(sum(pairs, ())):
            cache[m] = np.mean([tdc(*lab[c], *models[m][c], a.tau, idx[c]) for c in RS.COHORTS])
        for p in pairs: bt[p].append(cache[p[0]] - cache[p[1]])
    out = []
    for p in pairs:
        b = np.array(bt[p]); lo, hi = np.percentile(b, [2.5, 97.5]); l9, h9 = np.percentile(b, [5, 95])
        pv = min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()))
        out.append(dict(A=p[0], B=p[1], diff=obs[p[0]] - obs[p[1]], lo95=lo, hi95=hi, lo90=l9, hi90=h9, p=pv))
        print(f"{p[0]} vs {p[1]}: {obs[p[0]]-obs[p[1]]:+.4f} [{lo:+.4f}; {hi:+.4f}] p={pv:.3f}")
    json.dump(dict(tdc=obs, pairs=out), open(d / "eval.json", "w"), indent=1)

if __name__ == "__main__":
    main()
