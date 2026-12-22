"""
Within-stage discrimination: pair-weighted C-index computed only among patients of the same stage group
(I, II, III, IV, missing), per cohort and outer fold, then averaged over folds and cohorts.
Compares S1 (stage-stratified residual on a clinical offset) with T3 (final model) and the baselines,
plus the residual alone (S1 minus its clinical offset).
Hierarchical bootstrap (patients within folds within cohorts) for the S1 - T3 differences.
"""
import json

import numpy as np
from lifelines.utils import concordance_index

import pretrain33 as P

R = "../results/TXT33"
B = 300
rng = np.random.default_rng(0)


def pairs_c(t, e, r):
    """(concordant + 0.5 ties, comparable) counts."""
    t, e, r = map(np.asarray, (t, e, r))
    i = np.where(e > 0)[0]
    comp = (t[i][:, None] < t[None, :])
    d = r[i][:, None] - r[None, :]
    return float(((d > 0) * comp).sum() + 0.5 * ((d == 0) * comp).sum()), float(comp.sum())


def within_stage(t, e, r, s):
    num = den = 0.0
    for g in np.unique(s):
        m = s == g
        if m.sum() > 1:
            a, b = pairs_c(t[m], e[m], r[m]); num += a; den += b
    return num / den if den else np.nan


def load():
    rows = []                                   # (cohort, fold, time, event, stage, {model: risk})
    for f in range(5):
        s1 = json.load(open(f"{R}/S1/fold{f}.json"))["variants"]["P1"]
        t3 = json.load(open(f"{R}/T3/fold{f}.json"))["variants"]["P1"]
        bl = json.load(open(f"{R}/baselines/fold{f}.json"))
        for c in P.TARGETS:
            sp = json.load(open(f"../results/{c}/_split.json"))
            idx = np.array(s1[c]["test_idx"]); assert idx.tolist() == t3[c]["test_idx"] == bl[c]["test_idx"]
            t, e = np.array(sp["time"])[idx], np.array(sp["event"])[idx]
            risks = {"S1 (offset + stage-stratified residual)": np.array(s1[c]["risk"]),
                     "S1 residual only": np.array(s1[c]["resid"]),
                     "T3 (final model)": np.array(t3[c]["risk"]),
                     "Ridge clinical Cox": np.array(bl[c]["risks"]["CoxPH clinical"]),
                     "CoxNet multimodal": np.array(bl[c]["risks"]["CoxNet multimodal"]),
                     "CoxNet + R1 + R2": np.array(bl[c]["risks"]["CoxNet multimodal + R1 + R2"])}
            rows.append((c, f, t, e, np.array(s1[c]["stage"]), risks))
    return rows


def summary(rows, metric):
    out = {}
    for m in rows[0][5]:
        per_c = {}
        for c, f, t, e, s, rk in rows:
            v = metric(t, e, rk[m], s)
            per_c.setdefault(c, []).append(v)
        out[m] = {c: float(np.nanmean(v)) for c, v in per_c.items()}
    return out


def boot_diff(rows, a, b, metric):
    obs = np.nanmean([np.nanmean([metric(t, e, rk[a], s) - metric(t, e, rk[b], s) for cc, f, t, e, s, rk in rows if cc == c]) for c in P.TARGETS])
    bs = []
    for _ in range(B):
        per_c = {}
        for c, f, t, e, s, rk in rows:
            i = rng.integers(0, len(t), len(t))
            per_c.setdefault(c, []).append(metric(t[i], e[i], rk[a][i], s[i]) - metric(t[i], e[i], rk[b][i], s[i]))
        bs.append(np.nanmean([np.nanmean(v) for v in per_c.values()]))
    bs = np.array(bs)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return obs, np.percentile(bs, 2.5), np.percentile(bs, 97.5), max(p, 1 / B)


def main():
    rows = load()
    glob = lambda t, e, r, s: concordance_index(t, -r, e)
    for name, metric in [("within-stage C", within_stage), ("global C", glob)]:
        sm = summary(rows, metric)
        print(f"\n== {name} (mean over folds, then cohorts)")
        print(f"{'model':42s} mean  " + " ".join(f"{c[:5]:>6s}" for c in P.TARGETS))
        for m, d in sm.items():
            print(f"{m:42s} {np.mean(list(d.values())):.4f} " + " ".join(f"{d[c]:6.3f}" for c in P.TARGETS))
        for ref in ["T3 (final model)", "Ridge clinical Cox", "CoxNet + R1 + R2"]:
            o, lo, hi, p = boot_diff(rows, "S1 (offset + stage-stratified residual)", ref, metric)
            n = sum(sm["S1 (offset + stage-stratified residual)"][c] >= sm[ref][c] for c in P.TARGETS)
            print(f"  S1 vs {ref:28s}: {o:+.4f} [{lo:+.4f}; {hi:+.4f}] p={p:.3f}  (>= in {n}/12)")
        if name == "within-stage C":
            o, lo, hi, p = boot_diff(rows, "T3 (final model)", "Ridge clinical Cox", metric)
            print(f"  T3 vs Ridge clinical Cox       : {o:+.4f} [{lo:+.4f}; {hi:+.4f}] p={p:.3f}")
        json.dump(sm, open(f"../results/report/residual_{name.split()[0]}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
