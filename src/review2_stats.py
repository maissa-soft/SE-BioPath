"""Revision 2: statistics for the new runs (M1, M2, M5), same procedure as review_stats.py.

1. builds out-of-fold files <run>/P1/<COHORT>.json from the fold files of every finished run;
2. paired comparisons over the 12 cohorts (hierarchical patient bootstrap, 95% CI, TOST at +/-0.01 C,
   Uno's C and time-dependent AUC);
3. writes the LaTeX rows of the two new tables of the revised article (tab:abl33 and tab:modpool).

Usage (from src/): python review2_stats.py [--B 1000] [--fold-seed 2024]
Output: ../results/report/review2_ablations33.csv, review2_modalities.csv, review2_tables.tex
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import review_stats as RS

R = Path("../results")
COH = RS.COHORTS


def build_oof(run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / "fold4.json").exists():
        return False
    F = [json.load(open(run_dir / f"fold{f}.json")) for f in range(5)]
    (run_dir / "P1").mkdir(exist_ok=True)
    for c in COH:
        n = len(json.load(open(R / c / "_split.json"))["time"])
        r = [None] * n
        for fo in F:
            v = fo["variants"]["P1"][c]
            for i, x in zip(v["test_idx"], v["risk"]):
                r[i] = x
        json.dump(dict(cohort=c, oof_risk=r, mean=float(np.mean([fo["variants"]["P1"][c]["cindex"] for fo in F]))),
                  open(run_dir / "P1" / f"{c}.json", "w"))
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--fold-seed", type=int, default=2024)
    a = ap.parse_args(); RS.B = a.B
    sfx = "" if a.fold_seed == 2024 else f"_seed{a.fold_seed}"
    abl = R / f"REV2_ABL33{sfx}"
    names = {"A_noSE": "Final, w/o SE gate", "A_norank": "Final, w/o rank loss", "A_mlp": "Final, Transformer -> MLP",
             "A_flat": "Final, one token per modality", "A_rand": "Final, random gene sets",
             "M_clin": "Deep, clinical only", "M_clinrep": "Deep, clinical + report",
             "M_clinrep_expr": "Deep, clinical + report + expression", "M_clinrep_alt": "Deep, clinical + report + alterations"}
    ref = "T3 (final)"
    if sfx:     # confirmatory split: the reference T3 / T0 are re-run inside REV2_ABL33_seed<k>
        for v, n in [("T3", "T3 (final)"), ("T0", "T0 no report")]:
            if build_oof(abl / v):
                RS.SRC[n] = (lambda d: lambda c: d / "P1" / f"{c}.json")(abl / v)
    for v, n in names.items():
        if build_oof(abl / v):
            RS.SRC[n] = (lambda d: lambda c: d / "P1" / f"{c}.json")(abl / v)
    pm = R / "REV2_POOLED_MOD"
    for m in ["ridge", "mlp"]:
        for s in ["clin", "clin_rep", "clin_rep_expr", "clin_rep_alt", "full", "clin_expr_alt"]:
            if build_oof(pm / f"{m}_{s}"):
                RS.SRC[f"Pooled {m}, {s}"] = (lambda d: lambda c: d / "P1" / f"{c}.json")(pm / f"{m}_{s}")
    for g in ["xgb_33", "xgb_33_norep"]:
        if build_oof(R / "REV2_GBM" / g):
            RS.SRC[f"Pooled GBM {g}"] = (lambda d: lambda c: d / "P1" / f"{c}.json")(R / "REV2_GBM" / g)

    pairs_abl = [(n, ref) for n in names.values() if n in RS.SRC and not n.startswith("Deep")]
    pairs_mod = ([(n, "Deep, clinical only") for n in names.values() if n.startswith("Deep") and n in RS.SRC and n != "Deep, clinical only"]
                 + [(ref, n) for n in names.values() if n.startswith("Deep") and n in RS.SRC]
                 + [(f"Pooled ridge, {s}", "Pooled ridge, clin") for s in ["clin_rep", "clin_rep_expr", "clin_rep_alt", "full"]
                    if f"Pooled ridge, {s}" in RS.SRC]
                 + [("Pooled ridge, full", "Pooled ridge, clin_rep")] * ("Pooled ridge, full" in RS.SRC and "Pooled ridge, clin_rep" in RS.SRC)
                 + [(ref, f"Pooled GBM {g}") for g in ["xgb_33"] if f"Pooled GBM {g}" in RS.SRC])
    data = {c: RS.load(c) for c in COH}
    if sfx:   # other outer-fold seed: the test folds are those stored in the fold files of this run
        for c in COH:
            t, e, _ = data[c]
            fl = [np.array(json.load(open(abl / "T3" / f"fold{f}.json"))["variants"]["P1"][c]["test_idx"]) for f in range(5)]
            data[c] = (t, e, fl)
    for tag, pairs in [("ablations33", pairs_abl), ("modalities", pairs_mod)]:
        rows, rng = [], np.random.default_rng(0)
        for x, y in pairs:
            for n in (x, y):
                for c in COH:
                    RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
            obs, bt, per = RS.compare(x, y, data, rng)
            for j, met in enumerate(["Harrell C", "Uno C (60 mo)", "AUC 36 mo", "AUC 60 mo"]):
                bj = bt[:, j][~np.isnan(bt[:, j])]
                lo95, hi95 = np.percentile(bj, [2.5, 97.5]); lo90, hi90 = np.percentile(bj, [5, 95])
                verdict = "superior" if lo95 > 0 else "inferior" if hi95 < 0 else \
                    "equivalent" if (lo90 > -RS.DELTA and hi90 < RS.DELTA) else "inconclusive"
                rows.append(dict(A=x, B=y, metric=met, diff=obs[j], lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90,
                                 p_two_sided=float(min(1, 2 * min((bj <= 0).mean(), (bj >= 0).mean()))), verdict=verdict,
                                 cohorts_A_ge_B=int(sum(per[c][j] >= 0 for c in COH))))
            print(x, "vs", y, f"{rows[-4]['diff']:+.4f} {rows[-4]['verdict']}", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(R / "report" / f"review2_{tag}{sfx}.csv", index=False)

    # LaTeX rows: per-cohort mean C + mean, and the difference vs the final model with its verdict
    lines = []
    for n in [ref] + list(names.values()) + [k for k in RS.SRC if k.startswith("Pooled ridge, ") or k.startswith("Pooled mlp, ") or k.startswith("Pooled GBM")]:
        if n not in RS.SRC:
            continue
        cs = [json.load(open(RS.SRC[n](c))).get("mean", np.nan) for c in COH]
        lines.append(n + " & " + " & ".join(f"{x:.3f}" for x in cs) + f" & {np.mean(cs):.3f}\\\\")
    (R / "report" / f"review2_tables{sfx}.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
