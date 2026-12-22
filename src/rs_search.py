"""Sensitivity analysis of the tuning budget of SE-BioPath (final model T3, OS, outer-fold seed 2024).

The published grid has two configurations. Here the inner cross-validation chooses among those two plus eight
configurations drawn at random (seed 0) from a wider space; everything else is unchanged (same outer folds, inner
splits, three training seeds, fine-tuning path, epoch selection). Output: ../results/TXT33_RS/T3/fold{f}.json,
same format as TXT33/T3 (inner_scores holds the inner C of the ten configurations, in GRID order)."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
import txt33 as T

rng = np.random.default_rng(0)
RANDOM = []
for _ in range(8):
    RANDOM.append(dict(expr_mode="pca", d=int(rng.choice([16, 32, 64, 128])), n_layers=int(rng.choice([1, 2, 3])),
                       dropout=round(float(rng.uniform(0.1, 0.5)), 2), input_dropout=round(float(rng.uniform(0.0, 0.3)), 2),
                       wd=float(10 ** rng.uniform(-4, -1)), lr=float(10 ** rng.uniform(-4, np.log10(3e-3))),
                       batch_size=int(rng.choice([128, 256, 512])), rank_weight=float(rng.choice([0.0, 0.5, 1.0]))))
GRID = list(P.GRID) + RANDOM
OUT = Path("../results/TXT33_RS/T3")


def main():
    folds_to_run = [int(x) for x in sys.argv[1:]] or [0, 1, 2, 3, 4]
    P.GRID[:] = GRID
    data = P.load("os")
    joint_cv.COHORTS = P.ALL
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=P.OUTER_SEED)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in P.TARGETS}
    jf = T.TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    jf.set_text(*T.SPEC["T3"], no_clin=False, no_report=False, r1x=False)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(GRID, open(OUT.parent / "grid.json", "w"), indent=1)
    for f in folds_to_run:
        p = OUT / f"fold{f}.json"
        if p.exists():
            continue
        o = P.run_fold(f, data, folds, jf)
        json.dump(o, open(p, "w"))
        k = [s for s, _ in o["inner_scores"]]
        print(f"fold {f} ({o['seconds']}s) chosen cfg {int(np.argmax(k))} inner {o['inner_best']:.4f} "
              + " ".join(f"{c}={o['variants']['P1'][c]['cindex']:.3f}" for c in P.TARGETS), flush=True)


if __name__ == "__main__":
    main()
