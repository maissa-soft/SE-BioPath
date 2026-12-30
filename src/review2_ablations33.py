"""
Revision 2 -- M1 and M2 (deep model): ablations of the FINAL pooled model (33 types, 4 modalities, T3 inputs).

Every variant uses exactly the pipeline of the final model (txt33.py / pretrain33.run_fold): same outer folds,
same inner splits, same 2-configuration grid, same epoch selection, 3 seeds, cohort adapters, R1 + R2 report.
Only the component named below changes.

  M1 (architecture)                         M2 (modalities, deep model)
  A_noSE   : SE gate removed (concatenation)   M_clin     : clinical only (no report, no omics)
  A_norank : Cox loss only (lambda = 0)        M_clinrep  : clinical + report
  A_mlp    : Transformer -> per-token MLP      M_clinrep_expr : clinical + report + expression
  A_flat   : one token per omics modality      M_clinrep_alt  : clinical + report + alterations
  A_rand   : random gene sets, same sizes      (full model = T3, already in results/TXT33/T3)

PROTOCOL (to avoid test-fold selection, see the revision notes):
  * the ablations only *report* the effect of removing a component; nothing is selected on these test folds.
  * confirmatory run: repeat with a NEW outer-fold seed that was never looked at, e.g. --fold-seed 31,
    for T3, T0 and every ablation; report seed 31 as the confirmatory split and seed 2024 as exploratory.

Usage (from src/):
  python review2_ablations33.py --variants A_noSE A_norank A_mlp A_flat A_rand
  python review2_ablations33.py --variants M_clin M_clinrep M_clinrep_expr M_clinrep_alt
  python review2_ablations33.py --variants T3 T0 A_noSE ... --fold-seed 31      # confirmatory split
  python review2_ablations33.py --smoke --variants A_noSE                        # 2-epoch check, 1 config, 1 seed
Output: ../results/REV2_ABL33[_seed<k>]/<variant>/fold{f}.json  (same format as TXT33; key 'P1' = no fine-tuning)
Cost: about 1 h 30 per variant on 2 CPU cores (about 10 min on one GPU).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
from txt33 import SPEC, TextJF

ABL = {   # variant -> (report spec key, cfg overrides, meta transform, no_report)
    "T3": ("T3", {}, None, False),
    "T0": ("T0", {}, None, True),
    "A_noSE": ("T3", dict(fusion="concat"), None, False),
    "A_norank": ("T3", dict(rank_weight=0.0), None, False),
    "A_mlp": ("T3", dict(mixing=False), None, False),
    "A_flat": ("T3", {}, "flat", False),
    "A_rand": ("T3", {}, "random", False),
    "M_clin": ("T0", dict(modalities=("clin",)), None, True),
    "M_clinrep": ("T3", dict(modalities=("clin",)), None, False),
    "M_clinrep_expr": ("T3", dict(modalities=("expr", "clin")), None, False),
    "M_clinrep_alt": ("T3", dict(modalities=("alt", "clin")), None, False),
    # enriched clinical block (build_clinx.py), added to the clinical/report encoder input
    "X_clinx": ("T3", {}, "clinx", False),
    "X_clinx_noalt": ("T3", dict(modalities=("expr", "clin")), "clinx", False),
}


class AblJF(TextJF):
    """TextJF whose meta() can collapse the pathway tokens (flat) or randomise the gene sets (random)."""
    how = None
    rng_seed = 0

    CX = None   # enriched clinical variables: dict cohort -> DataFrame (patients x variables)

    def fit(self, tr):
        super().fit(tr)
        if self.CX is not None:
            self.cx_cols = [(c, v) for c in P.TARGETS for v in self.CX[c].columns]
            self.cx_stats = {}
            for c in P.TARGETS:
                V = self.CX[c].reindex([self.data[c]["patients"][i] for i in tr[c]])
                self.cx_stats[c] = (V.mean(), V.std().replace(0, 1).fillna(1))
        return self

    def transform(self, c, idx, dext=None, stats=None):
        D = super().transform(c, idx, dext=dext, stats=stats)
        if self.CX is not None:
            k = len(self.cx_cols); X = np.zeros((len(idx), 2 * k), np.float32)
            if c in self.CX:
                V = self.CX[c].reindex([self.data[c]["patients"][i] for i in idx]); mu, sd = self.cx_stats[c]
                for j, (cc, v) in enumerate(self.cx_cols):
                    if cc != c: continue
                    x = ((V[v] - mu[v]) / sd[v]).values.astype(float); miss = np.isnan(x)
                    X[:, j] = np.clip(np.where(miss, 0.0, x), -6, 6); X[:, k + j] = miss
            n_rep = self.rf_width()
            D["onehot"] = np.concatenate([D["onehot"][:, :-n_rep], X, D["onehot"][:, -n_rep:]], 1)   # report stays last
        return D

    def rf_width(self):
        from text_feats import R1_NAMES
        n_r1 = len(R1_NAMES)
        if getattr(self, "r1x", False):
            from text_feats_ext import R1X_NAMES
            n_r1 += len(R1X_NAMES)
        return 1 + (2 * n_r1 if self.use[0] else 0) + (self.rf.n_svd if self.use[1] else 0) + (self.rf.n_lm if self.use[2] else 0)

    def meta(self):
        m = super().meta()
        if self.CX is not None:
            m["n_onehot"] += 2 * len(self.cx_cols)
        if self.how == "flat":
            m["expr_sets"] = [np.arange(m["n_expr"])]
            m["pc_sets"] = [np.arange(m["n_pc_total"])]
            m["alt_sets"] = [np.arange(m["n_alt"])]
        elif self.how == "random":
            # expression sets are randomised in the featurizer (expr_idx, see main); alterations: random columns.
            rng = np.random.default_rng(2000 + self.rng_seed)          # as joint_ext.py (V2rand)
            m["alt_sets"] = [np.sort(rng.choice(m["n_alt"], len(s), replace=False)) for s in m["alt_sets"]]
        return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, choices=list(ABL))
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path("../results/REV2_ABL33" + ("" if a.fold_seed == P.OUTER_SEED else f"_seed{a.fold_seed}"))
    if a.smoke:
        out = Path("../results/REV2_ABL33_smoke")
        P.GRID[:] = P.GRID[:1]; P.SEEDS[:] = P.SEEDS[:1]; P.MAX_EPOCHS = 2
    data = P.load("os")
    joint_cv.COHORTS = P.ALL
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=a.fold_seed)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in P.TARGETS}
    base0 = dict(P.BASE)
    for v in a.variants:
        spec, over, how, norep = ABL[v]
        jf = AblJF({c: data[c] for c in P.TARGETS})
        P.trim(data, jf.expr_genes, set(g for s in data["BRCA"]["sanchez_vega"].values() for g in s)); jf.data = data
        if how == "random":      # expression gene sets of identical sizes, random common genes (as joint_ext.py V2rand)
            rng = np.random.default_rng(1000)
            jf.expr_idx = {k: np.sort(rng.choice(len(jf.expr_genes), len(x), replace=False)) for k, x in jf.expr_idx.items()}
        jf.set_text(*SPEC[spec], no_report=norep)
        jf.how = how
        if how == "clinx":
            import pandas as pd
            jf.CX = pd.read_pickle("../data/processed/clinx.pkl")
        P.BASE.clear(); P.BASE.update({**base0, **over})
        d = out / v; d.mkdir(parents=True, exist_ok=True)
        for f in a.folds:
            p = d / f"fold{f}.json"
            if p.exists():
                continue
            jf.rng_seed = f
            o = P.run_fold(f, data, folds, jf)
            o["ablation"] = dict(variant=v, overrides={k: list(x) if isinstance(x, tuple) else x for k, x in over.items()},
                                 meta_transform=how, no_report=norep, fold_seed=a.fold_seed)
            o["cfg"] = {k: (list(x) if isinstance(x, tuple) else x) for k, x in o["cfg"].items()}
            json.dump(o, open(p, "w"))
            print(f"{v} fold {f} ({o['seconds']}s, inner {o['inner_best']:.4f}) mean C="
                  f"{np.mean([o['variants']['P1'][c]['cindex'] for c in P.TARGETS]):.4f}", flush=True)
    P.BASE.clear(); P.BASE.update(base0)


if __name__ == "__main__":
    main()
