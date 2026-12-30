"""
09 - Is the interpretability faithful? (reviewer, section 3.6 / 5)

For every saved per-cohort SE-BioPath model (5 folds x 3 seeds), on the held-out fold:
  (a) DELETION test : mask (set to the training mean, i.e. 0 after z-scoring) the inputs of the k expression
      tokens with the highest per-patient pooling attention vs k random tokens ; report mean |Δrisk|
      (in units of the training risk SD) and the test C-index after masking.
  (b) GATE validity : replace one modality slice of u by its training mean ; correlate the per-patient
      |Δrisk| with the per-patient SE energy share of that modality (Spearman).
  (c) STABILITY     : Spearman correlation between seeds of the cohort-level mean expression attention.
Output: results/report/faithfulness.csv, fig_faithfulness.png
"""
import json
import pickle
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from features import FoldFeaturizer
from models import SEBioPath
from run_cv import fold_data
from train_utils import cindex, prep, prep_eval, to_tensors

COHORTS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
KS = [1, 3, 5, 10]
PAL = ["#2a78d6", "#eb6834"]
OUT = Path("../results/report")


@torch.no_grad()
def fwd(model, T, slice_override=None):
    zs, alphas = [], {}
    for m in model.modalities:
        z, a = model.enc[m](T["num"], T["cat"]) if m == "clin" else model.enc[m](T[m])
        zs.append(model.proj[m](z)); alphas[m] = a
    u = torch.cat(zs, 1)
    if slice_override is not None:
        j, val = slice_override
        u = u.clone(); u[:, j * model.F:(j + 1) * model.F] = val
    g = torch.sigmoid(model.se(u)) if model.fusion in ("se", "clin_skip") else torch.ones_like(u)
    ua = (u * g).abs().view(u.size(0), len(model.modalities), model.F).sum(-1)
    return model.head(u * g).squeeze(-1).numpy(), alphas, u, (100 * ua / ua.sum(1, keepdim=True)).numpy()


def main():
    rows, stab = [], []
    for c in COHORTS:
        mdir = Path(f"../results/{c}/models")
        if not mdir.exists():
            continue
        d = pickle.load(open(f"../data/processed/{c}.pkl", "rb"))
        ev = d["labels"]["os_event"].values
        folds = list(StratifiedKFold(5, shuffle=True, random_state=2024).split(ev, ev))
        seed_att = {}
        for f, (tr, te) in enumerate(folds):
            fz = FoldFeaturizer(d).fit(tr)
            Dtr0, Dte0 = fold_data(fz, tr), fold_data(fz, te)
            for p in sorted(mdir.glob(f"fold{f}_seed*.pt")):
                ck = torch.load(p, weights_only=False)
                cfg, meta = ck["cfg"], ck["meta"]
                meta_p, _ = prep(meta, Dtr0, cfg)
                model = SEBioPath(meta_p, **cfg); model.load_state_dict(ck["state"]); model.eval()
                Ttr, Tte = to_tensors(prep_eval(cfg, Dtr0)), to_tensors(prep_eval(cfg, Dte0))
                rtr, _, utr, _ = fwd(model, Ttr)
                sd = rtr.std() + 1e-8
                r0, al, u, energy = fwd(model, Tte)
                c0 = cindex(Dte0["time"], Dte0["event"], r0)
                A = al["expr"].numpy()                                    # (n, K) pooling attention
                seed = p.stem.split("seed")[1]
                seed_att.setdefault(seed, []).append(A)
                sets = meta_p["expr_sets"]
                rng = np.random.default_rng(f)
                for k in KS:
                    for mode in ("top-attention", "random"):
                        X = Tte["expr"].clone()
                        for i in range(X.size(0)):
                            toks = np.argsort(-A[i])[:k] if mode == "top-attention" else rng.choice(len(sets), k, replace=False)
                            cols = np.unique(np.concatenate([sets[t] for t in toks]))
                            X[i, cols] = 0.0
                        r1, *_ = fwd(model, {**Tte, "expr": X})
                        rows.append(dict(cohort=c, fold=f, seed=seed, test="deletion", k=k, mode=mode,
                                         mean_abs_drisk=float(np.mean(np.abs(r1 - r0)) / sd),
                                         cindex_after=cindex(Dte0["time"], Dte0["event"], r1), cindex_before=c0))
                for j, m in enumerate(model.modalities):
                    mean_slice = utr[:, j * model.F:(j + 1) * model.F].mean(0)
                    r1, *_ = fwd(model, Tte, (j, mean_slice))
                    dr = np.abs(r1 - r0) / sd
                    rho, pv = stats.spearmanr(energy[:, j], dr)
                    rows.append(dict(cohort=c, fold=f, seed=seed, test="gate_vs_modality_ablation", modality=m,
                                     spearman=rho, p=pv, mean_abs_drisk=float(dr.mean()),
                                     cindex_after=cindex(Dte0["time"], Dte0["event"], r1), cindex_before=c0))
        means = {s: np.concatenate(v).mean(0) for s, v in seed_att.items()}
        for a, b in combinations(sorted(means), 2):
            stab.append(dict(cohort=c, seed_a=a, seed_b=b, spearman=stats.spearmanr(means[a], means[b])[0]))
        print(c, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "faithfulness.csv", index=False)
    st = pd.DataFrame(stab); st.to_csv(OUT / "attention_stability.csv", index=False)
    dl = df[df.test == "deletion"].groupby(["cohort", "mode", "k"])[["mean_abs_drisk", "cindex_after", "cindex_before"]].mean().reset_index()
    print(dl.to_string())
    print(df[df.test != "deletion"].groupby(["cohort", "modality"])[["spearman", "mean_abs_drisk", "cindex_after", "cindex_before"]].mean().to_string())
    print(st.groupby("cohort").spearman.agg(["mean", "min"]).to_string())
    fig, axs = plt.subplots(3, 4, figsize=(12, 7.6), sharey=True)
    for ax, c in zip(axs.flat, COHORTS):
        for col, mode in zip(PAL, ["top-attention", "random"]):
            s = dl[(dl.cohort == c) & (dl["mode"] == mode)]
            ax.plot(s.k, s.mean_abs_drisk, marker="o", ms=4, lw=2, color=col, label=f"mask {mode} tokens")
        ax.set_title(c); ax.set_xlabel("k masked expression tokens"); ax.set_xticks(KS)
    for a_ in axs[:, 0]: a_.set_ylabel("mean |Δ risk| (train SD)")
    axs[0, 0].legend(frameon=False, fontsize=7); fig.tight_layout()
    fig.savefig(OUT / "fig_faithfulness.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
