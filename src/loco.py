"""
12 - Cross-cancer transferability: leave-one-cancer-out (LOCO) zero-shot evaluation.

For each target cancer T in {BRCA, UCEC, CESC, OV}:
  * SE-BioPath (joint, linear clinical encoder) is trained on ALL patients of the three OTHER cancers,
    with the configuration fixed in advance (most frequent inner-CV choice of the joint CV, median epochs), 5 seeds ;
  * it is applied ZERO-SHOT to every patient of T: no T patient, label or hyper-parameter is used.
    Omics and clinical numerics of T are standardised within T (label-free) ; the unseen cohort token and
    T-specific histology levels map to the 'rare' level ; clinical variables never seen in training are dropped.
  * comparators on the SAME 5 outer test folds of T:
      - within-cancer: SE-BioPath joint (linear clinical) nested CV, T included in training (results/JOINT_linclin) ;
      - zero-shot CoxPH(age, stage) trained the same way on the other three cancers ;
      - within-cancer CoxPH age+stage+grade (results/<T>).
Statistics: fold-wise mean C (comparable to all CV numbers), Nadeau-Bengio test and within-fold bootstrap of the
difference zero-shot - within.
Output: results/LOCO/loco.json, results/report/fig_loco.png
"""
import json
import pickle
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lifelines.utils import concordance_index
from sksurv.linear_model import CoxPHSurvivalAnalysis

from analyze import boot_diff, nadeau_bengio, split
from joint_cv import BASE, COHORTS, NUM, JointFeaturizer, cat
from train_utils import predict, train_model

SEEDS = [42, 123, 456, 789, 2024]
OUT = Path("../results/LOCO"); OUT.mkdir(parents=True, exist_ok=True)
PAL = ["#2a78d6", "#8c8c8c", "#c8c8c8"]


def fixed_cfg():
    folds = json.load(open("../results/JOINT_linclin/BRCA.json"))["folds"]
    keys = [json.dumps(f["cfg"], sort_keys=True) for f in folds]
    best = Counter(keys).most_common(1)[0][0]
    return json.loads(best), int(np.median([f["n_epochs"] for f, k in zip(folds, keys) if k == best]))


def target_stats(jf, d, train_num_vars):
    """Label-free within-cohort statistics for the target ; numerics restricted to variables seen in training."""
    st = jf.external_stats(d, "BRCA")
    cl = d["clin"]; num = {}
    for v in NUM:
        if v in train_num_vars and v in cl and cl[v].notna().mean() > 0.6:
            med = cl[v].median(); f = cl[v].fillna(med)
            num[v] = (med, f.mean(), f.std() or 1.0)
    st["num"] = num
    return st


def fold_mean_c(c, risk):
    s = split(c); t, e = np.array(s["time"]), np.array(s["event"])
    return [concordance_index(t[te], -np.asarray(risk)[te], e[te]) for te in map(np.array, s["folds"])]


def main():
    data = {c: pickle.load(open(f"../data/processed/{c}.pkl", "rb")) for c in COHORTS}
    cfg0, n_ep = fixed_cfg()
    cfg = {**BASE, **cfg0, "clin_encoder": "linear", "fusion": "se"}
    print(f"fixed config: {cfg['expr_mode']}-d{cfg['d']}, {n_ep} epochs, {len(SEEDS)} seeds", flush=True)
    res = {}
    for T in COHORTS:
        src = {c: data[c] for c in COHORTS if c != T}
        jf = JointFeaturizer(src, external=[data[T]], inst_cols=["log_TMB", "MSI_MANTIS", "MSI_SENSOR", "ANEUPLOIDY", "FGA"])
        tr = {c: np.arange(len(d["patients"])) for c, d in src.items()}
        jf.fit(tr); meta = jf.meta()
        Dtr = cat([jf.transform(c, tr[c]) for c in src])
        seen = set(v for c in src for v in jf.stats[c]["num"])
        Dt = jf.transform(T, np.arange(len(data[T]["patients"])), dext=data[T], stats=target_stats(jf, data[T], seen))
        rs = []
        for s in SEEDS:
            m, _, _ = train_model("sebiopath", cfg, meta, Dtr, None, seed=s, max_epochs=n_ep)
            r = predict(m, Dt, cfg=cfg); rs.append((r - r.mean()) / (r.std() + 1e-8))
        r_zs = np.mean(rs, 0)
        # zero-shot clinical Cox (age, stage), trained on the three source cancers
        j = [NUM.index("age"), NUM.index("stage")]
        y = np.array(list(zip(Dtr["event"].astype(bool), Dtr["time"])), dtype=[("e", bool), ("t", float)])
        cox = CoxPHSurvivalAnalysis(alpha=1.0).fit(Dtr["num"][:, j], y)
        r_cox = cox.predict(Dt["num"][:, j])
        within = json.load(open(f"../results/JOINT_linclin/{T}.json"))
        within_cox = json.load(open(f"../results/{T}/CoxPH_age+stage+grade.json"))
        c_zs, c_cox = fold_mean_c(T, r_zs), fold_mean_c(T, r_cox)
        c_w = [f["cindex"] for f in within["folds"]]
        n = len(r_zs); dmean, p = nadeau_bengio(np.array(c_zs) - np.array(c_w), n * 0.8, n * 0.2)
        lo, hi = boot_diff(T, r_zs, within["oof_risk"], B=500)
        res[T] = dict(train_on=[c for c in COHORTS if c != T], n=n,
                      zero_shot=dict(mean=float(np.mean(c_zs)), sd=float(np.std(c_zs, ddof=1)), folds=c_zs,
                                     single_seed=[float(np.mean(fold_mean_c(T, x))) for x in rs]),
                      zero_shot_cox_age_stage=dict(mean=float(np.mean(c_cox)), sd=float(np.std(c_cox, ddof=1))),
                      within_joint_linear=dict(mean=within["mean"], sd=within["std"]),
                      within_cox_age_stage_grade=dict(mean=within_cox["mean"], sd=within_cox["std"]),
                      diff_zero_shot_minus_within=dict(delta=float(dmean), p_nb=p, ci=[float(lo), float(hi)]),
                      retention=float((np.mean(c_zs) - 0.5) / (within["mean"] - 0.5)))
        r = res[T]
        print(f"[{T}] zero-shot {r['zero_shot']['mean']:.3f}±{r['zero_shot']['sd']:.3f} | zero-shot Cox {r['zero_shot_cox_age_stage']['mean']:.3f} | "
              f"within joint {r['within_joint_linear']['mean']:.3f} | within Cox {r['within_cox_age_stage_grade']['mean']:.3f} | "
              f"Δ={dmean:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.2f} | retention {r['retention']:.0%}", flush=True)
    json.dump(res, open(OUT / "loco.json", "w"), indent=1)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = [("zero_shot", "SE-BioPath zero-shot (trained on the 3 other cancers)", PAL[0]),
            ("within_joint_linear", "SE-BioPath, target cancer in training", PAL[1]),
            ("zero_shot_cox_age_stage", "CoxPH age+stage zero-shot", PAL[2])]
    w = 0.26
    for k, (key, lab, col) in enumerate(bars):
        xs = np.arange(len(COHORTS)) + (k - 1) * w
        mu = [res[c][key]["mean"] for c in COHORTS]; sd = [res[c][key]["sd"] for c in COHORTS]
        ax.bar(xs, np.array(mu) - 0.5, w * 0.9, bottom=0.5, color=col, label=lab, yerr=sd,
               error_kw=dict(lw=0.8, ecolor="#555555", capsize=1.5))
        for x_, m_ in zip(xs, mu):
            ax.text(x_, 0.505, f"{m_:.2f}", ha="center", va="bottom", fontsize=6.5, color="white" if k < 2 else "#333333", rotation=90)
    ax.axhline(0.5, color="#8c8c8c", lw=0.8)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels([f"target: {c}" for c in COHORTS])
    ax.set_ylabel("C-index (same 5 test folds)"); ax.set_ylim(0.45, 0.9)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=7, ncol=1, loc="upper right")
    ax.set_title("Leave-one-cancer-out transfer", fontsize=9)
    fig.savefig("../results/report/fig_loco.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
