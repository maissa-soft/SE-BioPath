"""
26 - Pre-registered pathology-report study (claude/protocole_rapports_anapath.md).
T1 = P1 + R1 (structured), T2 = P1 + R2 (TF-IDF/SVD), T3 = P1 + R1 + R2; same folds and inner splits as P1/V2.
Report features are appended to the input of the linear clinical encoder. Baselines (T3 run only):
Cox clinical +/- R1, CoxNet +/- R1+R2.
Usage: python txt33.py --variants T3 T1 T2      python txt33.py --summarise
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import joint_cv
import pretrain33 as P
from joint_cv import JointFeaturizer, cat
from missing33 import fit_select, surv_y
from text_feats import R1_NAMES, ReportFeaturizer

OUT = Path("../results/TXT33")
SPEC = {"T1": (True, False, False), "T2": (False, True, False), "T3": (True, True, False),
        "T4": (True, False, True), "T5": (True, True, True),       # (R1, R2, LM)
        "T3N": (True, True, False)}   # T3 without clinical variables (omics + report only), like-for-like with SurvPath/MCAT
NO_CLIN = {"T3N"}
SPEC["T0"] = (False, False, False)        # same pipeline without any report feature (report columns set to 0)
NO_REPORT = {"T0"}
SPEC["T6"] = (True, True, False)          # R1 + finer cancer-specific report fields (R1x) + R2
SPEC["T7"] = (True, False, False)         # R1 + R1x only
R1X = {"T6", "T7"}


class TextJF(JointFeaturizer):
    def set_text(self, use_r1, use_r2, use_lm=False, no_clin=False, no_report=False, r1x=False):
        self.use, self.no_clin, self.no_report, self.r1x = (use_r1, use_r2, use_lm), no_clin, no_report, r1x; return self

    def fit(self, tr):
        super().fit(tr)
        pids = [self.data[c]["patients"][i] for c, idx in tr.items() for i in idx]
        self.rf = ReportFeaturizer(use_r1=self.use[0], use_r2=self.use[1], use_lm=self.use[2], use_r1x=getattr(self, "r1x", False)).fit(pids)
        return self

    def transform(self, c, idx, dext=None, stats=None):
        D = super().transform(c, idx, dext=dext, stats=stats)
        if getattr(self, "no_clin", False):          # clinical columns set to a constant -> carry no information
            D["onehot"] = np.zeros_like(D["onehot"]); D["num"] = np.zeros_like(D["num"]); D["cat"] = np.zeros_like(D["cat"])
        T = self.rf.transform([self.data[c]["patients"][i] for i in idx])
        if getattr(self, "no_report", False):
            T = np.zeros_like(T)
        D["onehot"] = np.concatenate([D["onehot"], T], 1)
        return D

    def meta(self):
        m = super().meta()
        n_r1 = len(R1_NAMES)
        if getattr(self, "r1x", False):
            from text_feats_ext import R1X_NAMES
            n_r1 += len(R1X_NAMES)
        m["n_onehot"] += 1 + (2 * n_r1 if self.use[0] else 0) + (self.rf.n_svd if self.use[1] else 0) + (self.rf.n_lm if self.use[2] else 0)
        return m


def baselines_lm(Dtr, Dte, n_lm):
    """Baselines with R1 + LM report features (last 1 + 2*|R1| + n_lm columns of onehot)."""
    n0 = Dtr["onehot"].shape[1] - 1 - 2 * len(R1_NAMES) - n_lm
    keep = Dtr["onehot"].std(0) > 0
    clin = np.where(keep[:n0])[0]; txt = n0 + np.where(keep[n0:])[0]
    top = np.argsort(-Dtr["expr"].var(0))[:1000]
    X = {"CoxPH clinical + R1 + LM": (lambda D: D["onehot"][:, np.r_[clin, txt]], "cox", 0),
         "CoxNet multimodal + R1 + LM": (lambda D: np.concatenate([D["onehot"][:, clin], D["onehot"][:, txt], D["expr"][:, top], D["alt"]], 1), "net", len(clin))}
    out, y = {}, surv_y(Dtr)
    for k, (f, kind, n_pen0) in X.items():
        m, _ = fit_select(f(Dtr), y, kind, n_pen0)
        out[k] = (m.predict(f(Dte)) if m is not None else np.zeros(len(Dte["time"]))).tolist()
    return out


def baselines(Dtr, Dte, n_r1=None):
    n_r1 = len(R1_NAMES) if n_r1 is None else n_r1
    n0 = Dtr["onehot"].shape[1] - 1 - 2 * n_r1 - 64
    keep = Dtr["onehot"].std(0) > 0
    clin = np.where(keep[:n0])[0]; r1 = n0 + np.where(keep[n0:n0 + 1 + 2 * n_r1])[0]; txt = n0 + np.where(keep[n0:])[0]   # report features are penalised like omics
    top = np.argsort(-Dtr["expr"].var(0))[:1000]
    X = {"CoxPH clinical": (lambda D: D["onehot"][:, clin], "cox", 0),
         "CoxPH clinical + R1": (lambda D: D["onehot"][:, np.r_[clin, r1]], "cox", 0),
         "CoxNet multimodal": (lambda D: np.concatenate([D["onehot"][:, clin], D["expr"][:, top], D["alt"]], 1), "net", len(clin)),
         "CoxNet multimodal + R1 + R2": (lambda D: np.concatenate([D["onehot"][:, clin], D["onehot"][:, txt], D["expr"][:, top], D["alt"]], 1), "net", len(clin))}
    out, y = {}, surv_y(Dtr)
    for k, (f, kind, n_pen0) in X.items():
        m, _ = fit_select(f(Dtr), y, kind, n_pen0)
        out[k] = (m.predict(f(Dte)) if m is not None else np.zeros(len(Dte["time"]))).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["T3", "T1", "T2"])
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"])
    ap.add_argument("--site", action="store_true", help="outer folds grouped by tissue source site (TSS code)")
    ap.add_argument("--fold-seed", type=int, default=None, help="repeated CV: other outer-fold seed -> TXT33_seed<k>")
    a = ap.parse_args()
    global OUT
    if a.endpoint != "os":
        OUT = Path(f"../results/TXT33_{a.endpoint.upper()}")
    if a.site:
        OUT = Path(str(OUT).replace("TXT33", "TXT33_SITE"))
    if os.environ.get("LEAK_STRICT") == "1":
        OUT = Path(str(OUT) + "_STRICT")
    fs = P.OUTER_SEED if a.fold_seed is None else a.fold_seed
    if fs != P.OUTER_SEED:
        OUT = Path(str(OUT) + f"_seed{fs}")
    data = P.load(a.endpoint)
    joint_cv.COHORTS = P.ALL
    folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=fs)
                     .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values)) for c in P.TARGETS}
    if a.site:   # test hospitals never seen in training for that cohort (TSS code = barcode characters 6-7)
        from sklearn.model_selection import StratifiedGroupKFold
        folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=P.OUTER_SEED)
                         .split(data[c]["labels"]["os_event"].values, data[c]["labels"]["os_event"].values,
                                [p[5:7] for p in data[c]["patients"]])) for c in P.TARGETS}
    if a.summarise:
        for v in a.variants:
            if (OUT / v / "fold4.json").exists():
                print(f"== {v}"); P.summarise(data, OUT / v)
        return
    jf = TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    if a.smoke:
        P.GRID[:] = P.GRID[:1]; P.SEEDS[:] = P.SEEDS[:1]; P.MAX_EPOCHS = 2
    for v in a.variants:
        jf.set_text(*SPEC[v], no_clin=(v in NO_CLIN), no_report=(v in NO_REPORT), r1x=(v in R1X))
        d = (OUT if not a.smoke else Path("../results/TXT33_smoke")) / v; d.mkdir(parents=True, exist_ok=True)
        for f in a.folds:
            p = d / f"fold{f}.json"
            if not p.exists():
                o = P.run_fold(f, data, folds, jf)
                json.dump(o, open(p, "w"))
                print(f"{v} fold {f} ({o['seconds']}s, inner {o['inner_best']:.4f}, d={o['cfg']['d']}, ep={o['n_epochs']}) "
                      + " ".join(f"{c}={o['variants']['P1'][c]['cindex']:.3f}" for c in P.TARGETS), flush=True)
            if v in ("T3", "T4", "T6"):         # report baselines, same fold features
                sub = {"T3": "baselines", "T4": "baselines_lm", "T6": "baselines_r1x"}[v]
                pb = OUT / sub / f"fold{f}.json"; pb.parent.mkdir(parents=True, exist_ok=True)
                if not pb.exists():
                    from text_feats_ext import R1X_NAMES
                    fn = {"T3": baselines, "T4": (lambda a, b: baselines_lm(a, b, jf.rf.n_lm)),
                          "T6": (lambda a, b: baselines(a, b, n_r1=len(R1_NAMES) + len(R1X_NAMES)))}[v]
                    tr = {c: folds[c][f][0] for c in P.TARGETS}
                    jf.fit({**tr, **{c: np.arange(len(data[c]["patients"])) for c in data if c in P.AUX}})
                    json.dump({c: dict(test_idx=folds[c][f][1].tolist(),
                                       risks=fn(jf.transform(c, tr[c]), jf.transform(c, folds[c][f][1])))
                               for c in P.TARGETS}, open(pb, "w"))
                    print(f"  baselines fold {f} done", flush=True)


if __name__ == "__main__":
    main()
