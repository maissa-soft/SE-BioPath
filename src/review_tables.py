"""LaTeX tables for the revision: pooled baselines (per cohort) and equivalence tests (TOST)."""
import os
import json
from pathlib import Path
import numpy as np, pandas as pd

R = Path("../results"); OUT = Path(os.environ.get("ARTICLE_DIR", "../article")) / "tab_review.tex"
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
import review_stats as S


def row(name, src):
    v = []
    for c in C:
        p = src(c)
        if not p.exists():
            return None
        tt, e, folds = S.load(c); r = np.array(json.load(open(p))["oof_risk"], float)
        from lifelines.utils import concordance_index
        v.append(float(np.mean([concordance_index(tt[f], -r[f], e[f]) for f in folds])))
    return name, v


def pooled_table():
    rows = [("Per-cohort CoxNet (no report)", S.SRC["CoxNet multimodal"]),
            ("Per-cohort CoxNet + report", S.SRC["CoxNet multimodal + R1 + R2"]),
            ("Pooled ridge Cox, 12 types, no report", S.SRC["Pooled ridge 12 no report"]),
            ("Pooled ridge Cox, 12 types", S.SRC["Pooled ridge 12"]),
            ("Pooled ridge Cox, 33 types, no report", S.SRC["Pooled ridge 33 no report"]),
            ("Pooled ridge Cox, 33 types", S.SRC["Pooled ridge 33"]),
            ("Pooled MLP (DeepSurv), 33 types, no report", S.SRC["Pooled mlp 33 no report"]),
            ("Pooled MLP (DeepSurv), 12 types", S.SRC["Pooled mlp 12"]),
            ("Pooled MLP (DeepSurv), 33 types", S.SRC["Pooled mlp 33"]),
            ("SE-BioPath, 33 types, no report", S.SRC["T0 no report"]),
            ("\\textbf{SE-BioPath, 33 types (final)}", S.SRC["T3 (final)"])]
    data = [r for r in (row(n, s) for n, s in rows) if r]
    M = np.array([v for _, v in data]); best = M.max(0)
    L = []
    for n, v in data:
        cells = [("\\textbf{%.3f}" % x if abs(x - b) < 5e-4 else "%.3f" % x) for x, b in zip(v, best)]
        L.append(f"{n} & " + " & ".join(cells) + f" & {np.mean(v):.3f}\\\\")
    return "\n".join(L)


NAMES = {"T3 (final)": "Final", "T0 no report": "no report", "T1 R1": "R1 only", "T2 R2": "R2 only", "T4 R1+LM": "R1 + PubMedBERT",
         "T5 R1+R2+LM": "R1 + R2 + PubMedBERT", "T6 R1+R1x+R2": "R1 + R1x + R2", "T3N no clinical": "Final w/o clinical",
         "Joint 12 types (V2)": "12 types (V2)", "Joint 12, no conditioning (V0)": "12 types, no adapter (V0)",
         "Joint 12, cohort embedding (V1)": "12 types, clinical conditioning (V1)", "Joint 12, V3": "12 types, V3",
         "Joint 12, random pathways": "12 types, random gene sets", "Joint 33, fine-tuned (P2)": "33 types, fine-tuned (P2)",
         "CoxNet multimodal": "CoxNet", "CoxPH clinical + R1": "ridge clinical Cox + R1", "CoxNet multimodal + R1 + R2": "CoxNet + R1 + R2",
         "Per-cohort SE-BioPath": "per-cohort model", "Per-cohort w/o SE gate": "per-cohort, w/o SE gate",
         "Per-cohort w/o rank loss": "per-cohort, w/o rank loss", "Per-cohort random pathways": "per-cohort, random gene sets",
         "Per-cohort single token": "per-cohort, single token", "Per-cohort MLP instead of Transformer": "per-cohort, MLP mixing",
         "Per-cohort + clinical skip": "per-cohort, + clinical skip", "T3 strict filter": "Final, strict report filter"}


def nm(x):
    if x in NAMES: return NAMES[x]
    x = x.replace("Pooled ridge", "pooled ridge").replace("Pooled mlp", "pooled MLP").replace(" no report", ", no report")
    return x.replace("r1_nonoverlap_r2", "R1 non-overlap + R2").replace("r1_nonoverlap", "R1 non-overlap").replace(" r1", " R1").replace(" r2", " R2").replace(" strict", ", strict filter")


def tost_table():
    fr = []
    for s in ["main", "ablations", "pooled", "subsets", "samefold", "fix"]:
        p = R / "report" / f"review_{s}.csv"
        if p.exists():
            fr.append(pd.read_csv(p))
    d = pd.concat(fr).drop_duplicates(["A", "B", "metric"], keep="last"); d = d[d.metric.isin(["Harrell C", "Uno C (60 mo)", "AUC 36 mo"])]
    piv = {}
    for _, r in d.iterrows():
        piv.setdefault((r.A, r.B), {})[r.metric] = r
    L = []
    for (a, b), m in piv.items():
        if "MCAT" in b or "SurvPath" in b:
            continue
        h, u, au = m["Harrell C"], m.get("Uno C (60 mo)"), m.get("AUC 36 mo")
        L.append(f"{nm(a)} vs {nm(b)} & {h['diff']:+.3f} & [{h.lo90:+.3f}; {h.hi90:+.3f}] & {h.verdict} & "
                 + (f"{u['diff']:+.3f} ({u.verdict[:5]}.)" if u is not None else "--") + " & "
                 + (f"{au['diff']:+.3f} ({au.verdict[:5]}.)" if au is not None else "--") + "\\\\")
    return "\n".join(L)


if __name__ == "__main__":
    s = "% pooled\n" + pooled_table() + "\n% tost\n" + tost_table() + "\n"
    OUT.write_text(s); print(s)
