"""Single results registry for the article.

Step 1 (build): collects every number used in the article from the raw run outputs and the statistics files,
recomputing per-cohort Harrell C from out-of-fold risks on the reference outer folds, and writes ONE file:
    ../results/report/results_master.csv
    columns: key, cohort, value, lo95, hi95, lo90, hi90, p, ge, verdict, source, stored
    (stored = value saved by the training run, when there is one; used only for the consistency check)
Step 2 (render): reads ONLY results_master.csv and writes
    ../../w/tex/generated/tab_*.tex   (body of every results table of the article)
    ../../w/tex/generated/numbers.tex (one LaTeX macro per number quoted in the text)

Usage (from src/):  python results_registry.py build ; python results_registry.py render
Conventions: C = mean over outer folds, then over the 12 cohorts; Delta = with element - without element;
all intervals are 95% percentile bootstrap intervals; verdict from the 90% interval against +/-0.01 C.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

R = Path("../results")
REP = R / "report"
MASTER = REP / "results_master.csv"
TEX = Path(os.environ.get("ARTICLE_DIR", "../article")) / "generated"
COH = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]

# ------------------------------------------------------------------ per-cohort C sources (OOF risks)
PERC = {
    "os": {
        "final": "TXT33/T3/P1/{c}.json", "norep": "PRE33/P1/{c}.json", "percohort": "{c}/SE-BioPath.json",
        "ridge_norep": "POOLED/ridge_33_norep/P1/{c}.json", "ridge": "POOLED/ridge_33/P1/{c}.json",
        "mlp_norep": "POOLED/mlp_33_norep/P1/{c}.json", "mlp": "POOLED/mlp_33/P1/{c}.json",
        "agestage": "{c}/CoxPH_age+stage+grade.json", "clin": "TXT33/baselines_wide/{c}/CoxPH_clinical.json", "clin_orig": "TXT33/baselines/{c}/CoxPH_clinical.json",
        "clin_r1": "TXT33/baselines_wide/{c}/CoxPH_clinical_+_R1.json", "clin_r1_orig": "TXT33/baselines/{c}/CoxPH_clinical_+_R1.json", "coxnet": "TXT33/baselines_wide/{c}/CoxNet_multimodal.json", "coxnet_orig": "TXT33/baselines/{c}/CoxNet_multimodal.json",
        "coxnet_r1r2": "TXT33/baselines_wide/{c}/CoxNet_multimodal_+_R1_+_R2.json", "coxnet_r1r2_orig": "TXT33/baselines/{c}/CoxNet_multimodal_+_R1_+_R2.json",
        # ablations
        "T1": "TXT33/T1/P1/{c}.json", "T2": "TXT33/T2/P1/{c}.json", "T3N": "TXT33/T3N/P1/{c}.json",
        "V2": "EXT12/V2/{c}.json", "V2rand": "EXT12/V2rand/{c}.json", "V0": "EXT12/V0/{c}.json", "P2": "PRE33/P2/{c}.json",
        "A_noSE": "REV2_ABL33/A_noSE/P1/{c}.json", "A_norank": "REV2_ABL33/A_norank/P1/{c}.json",
        "A_mlp": "REV2_ABL33/A_mlp/P1/{c}.json", "A_flat": "REV2_ABL33/A_flat/P1/{c}.json",
        "gbm": "REV2_GBM/xgb_33/P1/{c}.json", "mlptuned": "REV2_POOLED_MOD/mlptuned_full/P1/{c}.json", "strict": "TXT33_STRICT/T3/P1/{c}.json",
        "mcat": "SOTA/mcat/{c}.json", "survpath": "SOTA/survpath/{c}.json",
        # modalities: deep (SE-BioPath architecture) and pooled ridge
        "M_clin": "REV2_ABL33/M_clin/P1/{c}.json", "M_clinrep": "REV2_ABL33/M_clinrep/P1/{c}.json",
        "M_clinrep_expr": "REV2_ABL33/M_clinrep_expr/P1/{c}.json", "M_clinrep_alt": "REV2_ABL33/M_clinrep_alt/P1/{c}.json",
        **{f"r_{s}": f"REV2_POOLED_MOD/ridge_{s}/P1/{{c}}.json" for s in
           ["clin", "clin_rep", "clin_expr", "clin_alt", "clin_rep_expr", "clin_rep_alt", "full", "clin_expr_alt",
            "rep_expr_alt", "rep", "expr", "alt"]},
    },
    "dss": {
        "final": "TXT33_DSS/T3/P1/{c}.json", "norep": "PRE33_DSS/P1/{c}.json",
        "ridge_norep": "POOLED_DSS/ridge_33_norep/P1/{c}.json", "ridge": "POOLED_DSS/ridge_33/P1/{c}.json",
        "mlp_norep": "POOLED_DSS/mlp_33_norep/P1/{c}.json", "mlp": "POOLED_DSS/mlp_33/P1/{c}.json",
        "agestage": "../results_DSS/{c}/CoxPH_age+stage+grade.json", "clin": "TXT33_DSS/baselines_wide/{c}/CoxPH_clinical.json", "clin_orig": "TXT33_DSS/baselines/{c}/CoxPH_clinical.json",
        "clin_r1": "TXT33_DSS/baselines_wide/{c}/CoxPH_clinical_+_R1.json", "clin_r1_orig": "TXT33_DSS/baselines/{c}/CoxPH_clinical_+_R1.json", "coxnet": "TXT33_DSS/baselines_wide/{c}/CoxNet_multimodal.json", "coxnet_orig": "TXT33_DSS/baselines/{c}/CoxNet_multimodal.json",
        "coxnet_r1r2": "TXT33_DSS/baselines_wide/{c}/CoxNet_multimodal_+_R1_+_R2.json", "coxnet_r1r2_orig": "TXT33_DSS/baselines/{c}/CoxNet_multimodal_+_R1_+_R2.json",
    },
}
INNER = {"r_clin_rep_expr": "REV2_POOLED_MOD/ridge_clin_rep_expr", "r_full": "REV2_POOLED_MOD/ridge_full",
         "final": "TXT33/T3", "M_clinrep_expr": "REV2_ABL33/M_clinrep_expr"}


def row(key, value=np.nan, cohort="", source="", **kw):
    return dict(key=key, cohort=cohort, value=value, source=source, **kw)


def labels(ep):
    out = {}
    for c in COH:
        p = R / c / "_split.json" if ep == "os" else Path("../results_DSS") / c / "_split.json"
        s = json.load(open(p))
        out[c] = (np.array(s["time"], float), np.array(s["event"], bool), [np.array(f) for f in s["folds"]])
    if ep == "dss":   # the DSS outer folds must be those of the DSS training runs
        for c in COH:
            ref = [sorted(json.load(open(R / f"TXT33_DSS/T3/fold{f}.json"))["variants"]["P1"][c]["test_idx"]) for f in range(5)]
            assert all(sorted(out[c][2][f].tolist()) == ref[f] for f in range(5)), f"DSS folds differ for {c}"
    return out


def cmean(path, lab):
    d = json.load(open(path)); r = np.array([np.nan if x is None else x for x in d["oof_risk"]], float)
    t, e, folds = lab
    if len(r) > len(t) and np.isnan(r[len(t):]).all():     # OOF files of DSS runs padded to the OS length
        r = r[:len(t)]
    assert len(r) == len(t), f"{path}: {len(r)} risks for {len(t)} patients"
    return float(np.mean([concordance_index(t[i], -r[i], e[i]) for i in folds])), d.get("mean")


def build():
    rows = []
    LAB = {"os": labels("os")}
    try:
        LAB["dss"] = labels("dss")
    except FileNotFoundError as ex:
        print("DSS labels missing (run run_cv.py --endpoint dss):", ex)
    # counts
    for ep, L in LAB.items():
        for c in COH:
            rows.append(row(f"N.{ep}", len(L[c][0]), c, f"{ep} labels")); rows.append(row(f"E.{ep}", int(L[c][1].sum()), c, f"{ep} labels"))
    # pathology-report coverage (TCGA-Reports) among the evaluated OS patients
    try:
        from text_feats import load_reports
        rep = load_reports()
        for c in COH:
            pts = json.load(open(R / c / "_split.json"))["patients"]
            rows.append(row("REPCOV", 100.0 * sum(x[:12] in rep.index for x in pts) / len(pts), c, "TCGA-Reports"))
    except FileNotFoundError:          # reports not on disk: keep the coverage stored in the previous registry
        old = pd.read_csv(MASTER)
        for _, q in old[old.key == "REPCOV"].iterrows():
            rows.append(row("REPCOV", float(q["value"]), q["cohort"], "TCGA-Reports (stored)"))
    # per-cohort C
    for ep, M in PERC.items():
        if ep not in LAB:
            continue
        for m, fmt in M.items():
            vals = []
            for c in COH:
                p = R / fmt.format(c=c)
                if not p.exists():
                    vals = None; break
                try:
                    v, st = cmean(p, LAB[ep][c])
                except AssertionError as ex:
                    print("  skipped:", ex); vals = None; break
                vals.append(v)
                rows.append(row(f"C.{ep}.{m}", v, c, str(p.relative_to(R)) if str(p).startswith(str(R)) else str(p), stored=st))
            if vals is None:
                print(f"  missing: C.{ep}.{m}"); rows = [r for r in rows if r["key"] != f"C.{ep}.{m}"]; continue
            rows.append(row(f"C.{ep}.{m}", float(np.mean(vals)), "Mean", fmt))
        # best per-cohort baseline (chosen on the test C, favours the baselines), five candidates incl. report features
        cand = ["agestage", "clin", "clin_r1", "coxnet", "coxnet_r1r2"]
        get = {(r["key"], r["cohort"]): r["value"] for r in rows}
        if all((f"C.{ep}.{m}", c) in get for m in cand for c in COH):
            bv = [max(get[(f"C.{ep}.{m}", c)] for m in cand) for c in COH]
            for c, v in zip(COH, bv):
                rows.append(row(f"C.{ep}.best", v, c, "max over " + ",".join(cand)))
            rows.append(row(f"C.{ep}.best", float(np.mean(bv)), "Mean", "max over " + ",".join(cand)))
            c9 = cand + [m + "_orig" for m in cand[1:]]
            if all((f"C.{ep}.{m}", c) in get for m in c9 for c in COH):
                b9 = [max(get[(f"C.{ep}.{m}", c)] for m in c9) for c in COH]
                for c, v in zip(COH, b9):
                    rows.append(row(f"C.{ep}.best9", v, c, "max over " + ",".join(c9)))
                rows.append(row(f"C.{ep}.best9", float(np.mean(b9)), "Mean", "max over " + ",".join(c9)))
    for rse in [R / "report" / "rs_eval.csv", R / "report" / "mlptuned_eval.csv", R / "report" / "rev17_contrasts.csv"]:
      if rse.exists():
        for _, q in pd.read_csv(rse).iterrows():
            try:
                v = float(q["value"])
            except ValueError:
                continue
            rows.append(row(q["key"], v, "", rse.name, lo95=q.get("lo95"), hi95=q.get("hi95"), lo90=q.get("lo90"),
                            hi90=q.get("hi90"), p=q.get("p"), ge=q.get("ge")))
    pw = R / "report" / "percohort_wide_summary.csv"
    if pw.exists():
        for _, q in pd.read_csv(pw).iterrows():
            rows.append(row(q["key"], float(q["value"]), "", "percohort_wide_summary.csv"))
    for m, d in INNER.items():
        rows.append(row(f"inner.{m}", float(np.mean([json.load(open(R / d / f"fold{f}.json"))["inner_best"] for f in range(5)])),
                        "", d + "/fold*.json:inner_best"))

    # paired comparisons (hierarchical bootstrap outputs); sign: with element - without element
    def cmp(key, file, A, B, neg=False, metric="Harrell C"):
        df = pd.read_csv(REP / file)
        q = df[(df["A"] == A) & (df["B"] == B)]
        if "metric" in df:
            q = q[q["metric"] == metric]
        assert len(q) == 1, (key, file, A, B, len(q))
        q = q.iloc[0]; s = -1 if neg else 1
        lo, hi = (q["lo95"], q["hi95"]) if not neg else (-q["hi95"], -q["lo95"])
        lo9, hi9 = (q.get("lo90", np.nan), q.get("hi90", np.nan)) if not neg else (-q.get("hi90", np.nan), -q.get("lo90", np.nan))
        p = q.get("p_two_sided", q.get("p", np.nan))
        ge = q.get("cohorts_A_ge_B", q.get("ge", np.nan))
        if neg and not pd.isna(ge):
            ge = np.nan    # cohorts with B >= A are not stored; not reported for negated rows
        rows.append(row(key, s * q["diff"], "", f"{file}: {A} vs {B}{' (negated)' if neg else ''}", lo95=lo, hi95=hi, lo90=lo9, hi90=hi9, p=p, ge=ge))

    pr = pd.read_csv(REP / "review2_primary.csv")
    hmap = {"H1": "H3 final vs best", "H2": "H2 report", "H3": "H1 pooling", "H4": "H4 architecture", "H5": "H5 33 vs 12"}
    for h, pre in hmap.items():
        q = pr[pr["hypothesis"].str.startswith(pre)].iloc[0]
        rows.append(row(f"D.{h}", q["diff"], "", f"review2_primary.csv: {q['hypothesis']}", lo95=q["lo95"], hi95=q["hi95"],
                        p=q["p"], ge=q["cohorts_ge"], p_holm=q["p_holm"]))
    cmp("D.abl.norep", "review_main.csv", "T3 (final)", "T0 no report")
    cmp("D.abl.R1only", "review2_extra_pairs.csv", "T1 R1", "T3 (final)", neg=True)
    cmp("D.abl.R2only", "review2_extra_pairs.csv", "T2 R2", "T3 (final)", neg=True)
    cmp("D.abl.noclin", "review2_extra_pairs.csv", "T3N no clinical", "T3 (final)", neg=True)
    cmp("D.abl.33vs12", "review_main.csv", "T0 no report", "Joint 12 types (V2)")
    for v, lab in [("noSE", "Final, w/o SE gate"), ("norank", "Final, w/o rank loss"), ("mlp", "Final, Transformer -> MLP"),
                   ("flat", "Final, one token per modality")]:
        cmp(f"D.abl.{v}", "review2_ablations33.csv", lab, "T3 (final)", neg=True)
    cmp("D.abl.adapters", "review_ablations.csv", "Joint 12 types (V2)", "Joint 12, no conditioning (V0)")
    cmp("D.abl.randgenes", "review_ablations.csv", "Joint 12, random pathways", "Joint 12 types (V2)", neg=True)
    cmp("D.abl.ridge", "review_pooled.csv", "T3 (final)", "Pooled ridge 33")
    cmp("D.abl.pmlp", "review_pooled.csv", "T3 (final)", "Pooled mlp 33")
    cmp("D.abl.ridge_report", "review_pooled.csv", "Pooled ridge 33", "Pooled ridge 33 no report")
    cmp("D.mod.deep_vs_deepnoalt", "review2_modalities.csv", "T3 (final)", "Deep, clinical + report + expression")
    pwc = pd.read_csv(REP / "percohort_wide_contrasts.csv").set_index("comparison")
    for key, comp in [("D.vs.coxnet", "CoxNet multimodal (wide)"), ("D.vs.coxnet_r1r2", "CoxNet multimodal + R1 + R2 (wide)"),
                      ("D.vs.clin_r1", "CoxPH clinical + R1 (wide)"), ("D.vs.clin", "CoxPH clinical (wide)"),
                      ("D.best9", "best9"), ("D.best5w", "best5w")]:
        q = pwc.loc[f"SE-BioPath vs {comp}"]
        rows.append(row(key, q["diff"], "", f"percohort_wide_contrasts.csv: {comp}", lo95=q["lo95"], hi95=q["hi95"],
                        lo90=q["lo90"], hi90=q["hi90"], p=q["p"], ge=q["ge"]))
    cmp("D.vs.coxnet_orig", "review_fix.csv", "T3 (final)", "CoxNet multimodal")
    cmp("D.vs.coxnet_r1r2_orig", "review_main.csv", "T3 (final)", "CoxNet multimodal + R1 + R2")
    cmp("D.ridge12nr_vs_coxnet", "review_fix.csv", "Pooled ridge 12 no report", "CoxNet multimodal")
    cmp("D.ridge12_vs_coxnetr1r2", "review_pooled.csv", "Pooled ridge 12", "CoxNet multimodal + R1 + R2")
    cmp("D.ridge33_vs_12", "review_pooled.csv", "Pooled ridge 33", "Pooled ridge 12")
    cmp("D.strict.final", "review_subsets.csv", "T3 strict filter", "T3 (final)")
    cmp("D.strict.report", "review_subsets.csv", "T3 strict filter", "T0 no report")
    cmp("D.r1nonoverlap", "review_subsets.csv", "Pooled ridge 33 r1_nonoverlap", "Pooled ridge 33 no report")
    cmp("D.mod.deep_expr", "review2_modalities.csv", "T3 (final)", "Deep, clinical + report + alterations")
    cmp("D.abl.finetune", "review_ablations.csv", "Joint 33, fine-tuned (P2)", "T0 no report")
    # robustness splits (one procedure for all rows)
    sp = pd.read_csv(REP / "splits_stats.csv")
    for _, q in sp.iterrows():
        k = f"S.{q['split']}.{q['comparison']}"
        rows.append(row(k, q["diff"], "", "splits_stats.csv", lo95=q.get("lo95"), hi95=q.get("hi95"), lo90=q.get("lo90"),
                        hi90=q.get("hi90"), p=q.get("p"), ge=q.get("ge"), verdict=q.get("verdict")))
    # TSS-fold baselines (mean C)
    sh = pd.read_csv(REP / "site_heldout.csv", index_col=0)
    for m in sh.index:
        rows.append(row(f"S.site.base.{m}", sh.loc[m, "Mean"], "Mean", "site_heldout.csv"))
    # calibration
    cal = pd.read_csv(REP / "review2_calibration_tcga.csv")
    for _, q in cal.iterrows():
        rows.append(row(f"CAL.IPA.{q['model']}", q["IPA"], q["cohort"], "review2_calibration_tcga.csv"))
    cs = pd.read_csv(REP / "review2_calibration_summary.csv")
    for _, q in cs.iterrows():
        for col in ["IBS", "IPA", "Brier60", "slope", "OE60", "ICI60"]:
            rows.append(row(f"CAL.{col}.{q['model']}", q[col], "", "review2_calibration_summary.csv"))
        rows.append(row(f"CAL.dIBS.{q['model']}", -q["dIBS_final_minus_model"], "", "review2_calibration_summary.csv (model - final)",
                        lo95=-q["dIBS_hi"], hi95=-q["dIBS_lo"], p=q["dIBS_p"]))
    # METABRIC
    E = R / "EXTERNAL"
    ext = {
        ("agestage", "os"): ("metabric_ext12_V2_os.json", "CoxPH age+stage"), ("agestage", "dss"): ("metabric_ext12_V2_dss.json", "CoxPH age+stage"),
        ("clin", "os"): ("metabric_pooled_os.json", "CoxPH clinical (TCGA-BRCA)"), ("clin", "dss"): ("metabric_pooled_dss.json", "CoxPH clinical (TCGA-BRCA)"),
        ("coxnet", "os"): ("metabric_pooled_os.json", "CoxNet multimodal (TCGA-BRCA)"), ("coxnet", "dss"): ("metabric_pooled_dss.json", "CoxNet multimodal (TCGA-BRCA)"),
        ("se_brca", "os"): ("metabric_ext12_V2_os.json", "SE-BioPath TCGA-BRCA only, linear clinical"),
        ("se_brca", "dss"): ("metabric_ext12_V2_dss.json", "SE-BioPath TCGA-BRCA only, linear clinical"),
        ("ridge", "os"): ("metabric_pooled_os.json", "Pooled ridge Cox, 33 types (no report)"), ("ridge", "dss"): ("metabric_pooled_dss.json", "Pooled ridge Cox, 33 types (no report)"),
        ("mlp", "os"): ("metabric_pooled_os.json", "Pooled MLP, 33 types (no report)"), ("mlp", "dss"): ("metabric_pooled_dss.json", "Pooled MLP, 33 types (no report)"),
        ("se12", "os"): ("metabric_ext12_V2_os.json", "SE-BioPath 12-cohort V2"), ("se12", "dss"): ("metabric_ext12_V2_dss.json", "SE-BioPath 12-cohort V2"),
        ("se33", "os"): ("metabric_pooled_os.json", "SE-BioPath, 33 types (no report)"), ("se33", "dss"): ("metabric_pooled_dss.json", "SE-BioPath, 33 types (no report)"),
    }
    for (m, ep), (f, k) in ext.items():
        v = json.load(open(E / f))["models"][k]
        rows.append(row(f"EXT.{ep}.{m}", v["C"], "", f"EXTERNAL/{f}: {k}", lo95=v["ci"][0], hi95=v["ci"][1]))
    for ep in ["os", "dss"]:
        v = json.load(open(E / f"metabric_pooled_{ep}.json"))["models"]["SE-BioPath, 33 types (no report)"]["vs Pooled ridge Cox, 33 types (no report)"]
        rows.append(row(f"EXT.{ep}.se33_vs_ridge", v["delta"], "", f"EXTERNAL/metabric_pooled_{ep}.json", lo95=v["ci"][0], hi95=v["ci"][1], p=v["p"]))
    for ep in ["os", "dss"]:
        v = json.load(open(E / f"metabric_noalt_{ep}.json"))
        rows.append(row(f"EXT.{ep}.noalt", v["C"], "", f"EXTERNAL/metabric_noalt_{ep}.json", lo95=v["ci"][0], hi95=v["ci"][1]))
        for k, nm in [("SE_minus_noalt", "se33_vs_noalt"), ("ridge_minus_noalt", "ridge_vs_noalt")]:
            q = v[k]
            rows.append(row(f"EXT.{ep}.{nm}", q["delta"], "", f"EXTERNAL/metabric_noalt_{ep}.json", lo95=q["ci"][0], hi95=q["ci"][1], p=q["p"]))
    m2 = json.load(open(E / "metabric_miss_M2_os.json"))
    rows.append(row("EXT.os.missM2", m2["M2"]["C"], "", "EXTERNAL/metabric_miss_M2_os.json", lo95=m2["M2"]["ci"][0], hi95=m2["M2"]["ci"][1]))
    # missing-modality study (TCGA, 12 cohorts)
    for kind in ["within", "global", "complete", "incomplete"]:
        df = pd.read_csv(REP / f"miss_C_{kind}.csv", index_col=0)
        for m in df.columns:
            rows.append(row(f"MISS.{kind}.{m}", df.loc["Mean", m] if "Mean" in df.index else np.nan, "Mean", f"miss_C_{kind}.csv"))
    # modality audit of the pooled ridge model (effect of each modality given the others / given clinical variables)
    au = pd.read_csv(REP / "audit_modalities.csv"); au = au[au["metric"] == "Harrell C"]
    for _, q in au.iterrows():
        rows.append(row(f"AUD.{q['effect']}", q["diff"], "", "audit_modalities.csv", lo95=q["lo95"], hi95=q["hi95"], p=q["p"], ge=q["cohorts_ge"]))
    # METABRIC calibration
    for _, q in pd.read_csv(REP / "review2_metabric.csv").iterrows():
        for col in ["IBS_0_120", "IPA", "ICI60", "OE60", "slope_raw"]:
            rows.append(row(f"MBCAL.{q['endpoint']}.{q['setting'][:12]}.{col}", q[col], "", "review2_metabric.csv"))
    # disease-specific survival comparisons
    ds = REP / "dss_stats.csv"
    if ds.exists():
        for _, q in pd.read_csv(ds).iterrows():
            rows.append(row(f"DSS.{q['comparison']}", q["diff"], "", "dss_stats.csv", lo95=q["lo95"], hi95=q["hi95"],
                            lo90=q["lo90"], hi90=q["hi90"], p=q["p"], ge=q["ge"]))
    # benchmark (revision 3): mean C per run and paired comparisons; PFI endpoint
    bm = REP / "bench_meanc.csv"
    if bm.exists():
        ren = {"T3": "final", "ridge_full": "ridge", "ridge_noalt": "ridge_noalt", "ridge_norep": "ridge_norep", "best": "best",
               "BASE:CoxPH clinical": "clin", "BASE:CoxPH clinical + R1": "clin_r1", "BASE:CoxNet multimodal": "coxnet",
               "BASE:CoxNet multimodal + R1 + R2": "coxnet_r1r2"}
        B = pd.read_csv(bm)
        for (ep, run), q in B.groupby(["endpoint", "run"]):
            name = ren.get(run, run) if ep == "pfs" else ("b_" + run if not run.startswith("BASE") and run not in ("T3", "best", "ridge_full_ref", "ridge_noalt_ref") else None)
            if name is None:
                continue
            for _, r in q.iterrows():
                rows.append(row(f"C.{ep}.{name}", r["C"], r["cohort"], "bench_meanc.csv"))
            rows.append(row(f"C.{ep}.{name}", q["C"].mean(), "Mean", "bench_meanc.csv"))
        for c in COH:
            sp = json.load(open(Path("../results_PFS") / c / "_split.json"))
            rows.append(row("N.pfs", len(sp["time"]), c, "pfs labels")); rows.append(row("E.pfs", int(np.sum(sp["event"])), c, "pfs labels"))
    bs = REP / "bench_stats.csv"
    if bs.exists():
        for _, q in pd.read_csv(bs).iterrows():
            rows.append(row(f"B.{q['endpoint']}.{q['key']}", q["diff"], "", "bench_stats.csv", lo95=q["lo95"], hi95=q["hi95"],
                            lo90=q["lo90"], hi90=q["hi90"], p=q["p"], ge=q["ge"], verdict=q["verdict"]))
    rc = REP / "repcv_stats.csv"
    if rc.exists():
        for _, q in pd.read_csv(rc).iterrows():
            rows.append(row(f"RCV.{q['contrast']}", q["diff"], "", "repcv_stats.csv", lo95=q["lo95"], hi95=q["hi95"], lo90=q["lo90"],
                            hi90=q["hi90"], p=q["p"], verdict=q["verdict"], ge=q["J"], boot_lo95=q["boot_lo95"], boot_hi95=q["boot_hi95"],
                            per_rep=q["per_repetition"]))
    # report gain within tissue source sites
    ws = REP / "within_site.csv"
    if ws.exists():
        for _, q in pd.read_csv(ws).iterrows():
            rows.append(row(q["key"], q["value"], "", "within_site.csv", lo95=q.get("lo95"), hi95=q.get("hi95"), p=q.get("p"), ge=q.get("ge")))
    # enriched clinical (exploratory) and seed-31 confirmation
    cmp("D.clinx.seed2024", "clinx_stats.csv", "clin_x", "clin")
    try:
        cmp("D.clinx.seed31", "seed31_stats.csv", "X_clinx", "T3s31")
    except AssertionError as ex:
        print("  missing", ex)
    df = pd.DataFrame(rows)
    df.to_csv(MASTER, index=False)
    chk = df.dropna(subset=["stored"]) if "stored" in df else df.iloc[:0]
    bad = chk[(chk["value"] - chk["stored"].astype(float)).abs() > 5e-4]
    print(f"{len(df)} rows -> {MASTER}; stored-vs-recomputed C mismatches > 5e-4: {len(bad)}")
    if len(bad):
        print(bad[["key", "cohort", "value", "stored"]].to_string())


# ------------------------------------------------------------------ render
def f3(x, sign=False):
    """3-decimal number, valid in text and math mode (minus as \\ensuremath{-})."""
    if x is None or pd.isna(x):
        return "--"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    if s == "-0.000" and not sign:
        s = "0.000"
    return s.replace("-", "\\ensuremath{-}", 1) if s.startswith("-") else s


def fci(lo, hi):
    return f"[{f3(lo)}; {f3(hi)}]"


def fp(p):
    if pd.isna(p):
        return "--"
    return "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def render():
    M = pd.read_csv(MASTER)
    g = lambda k, c="": M[(M["key"] == k) & (M["cohort"].fillna("") == c)].iloc[0]
    has = lambda k: (M["key"] == k).any()
    TEX.mkdir(parents=True, exist_ok=True)
    mac = []

    def macro(name, val):
        mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    def dstr(k):
        q = g(k); return f"{f3(q['value'], True)} {fci(q['lo95'], q['hi95'])}"

    # ---- tab:main (both panels)
    def perc_row(label, ep, m, bold=None):
        k = f"C.{ep}.{m}"
        if not has(k):
            return label + " & " + " & ".join(["--"] * 13) + "\\\\"
        vals = [g(k, c)["value"] for c in COH] + [g(k, "Mean")["value"]]
        return label, vals

    BLOCKS = {
        "os": [("SE-BioPath (one model, 33 types) and its training-data ablations",
                [("\\textbf{SE-BioPath (final)}", "final"), ("\\quad no report", "norep"), ("\\quad per cohort (no report)", "percohort")]),
               ("Pooled comparators, 33 types, same inputs",
                [("Ridge Cox, no report", "ridge_norep"), ("Ridge Cox", "ridge"), ("Ridge Cox without alterations", "r_clin_rep_expr"),
                 ("MLP (DeepSurv), no report", "mlp_norep"), ("MLP (DeepSurv)", "mlp")]),
               ("Per-cohort baselines",
                [("Cox age + stage (+ grade)", "agestage"), ("Ridge clinical Cox", "clin"), ("Ridge clinical Cox + R1", "clin_r1"),
                 ("CoxNet multimodal", "coxnet"), ("CoxNet multimodal + R1 + R2", "coxnet_r1r2")])],
        "dss": [("SE-BioPath (one model, 33 types)", [("\\textbf{SE-BioPath (final)}", "final"), ("\\quad no report", "norep")]),
                ("Pooled comparators, 33 types, same inputs",
                 [("Ridge Cox, no report", "ridge_norep"), ("Ridge Cox", "ridge"), ("MLP (DeepSurv), no report", "mlp_norep"), ("MLP (DeepSurv)", "mlp")]),
                ("Per-cohort baselines",
                 [("Cox age + stage (+ grade)", "agestage"), ("Ridge clinical Cox", "clin"), ("Ridge clinical Cox + R1", "clin_r1"),
                  ("CoxNet multimodal", "coxnet"), ("CoxNet multimodal + R1 + R2", "coxnet_r1r2")])],
        "pfs": [("SE-BioPath (one model, 33 types)", [("\\textbf{SE-BioPath (final)}", "final")]),
                ("Pooled comparators, 33 types, same inputs",
                 [("Ridge Cox, no report", "ridge_norep"), ("Ridge Cox", "ridge"), ("Ridge Cox without alterations", "ridge_noalt")]),
                ("Per-cohort baselines",
                 [("Ridge clinical Cox", "clin"), ("Ridge clinical Cox + R1", "clin_r1"),
                  ("CoxNet multimodal", "coxnet"), ("CoxNet multimodal + R1 + R2", "coxnet_r1r2")])]}
    TITLES = {"os": "\\textbf{A. Overall survival (primary endpoint)}; patients / deaths",
              "dss": "\\textbf{B. Disease-specific survival}; patients / cancer deaths",
              "pfs": "\\textbf{C. Progression-free interval}; patients / events"}
    for ep in ["os", "dss", "pfs"]:
        if not has(f"C.{ep}.final"):
            continue
        out = ["\\midrule", f"\\multicolumn{{14}}{{c}}{{{TITLES[ep]}}}\\\\"]
        if has(f"N.{ep}"):
            N = [int(g(f"N.{ep}", c)["value"]) for c in COH]; E = [int(g(f"E.{ep}", c)["value"]) for c in COH]
            out.append(" & " + " & ".join(f"({n}/{e})" for n, e in zip(N, E)) + f" & ({sum(N):,}/{sum(E):,})\\\\")
        grid = []
        for bt, items in BLOCKS[ep]:
            rr = [(lab, [g(f"C.{ep}.{m}", c)["value"] for c in COH] + [g(f"C.{ep}.{m}", "Mean")["value"]]) for lab, m in items if has(f"C.{ep}.{m}")]
            if rr:
                grid.append((bt, rr))
        pmax = np.nanmax(np.array([v for _, rr in grid for _, v in rr]), 0)
        for bt, rr in grid:
            out.append("\\midrule"); out.append(f"\\multicolumn{{14}}{{l}}{{\\textit{{{bt}}}}}\\\\")
            bmax = np.nanmax(np.array([v for _, v in rr]), 0)
            for lab, v in rr:
                cells = []
                for j, x in enumerate(v):
                    st = f"{x:.3f}"
                    if round(x, 3) == round(bmax[j], 3):
                        st = f"\\textbf{{{st}}}"
                    if round(x, 3) == round(pmax[j], 3):
                        st = f"\\underline{{{st}}}"
                    cells.append(st)
                out.append(lab + " & " + " & ".join(cells) + "\\\\")
        (TEX / f"tab_main_{ep}.tex").write_text("\n".join(out) + "\n")

    # ---- tab:primary
    labs = {"H4": "H1 Architecture: SE-BioPath vs pooled ridge Cox", "H2": "H2 Report: SE-BioPath vs no report",
            "H3": "H3 Pooled training: 12 cohorts pooled vs per cohort$^a$",
            "H5": "H4 Auxiliary studies: 33 types vs 12 cohorts (no report)",
            "H1": "H5 SE-BioPath vs best per-cohort baseline$^b$"}
    # confirmatory family restricted to the three hypotheses written in dated protocols (code keys H2, H5, H1)
    # rev19: for H1 (report) the corrected resampled t-test over four repetitions, which includes the variance due to
    # training, is the more conservative test and is used for Holm; H2 and H3 have the single-split bootstrap only.
    pcorr = {"H2": g("RCV.Report in SE-BioPath (with - without)")["p"]}
    def holm(pd_):
        pre = sorted([(pd_[h], h) for h in pd_]); run = 0.0; o = {}
        for i, (pv, h) in enumerate(pre):
            run = max(run, min(1.0, (len(pre) - i) * pv)); o[h] = run
        return o
    holmP = holm({h: g(f"D.{h}")["p"] for h in ["H2", "H5", "H1"]})                       # as pre-specified
    holm3 = holm({h: pcorr.get(h, g(f"D.{h}")["p"]) for h in ["H2", "H5", "H1"]})         # sensitivity: corrected test for H1
    for h, w in [("H2", "One"), ("H5", "Two"), ("H1", "Three")]:
        macro(f"pholmPH{w}", fp(holmP[h]))
    macro("pcorrHone", fp(pcorr["H2"]))
    for h, w in [("H2", "One"), ("H5", "Two"), ("H1", "Three")]:
        macro(f"pholmH{w}", fp(holm3[h]))
    lab3 = {"H2": "H1 Report: network vs no report", "H5": "H2 Auxiliary studies: 33 types vs 12 cohorts$^a$",
            "H1": "H3 Network vs best per-cohort baseline$^b$"}
    out = []
    for h in ["H2", "H5", "H1"]:
        q = g(f"D.{h}")
        out.append(f"{lab3[h]} & {dstr(f'D.{h}')} & {fp(q['p'])} & {fp(holmP[h])} & {fp(pcorr[h]) if h in pcorr else '--'} & {fp(holm3[h])}\\\\")
    for h, lab in labs.items():
        q = g(f"D.{h}")
        w = "H" + {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}[h[1]]
        macro(f"d{w}", f"{f3(q['value'], True)}"); macro(f"ci{w}", fci(q['lo95'], q['hi95']))
        macro(f"p{w}", fp(q["p"])); macro(f"ph{w}", fp(q["p_holm"])); macro(f"ge{w}", int(q["ge"]))
    (TEX / "tab_primary.tex").write_text("\n".join(out) + "\n")
    # sensitivity: Holm over the hypotheses written in dated protocols only (code keys H2, H5, H1)
    pre = sorted([(g(f"D.{h}")["p"], h) for h in ["H2", "H5", "H1"]])
    run = 0.0
    for i, (pv, h) in enumerate(pre):
        run = max(run, min(1.0, (len(pre) - i) * pv))
        w = "H" + {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five"}[h[1]]
        macro(f"phpre{w}", fp(run))

    # ---- tab:repcv (repeated nested CV, training variance included)
    rc = [("SE-BioPath vs pooled ridge", "SE-BioPath $-$ pooled ridge Cox", "Ridge"),
          ("SE-BioPath vs pooled ridge without alterations", "SE-BioPath $-$ pooled ridge without alterations", "Noalt"),
          ("Alterations in the pooled ridge (with - without)", "Alterations in the pooled ridge", "Alt"),
          ("Report in SE-BioPath (with - without)", "Report in SE-BioPath", "Rep"),
          ("Report in the pooled ridge (with - without)", "Report in the pooled ridge", "RidgeRep")]
    out = []
    for k, lab, nm in rc:
        if not has(f"RCV.{k}"):
            continue
        q = g(f"RCV.{k}")
        vd = {"superior": "$+$", "inferior": "$-$", "equivalent": "=", "inconclusive": "?"}[q["verdict"]]
        out.append(f"{lab} & {int(q['ge'])} & {dstr(f'RCV.{k}')} & {fp(q['p'])} & {fci(q['boot_lo95'], q['boot_hi95'])}\\\\")
        macro(f"dRcv{nm}", f3(q["value"], True)); macro(f"ciRcv{nm}", fci(q["lo95"], q["hi95"])); macro(f"pRcv{nm}", fp(q["p"]))
        macro(f"bciRcv{nm}", fci(q["boot_lo95"], q["boot_hi95"]))
    (TEX / "tab_repcv.tex").write_text("\n".join(out) + "\n")

    # ---- tab:bench (benchmark of comparators; OS seed 2024, PFI)
    def cm(ep, m):
        return f3(g(f"C.{ep}.{m}", "Mean")["value"]) if has(f"C.{ep}.{m}") else "--"

    def dd(k):
        if not has(k):
            return "--", ""
        q = g(k); vd = {"superior": "$+$", "inferior": "$-$", "equivalent": "=", "inconclusive": "?"}.get(q.get("verdict"), "")
        if not vd:
            l9, h9 = q.get("lo90"), q.get("hi90")
            vd = "$+$" if q["lo95"] > 0 else "$-$" if q["hi95"] < 0 else ("=" if (not pd.isna(l9) and l9 > -0.01 and h9 < 0.01) else "?")
        return dstr(k), ""   # no binary verdicts (rev19)
    bench = [("\\textit{Pooled over 33 types, same patients}", None, None, None, None),
             ("SE-BioPath (reference)", "final", "final", None, None),
             ("SE-BioPath without alterations (post hoc)$^c$", "M_clinrep_expr", None, "D.mod.deep_vs_deepnoalt", None),
             ("Ridge Cox, all inputs", "ridge", "ridge", "D.H4", "B.pfs.SE-BioPath vs pooled ridge"),
             ("Ridge Cox without alterations", "r_clin_rep_expr", "ridge_noalt", "S.2024.Final vs pooled ridge without alterations",
              "B.pfs.SE-BioPath vs pooled ridge without alterations"),
             ("Ridge Cox, alterations by pathway", "b_ridge_altpw", None, "B.os.SE-BioPath vs ridge_altpw", None),
             ("Ridge Cox on pathway scores", "b_ridge_pw", None, "B.os.SE-BioPath vs ridge_pw", None),
             ("\\quad + alterations by pathway", "b_ridge_pw_altpw", None, "B.os.SE-BioPath vs ridge_pw_altpw", None),
             ("Block-penalised ridge Cox", "b_block_ridge", None, "B.os.SE-BioPath vs block_ridge", None),
             ("Componentwise likelihood boosting", "b_coxboost", None, "B.os.SE-BioPath vs coxboost", None),
             ("MLP (DeepSurv), epochs only", "mlp", None, "D.abl.pmlp", None),
             ("MLP, 20-trial search$^e$", "mlptuned", None, "MT.vs.T3 (final)", None),
             ("Gradient-boosted Cox trees", "gbm", None, "S.2024.Final vs pooled GBM", None),
             ("\\textit{One model per cohort}", None, None, None, None),
             ("Ridge Cox, same inputs as above$^a$", "b_percohort_ridge", None, "B.os.SE-BioPath vs percohort_ridge", None),
             ("CoxNet multimodal + R1 + R2", "coxnet_r1r2", "coxnet_r1r2", "D.vs.coxnet_r1r2", None),
             ("CoxNet multimodal", "coxnet", "coxnet", "D.vs.coxnet", "B.pfs.SE-BioPath vs CoxNet"),
             ("Ridge clinical Cox", "clin", "clin", "D.vs.clin", None),
             ("Best per-cohort baseline$^b$", "best", "best", "D.H1", "B.pfs.SE-BioPath vs best per-cohort baseline"),
             ("Best of nine per-cohort models$^d$", "best9", None, "D.best9", None)]
    out = []
    for lab, mo, mp, ko, kp in bench:
        if mo is None and mp is None and ko is None:
            out.append(("\\midrule\n" if out else "") + f"\\multicolumn{{5}}{{l}}{{{lab}}}\\\\"); continue
        do, vo = dd(ko) if ko else ("--", ""); dp, vp = dd(kp) if kp else ("--", "")
        co = cm("os", mo) if mo else ("--" if not ko else "--")
        out.append(f"{lab} & {co} & {do} {vo} & {cm('pfs', mp) if mp else '--'} & {dp} {vp}\\\\".replace(" \\\\", "\\\\"))
    (TEX / "tab_bench.tex").write_text("\n".join(out) + "\n")
    for k, nm in [("B.os.Alterations by pathway in the ridge (with - without)", "AltPw"),
                  ("B.os.Alterations by pathway in the pathway-score ridge (with - without)", "AltPwPw"),
                  ("B.os.Pooling for the ridge (pooled - per cohort, same inputs)", "PoolLin"),
                  ("B.os.Expression PCA tokens vs pathway scores (ridge)", "PcVsPw"),
                  ("B.os.Pooled ridge without alterations vs per-cohort CoxNet + R1 + R2", "NoaltVsCoxnetRR"),
                  ("B.os.SE-BioPath vs block_ridge", "Block"), ("B.os.SE-BioPath vs coxboost", "Boost"),
                  ("B.os.SE-BioPath vs ridge_pw", "Pw"), ("B.os.SE-BioPath vs ridge_altpw", "VsAltPw"),
                  ("B.os.SE-BioPath vs percohort_ridge", "VsPercohortRidge"),
                  ("B.pfs.SE-BioPath vs pooled ridge", "PfsRidge"), ("B.pfs.SE-BioPath vs pooled ridge without alterations", "PfsNoalt"),
                  ("B.pfs.SE-BioPath vs best per-cohort baseline", "PfsBest"), ("B.pfs.SE-BioPath vs CoxNet", "PfsCoxnet"),
                  ("B.pfs.Report in the pooled ridge (with - without)", "PfsRidgeRep"),
                  ("B.pfs.Alterations in the pooled ridge (with - without)", "PfsAlt")]:
        if has(k):
            q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"])); macro(f"p{nm}", fp(q["p"]))
            macro(f"ge{nm}", int(q["ge"]))
    for m, nm in [("b_ridge_altpw", "CbAltPw"), ("b_ridge_pw", "CbPw"), ("b_ridge_pw_altpw", "CbPwAltPw"), ("b_block_ridge", "CbBlock"),
                  ("b_coxboost", "CbBoost"), ("b_percohort_ridge", "CbPercohortRidge")]:
        if has(f"C.os.{m}"):
            macro(nm, f3(g(f"C.os.{m}", "Mean")["value"]))
    for m, nm in [("final", "CfinalPFS"), ("ridge", "CridgePFS"), ("ridge_noalt", "CnoaltPFS"), ("ridge_norep", "CnorepPFS"),
                  ("coxnet", "CcoxnetPFS"), ("best", "CbestPFS"), ("clin", "CclinPFS")]:
        if has(f"C.pfs.{m}"):
            macro(nm, f3(g(f"C.pfs.{m}", "Mean")["value"]))
    macro("innerNoalt", f3(g("inner.r_clin_rep_expr")["value"])); macro("innerFull", f3(g("inner.r_full")["value"]))
    if has("E.pfs"):
        macro("EventsPFS", f"{int(sum(g('E.pfs', c)['value'] for c in COH)):,}")

    # ---- tab:abl
    def verdict(q):
        lo, hi, l9, h9 = q["lo95"], q["hi95"], q.get("lo90"), q.get("hi90")
        if lo > 0:
            return "$+$"
        if hi < 0:
            return "$-$"
        if not pd.isna(l9) and not pd.isna(h9) and l9 > -0.01 and h9 < 0.01:
            return "="
        return "?"
    C = lambda m: g(f"C.os.{m}", "Mean")["value"]
    abl = [("SE-BioPath (33 types, 4 modalities)", "final", None, None), None, "Data and modalities",
           ("\\quad no report", "norep", "SE-BioPath", "D.abl.norep"),
           ("\\quad report R1 only", "T1", "SE-BioPath", "D.abl.R1only"),
           ("\\quad report R2 only", "T2", "SE-BioPath", "D.abl.R2only"),
           ("\\quad no clinical variables", "T3N", "SE-BioPath", "D.abl.noclin"),
           ("\\quad 12 cohorts instead of 33 types$^a$", "V2", "no report", "D.abl.33vs12"),
           ("\\quad one model per cohort$^a$", "percohort", "12 cohorts", "D.H3"),
           None, "Architecture",
           ("\\quad no SE gate (concatenation)", "A_noSE", "SE-BioPath", "D.abl.noSE"),
           ("\\quad Cox loss only (no rank margin)", "A_norank", "SE-BioPath", "D.abl.norank"),
           ("\\quad Transformer $\\to$ per-token MLP", "A_mlp", "SE-BioPath", "D.abl.mlp"),
           ("\\quad one token per omics modality", "A_flat", "SE-BioPath", "D.abl.flat"),
           ("\\quad random gene sets, same sizes$^a$", "V2rand", "12 cohorts", "D.abl.randgenes"),
           ("\\quad no cohort adapters$^a$", "V0", "12 cohorts", "D.abl.adapters"),
           ("\\quad + per-cohort fine-tuning (no report)", "P2", "no report", "D.abl.finetune"),
]
    out = []
    for it in abl:
        if it is None:
            out.append("\\midrule"); continue
        if isinstance(it, str):
            out.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{it}}}}}\\\\"); continue
        lab, m, ref, k = it
        if k is None:
            out.append(f"{lab} & {f3(C(m))} & -- & --\\\\"); continue
        if not has(k) or not has(f"C.os.{m}"):
            print("  tab_abl: missing", k, m); continue
        q = g(k)
        out.append(f"{lab} & {f3(C(m))} & {ref} & {dstr(k)}\\\\")
    (TEX / "tab_abl.tex").write_text("\n".join(out) + "\n")

    # ---- tab:modal
    mod = [("Clinical", "r_clin", "M_clin"), ("Clinical + report", "r_clin_rep", "M_clinrep"),
           ("Clinical + expression", "r_clin_expr", None), ("Clinical + alterations", "r_clin_alt", None),
           ("Clinical + report + expression", "r_clin_rep_expr", "M_clinrep_expr"),
           ("Clinical + report + alterations", "r_clin_rep_alt", "M_clinrep_alt"),
           ("Clinical + report + expression + alterations", "r_full", "final"), None,
           ("Clinical + expression + alterations (no report)", "r_clin_expr_alt", "norep"),
           ("Report + expression + alterations (no clinical)", "r_rep_expr_alt", "T3N")]
    out = []
    best_r = max(C(r) for it in mod if it for r in [it[1]] if has(f"C.os.{r}"))
    for it in mod:
        if it is None:
            out.append("\\midrule"); continue
        lab, r, d = it
        rs = f3(C(r)) if has(f"C.os.{r}") else "--"; ds = f3(C(d)) if d and has(f"C.os.{d}") else "--"
        if r == "r_clin_rep_expr":
            rs, ds = f"\\textbf{{{rs}}}$^a$", f"\\textbf{{{ds}}}$^b$"
        out.append(f"{lab} & {rs} & {ds}\\\\")
    single = "; ".join(f"{n} {f3(C(k))}" for n, k in [("report", "r_rep"), ("expression", "r_expr"), ("alterations", "r_alt")] if has(f"C.os.{k}"))
    out.append("\\midrule")
    out.append(f"\\multicolumn{{3}}{{l}}{{\\textit{{Single modalities (ridge)}}: {single}.}}\\\\")
    q = g("D.mod.deep_vs_deepnoalt")
    out.append(f"\\multicolumn{{3}}{{l}}{{\\scriptsize $^a$also the set with the highest inner C ({f3(g('inner.r_clin_rep_expr')['value'])} vs "
               f"{f3(g('inner.r_full')['value'])} with alterations).}}\\\\")
    out.append(f"\\multicolumn{{3}}{{l}}{{\\scriptsize $^b$SE-BioPath with alterations minus without: {dstr('D.mod.deep_vs_deepnoalt')}; "
               f"inner C {f3(g('inner.final')['value'])} vs {f3(g('inner.M_clinrep_expr')['value'])}.}}\\\\")
    (TEX / "tab_modal.tex").write_text("\n".join(out) + "\n")

    # ---- tab:splits
    names = {"2024": "seed 2024", "7": "seed 7", "99": "seed 99", "31": "seed 31", "site": "TSS"}
    comps = ["Final vs no report", "Pooled ridge vs ridge, no report", "Final vs pooled ridge",
             "Final vs pooled ridge without alterations", "Ridge without vs with alterations"]
    out = []
    for k, lab in [("T3", "SE-BioPath, mean C"), ("ridge", "Pooled ridge Cox, mean C"), ("ridge_noalt", "Pooled ridge without alterations, mean C")]:
        for sp, nm in names.items():
            if has(f"S.{sp}.mean C {k}"):
                out.append(f"{nm} & {lab} & {f3(g(f'S.{sp}.mean C {k}')['value'])} & -- & --\\\\")
    for cpn in comps:
        out.append("\\midrule")
        for sp, nm in names.items():
            if sp == "2024":   # main-split contrasts are given once, with the hierarchical bootstrap (Tables primary/bench)
                continue
            k = f"S.{sp}.{cpn}"
            if has(k):
                q = g(k)
                out.append(f"{nm} & {cpn.replace('Final', 'Network')} & {dstr(k)} & {fp(q['p'])} & {int(q['ge'])}\\\\")
            else:
                out.append(f"{nm} & {cpn} & [pending] & & \\\\")
    (TEX / "tab_splits.tex").write_text("\n".join(out) + "\n")
    b = lambda m: f3(g(f"S.site.base.{m}", "Mean")["value"])
    macro("splitsTSSfoot", f"TSS folds: network without report {b('SE-BioPath without report')}, CoxNet {b('CoxNet multimodal')}, "
          f"clinical Cox {b('CoxPH clinical')}.")

    # ---- tab:calib (IPA per cohort + summary)
    cm = ["Ridge clinical Cox (per cohort)", "CoxNet + R1 + R2 (per cohort)", "Pooled ridge Cox, 33 types", "Pooled ridge Cox without alterations", "SE-BioPath, no report", "SE-BioPath (final)"]
    out = []
    for m in cm:
        v = [g(f"CAL.IPA.{m}", c)["value"] for c in COH]
        lab = "\\textbf{SE-BioPath (final)}" if m == "SE-BioPath (final)" else m
        out.append(lab + " & " + " & ".join(f3(x) for x in v) + f" & {f3(g(f'CAL.IPA.{m}')['value'])}\\\\")
    (TEX / "tab_calib_ipa.tex").write_text("\n".join(out) + "\n")
    out = []
    for m in cm:
        lab = "\\textbf{SE-BioPath (final)}" if m == "SE-BioPath (final)" else m
        vals = [f"{g(f'CAL.IBS.{m}')['value']:.4f}", f3(g(f"CAL.IPA.{m}")["value"]), f3(g(f"CAL.Brier60.{m}")["value"]),
                f"{g(f'CAL.slope.{m}')['value']:.2f}", f"{g(f'CAL.OE60.{m}')['value']:.2f}", f3(g(f"CAL.ICI60.{m}")["value"])]
        if m == "SE-BioPath (final)":
            d = "--"
        else:
            q = g(f"CAL.dIBS.{m}"); d = f"{q['value']:+.4f} [{q['lo95']:.4f}; {q['hi95']:.4f}]".replace("-", "\\ensuremath{-}")
        out.append(lab + " & " + " & ".join(vals) + f" & {d}\\\\")
    (TEX / "tab_calib_sum.tex").write_text("\n".join(out) + "\n")

    # ---- tab:external
    ext = [("Cox age + stage (TCGA-BRCA)", "agestage"), ("Cox clinical (TCGA-BRCA)", "clin"), ("CoxNet multimodal (TCGA-BRCA)", "coxnet"),
           ("SE-BioPath (TCGA-BRCA only)", "se_brca"), None, ("Pooled ridge Cox (33 types)", "ridge"), ("Pooled ridge Cox without alterations (33 types)", "noalt"), ("Pooled MLP (33 types)", "mlp"),
           ("SE-BioPath (12 cohorts)", "se12"), ("SE-BioPath (33 types)", "se33")]
    out = []
    for it in ext:
        if it is None:
            out.append("\\midrule"); continue
        lab, m = it
        cells = []
        for ep in ["os", "dss"]:
            q = g(f"EXT.{ep}.{m}"); cells.append(f"{f3(q['value'])} {fci(q['lo95'], q['hi95'])}")
        out.append(f"{lab} & " + " & ".join(cells) + "\\\\")
    (TEX / "tab_external.tex").write_text("\n".join(out) + "\n")

    # ---- in-text numbers
    for m, nm in [("final", "Cfinal"), ("norep", "Cnorep"), ("ridge", "Cridge"), ("mlp", "Cmlp"), ("agestage", "Cagestage"),
                  ("clin", "Cclin"), ("coxnet", "Ccoxnet"), ("percohort", "Cpercohort"), ("gbm", "Cgbm"), ("r_clin_rep_expr", "Cridgenoalt"),
                  ("V2", "Ctwelve")]:
        macro(nm, f3(C(m)))
    for ep in ["dss"]:
        if has(f"C.{ep}.final"):
            macro("CfinalDSS", f3(g(f"C.{ep}.final", "Mean")["value"])); macro("CfinalDSSbrca", f3(g(f"C.{ep}.final", "BRCA")["value"]))
    cov = {c: g("REPCOV", c)["value"] for c in COH}
    macro("covSKCM", f"{cov['SKCM']:.0f}")
    hi = [v for c, v in cov.items() if v >= 90]
    macro("covHighN", {9: "nine", 10: "ten", 8: "eight", 11: "eleven"}.get(len(hi), str(len(hi))))
    macro("covHighRange", f"{min(hi):.0f}--{max(hi):.0f}")
    macro("covOV", f"{cov['OV']:.0f}"); macro("covSTAD", f"{cov['STAD']:.0f}")
    d11 = np.mean([g("C.os.final", c)["value"] - g("C.os.norep", c)["value"] for c in COH if c != "SKCM"])
    macro("dReportNoSKCM", f3(d11, True))
    macro("dvsclin", f3(C("final") - C("clin"), True)); macro("dvsagestage", f3(C("final") - C("agestage"), True))
    for k, nm in [("D.abl.ridge", "Ridge"), ("D.abl.pmlp", "Mlp"), ("S.2024.Final vs pooled GBM", "Gbm"), ("D.abl.noclin", "Noclin"),
                  ("D.abl.ridge_report", "RidgeReport"), ("D.mod.deep_vs_deepnoalt", "DeepAlt"),
                  ("S.2024.Final vs pooled ridge without alterations", "RidgeNoalt"), ("D.mod.deep_expr", "DeepExpr"), ("D.abl.33vs12", "Aux"), ("D.clinx.seed2024", "Clinx"), ("D.clinx.seed31", "ClinxThirtyone")]:
        if has(k):
            q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"]))
    for m, nm in [("M2", "MissMtwo"), ("CoxPH clinical", "MissClin"), ("CoxNet multimodal", "MissCoxnet")]:
        macro(f"C{nm}within", f3(g(f"MISS.within.{m}", "Mean")["value"]))
    q = g("EXT.os.missM2"); macro("CMissMtwoMetabric", f"{f3(q['value'])} {fci(q['lo95'], q['hi95'])}")
    macro("CMetabricClin", f3(g("EXT.os.clin")["value"])); macro("CMetabricCoxnet", f3(g("EXT.os.coxnet")["value"]))
    for ep in ["os", "dss"]:
        q = g(f"EXT.{ep}.se33_vs_ridge"); macro(f"dMetabricRidge{ep.upper()}", f"{f3(q['value'], True)} {fci(q['lo95'], q['hi95'])}")
    for cpn, nm in [("Final vs no report", "Report"), ("Final vs pooled ridge", "Ridge"), ("Final vs CoxNet", "Coxnet"),
                    ("Final vs best per-cohort baseline", "Best"), ("Final vs best of nine per-cohort models", "BestNine")]:
        if has(f"DSS.{cpn}"):
            q = g(f"DSS.{cpn}"); macro(f"dDss{nm}", f3(q["value"], True)); macro(f"ciDss{nm}", fci(q["lo95"], q["hi95"]))
            macro(f"pDss{nm}", fp(q["p"])); macro(f"geDss{nm}", int(q["ge"]))
    if has("C.dss.ridge"):
        macro("CridgeDSS", f3(g("C.dss.ridge", "Mean")["value"])); macro("CmlpDSS", f3(g("C.dss.mlp", "Mean")["value"]))
        macro("CnorepDSS", f3(g("C.dss.norep", "Mean")["value"]))
    if has("WS.D.report"):
        macro("CwsFinal", f3(g("WS.C.T3")["value"])); macro("CwsNorep", f3(g("WS.C.T0")["value"]))
        q = g("WS.D.report"); macro("dWsReport", f3(q["value"], True)); macro("ciWsReport", fci(q["lo95"], q["hi95"]))
    for k, nm in [("D.vs.coxnet", "VsCoxnet"), ("D.vs.coxnet_r1r2", "VsCoxnetRR"), ("D.vs.clin_r1", "VsClinR"),
                  ("D.ridge12nr_vs_coxnet", "RidgeNrVsCoxnet"), ("D.ridge12_vs_coxnetr1r2", "RidgeVsCoxnetRR"),
                  ("D.strict.final", "Strict"), ("D.strict.report", "StrictReport"), ("D.r1nonoverlap", "Rnonoverlap"),
                  ("D.abl.adapters", "Adapters"), ("D.abl.R1only", "Ronly"), ("D.abl.R2only", "Rtwoonly")]:
        q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"]))
        if not pd.isna(q.get("ge")):
            macro(f"ge{nm}", int(q["ge"]))
    if has("RS.C"):
        macro("CRS", f3(g("RS.C")["value"])); macro("innerRS", f3(g("RS.inner_best_mean")["value"])); macro("innerRSorig", f3(g("RS.inner_orig_mean")["value"]))
        for k, nm in [("RS.vs.T3 (final)", "RSvsTthree"), ("RS.vs.Pooled ridge 33", "RSvsRidge"), ("RS.vs.Ridge noalt", "RSvsNoalt")]:
            q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"])); macro(f"p{nm}", fp(q["p"]))
            macro(f"cin{nm}", fci(q["lo90"], q["hi90"]))
    R17 = {"R17.NetNoalt-RidgeNoalt": "NNvsRN", "R17.Pool12lin-PerCohortLin": "PoolLinSame", "R17.RidgeClinG-RidgeClinExpr": "GradeFill",
           "R17.RidgeClinOv-RidgeClinExpr": "OvFill", "R17.RidgeNoalt-RidgeClinExpr": "RepNoalt", "R17.RidgeNoalt-RidgeClinG": "RepBeyondG",
           "R17.RidgeNoalt-RidgeClinOv": "RepBeyondOv", "R17.Pool12linNoalt-PerCohortLinNoalt": "PoolLinNoalt"}
    for k, nm in R17.items():
        if has(k):
            q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"])); macro(f"p{nm}", fp(q["p"]))
            macro(f"cin{nm}", fci(q["lo90"], q["hi90"]))
    for k, nm in [("R17.C.Pool12lin", "CPoolLinTwelve"), ("R17.C.PerCohortLin", "CPerCohortLinNorep"), ("R17.C.RidgeClinG", "CRidgeClinG"),
                  ("R17.C.RidgeClinOv", "CRidgeClinOv"), ("R17.C.RidgeClinExpr", "CRidgeClinExpr"), ("R17.C.NetNoalt", "CNetNoalt"), ("R17.C.Pool12linNoalt", "CPoolLinNoaltTwelve"), ("R17.C.PerCohortLinNoalt", "CPerCohortLinNoaltNorep")]:
        if has(k):
            macro(nm, f3(g(k)["value"]))
    if has("MT.C"):
        macro("CMT", f3(g("MT.C")["value"])); macro("innerMT", f3(g("MT.inner_best_mean")["value"]))
        for k, nm in [("MT.vs.T3 (final)", "MTvsTthree"), ("MT.vs.Pooled ridge 33", "MTvsRidge"), ("MT.vs.Ridge noalt", "MTvsNoalt"),
                      ("MT.vs.Pooled mlp 33", "MTvsMlp")]:
            q = g(k); macro(f"d{nm}", f3(q["value"], True)); macro(f"ci{nm}", fci(q["lo95"], q["hi95"])); macro(f"p{nm}", fp(q["p"]))
            macro(f"cin{nm}", fci(q["lo90"], q["hi90"]))
    if has("D.best9"):
        q = g("D.best9"); macro("dBestNine", f3(q["value"], True)); macro("ciBestNine", fci(q["lo95"], q["hi95"])); macro("pBestNine", fp(q["p"]))
        macro("CbestNine", f3(C("best9"))); macro("Cbest", f3(C("best")))
        for m, nm in [("clin", "Clin"), ("clin_r1", "ClinR"), ("coxnet", "Coxnet"), ("coxnet_r1r2", "CoxnetRR")]:
            macro(f"CW{nm}", f3(C(m))); macro(f"CO{nm}", f3(C(m + "_orig")))
    macro("Cstrict", f3(C("strict"))); macro("CRonly", f3(C("T1"))); macro("CRtwoonly", f3(C("T2")))
    macro("CridgeNorep", f3(C("ridge_norep"))); macro("CmlpNorep", f3(C("mlp_norep")))
    for k, nm in [("S.7.mean C T3", "CsevenFinal"), ("S.99.mean C T3", "CnineFinal"), ("S.31.mean C T3", "CthirtyoneFinal"), ("S.site.mean C T3", "CsiteFinal")]:
        if has(k):
            macro(nm, f3(g(k)["value"]))
    macro("CsiteCoxnet", f3(g("S.site.base.CoxNet multimodal", "Mean")["value"]))
    macro("CsiteClin", f3(g("S.site.base.CoxPH clinical", "Mean")["value"])); macro("CsiteClinR", f3(g("S.site.base.CoxPH clinical + R1", "Mean")["value"]))
    macro("CMetabricSE", f3(g("EXT.os.se33")["value"])); macro("CMetabricRidge", f3(g("EXT.os.ridge")["value"]))
    macro("CMetabricSEdss", f3(g("EXT.dss.se33")["value"])); macro("CMetabricRidgedss", f3(g("EXT.dss.ridge")["value"]))
    macro("CMetabricNoalt", f3(g("EXT.os.noalt")["value"])); macro("CMetabricNoaltdss", f3(g("EXT.dss.noalt")["value"]))
    for ep, sx in [("os", ""), ("dss", "dss")]:
        q = g(f"EXT.{ep}.se33_vs_noalt"); macro(f"dMetabricNoalt{sx}", f3(q["value"], True)); macro(f"ciMetabricNoalt{sx}", fci(q["lo95"], q["hi95"])); macro(f"pMetabricNoalt{sx}", fp(q["p"]))
        q = g(f"EXT.{ep}.se33_vs_ridge"); macro(f"dMetabricRidge{sx}x", f3(q["value"], True)); macro(f"ciMetabricRidge{sx}x", fci(q["lo95"], q["hi95"])); macro(f"pMetabricRidge{sx}x", fp(q["p"]))
    for m, nm in [("Pooled ridge Cox without alterations", "CalNoalt"), ("Pooled ridge Cox, 33 types", "CalRidge"), ("SE-BioPath (final)", "CalFinal")]:
        macro(f"IBS{nm}", f"{g(f'CAL.IBS.{m}')['value']:.3f}"); macro(f"IPA{nm}", f3(g(f"CAL.IPA.{m}")["value"]))
        macro(f"slope{nm}", f"{g(f'CAL.slope.{m}')['value']:.2f}"); macro(f"OE{nm}", f"{g(f'CAL.OE60.{m}')['value']:.2f}"); macro(f"ICI{nm}", f3(g(f"CAL.ICI60.{m}")["value"]))
        if m != "SE-BioPath (final)":
            q = g(f"CAL.dIBS.{m}"); macro(f"dIBS{nm}", f"{q['value']:+.4f}".replace("-", "\\ensuremath{-}")); macro(f"ciIBS{nm}", f"[{q['lo95']:.4f}; {q['hi95']:.4f}]".replace("-", "\\ensuremath{-}"))
    word = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "all five"}
    for cpn, nm in [("Final vs pooled ridge without alterations", "Noalt"), ("Final vs pooled ridge", "Ridge"),
                    ("Final vs no report", "Report"), ("Ridge without vs with alterations", "AltRidge"),
                    ("Pooled ridge vs ridge, no report", "RidgeRep")]:
        qs = M[M["key"].isin([f"S.{sp}.{cpn}" for sp in ["2024", "7", "99", "31", "site"]])]
        if len(qs):
            macro(f"nSplits{nm}", {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(len(qs), str(len(qs))))
            macro(f"nEquiv{nm}", word.get(int((qs["verdict"] == "equivalent").sum()), "?"))
            macro(f"nSup{nm}", word.get(int((qs["verdict"] == "superior").sum()), "?"))
            macro(f"rng{nm}", f"{f3(qs['value'].min(), True)} to {f3(qs['value'].max(), True)}")
            for sp, w in [("2024", "A"), ("7", "B"), ("99", "C"), ("site", "D"), ("31", "E")]:
                k = f"S.{sp}.{cpn}"
                if has(k):
                    q = g(k); macro(f"d{nm}Split{w}", f3(q["value"], True)); macro(f"ci{nm}Split{w}", fci(q["lo95"], q["hi95"]))
                    macro(f"p{nm}Split{w}", fp(q["p"])); macro(f"ge{nm}Split{w}", int(q["ge"]))
    (TEX / "numbers.tex").write_text("% generated by src/results_registry.py from results/report/results_master.csv; do not edit\n"
                                     + "\n".join(mac) + "\n")
    for p in TEX.glob("tab_*.tex"):   # article wording: the deep model is called "the reference network"
        s = p.read_text().replace("SE-BioPath (final)", "Network (final)").replace("SE-BioPath (reference)", "Network (reference)")
        s = s.replace("Report in SE-BioPath", "Report in the network").replace("SE-BioPath", "Network")
        p.write_text(s)
    print("rendered:", sorted(p.name for p in TEX.iterdir()))


if __name__ == "__main__":
    {"build": build, "render": render}[sys.argv[1]]()
