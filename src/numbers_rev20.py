"""Macros for the revision-20 analyses (rule-consistent selection, alternative metrics, re-specified clinical Cox,
clinical-only pooling) -> /home/claude/w/tex/generated/numbers_rev20.tex"""
import pandas as pd, numpy as np
R = "../results/report/"
def f3(x, s=False):
    v = f"{x:+.3f}" if s else f"{x:.3f}"
    return v.replace("-", "\\ensuremath{-}")
def ci(a, b): return f"[{f3(a)}; {f3(b)}]"
def fp(p): return "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"
M = []
def mac(n, v): M.append(f"\\newcommand{{\\{n}}}{{{v}}}")
r = pd.read_csv(R + "rule_select.csv").set_index("key")
mac("CNetRule", f3(r.loc["RULE.C.net", "value"]))
for k, n in [("RULE.net-RidgeNoalt", "Rule"), ("RULE.net-Pooled ridge 33", "RuleVsFull"), ("RULE.net-T3 (final)", "RuleVsNet")]:
    q = r.loc[k]; mac(f"d{n}", f3(q.value, True)); mac(f"ci{n}", ci(q.lo95, q.hi95)); mac(f"p{n}", fp(q.p)); mac(f"cin{n}", ci(q.lo90, q.hi90))
ch = pd.read_csv(R + "rule_select_choice.csv"); mac("nRuleNoalt", int((ch.chosen == "grid, no alterations").sum()))
m = pd.read_csv(R + "metrics_alt.csv").set_index("key")
names = {"report": "Rep", "report_ridge": "RepRidge", "rule": "Rule", "sameinputs": "Same"}
for k, n in names.items():
    for met, mn in [("harrell", "H"), ("uno", "U"), ("auc36", "A")]:
        q = m.loc[f"MET.d.{k}.{met}"]
        mac(f"met{n}{mn}", f3(q.unweighted, True)); mac(f"metci{n}{mn}", ci(q.u_lo, q.u_hi))
        mac(f"metw{n}{mn}", f3(q.weighted, True)); mac(f"metwci{n}{mn}", ci(q.w_lo, q.w_hi))
for mod, n in [("net", "UnoNet"), ("ridge_noalt", "UnoRidgeNoalt"), ("net_rule", "UnoNetRule"), ("ridge", "UnoRidge"), ("coxnet", "UnoCoxnet")]:
    mac(n, f3(m.loc[f"MET.uno.{mod}", "unweighted"])); mac("AUC" + n[3:], f3(m.loc[f"MET.auc36.{mod}", "unweighted"]))
a = pd.read_csv(R + "agestage2.csv").pivot(index="cohort", columns="model", values="C")
mac("CagestageNew", f3(a["age_stage"].mean())); mac("CstageOnly", f3(a["stage"].mean()))
mac("CagestageNewCESC", f3(a.loc["CESC", "age_stage"])); mac("CstageOnlyCESC", f3(a.loc["CESC", "stage"]))
mac("CstageOnlyHNSC", f3(a.loc["HNSC", "stage"])); mac("CagestageNewHNSC", f3(a.loc["HNSC", "age_stage"]))
c = pd.read_csv(R + "rev17_contrasts.csv").set_index("key")
if "R17.Pool12linClin-PerCohortLinClin" in c.index:
    q = c.loc["R17.Pool12linClin-PerCohortLinClin"]; mac("dPoolClin", f3(q.value, True)); mac("ciPoolClin", ci(q.lo95, q.hi95))
    mac("CPoolClinTwelve", f3(c.loc["R17.C.Pool12linClin", "value"])); mac("CPerCohortClin", f3(c.loc["R17.C.PerCohortLinClin", "value"]))
open("/home/claude/w/tex/generated/numbers_rev20.tex", "w").write("\n".join(M) + "\n"); print("\n".join(M))

# ---- revision 26: input rule over four seeds, published pooled architectures
import os
if os.path.exists(R + "rule_seeds.csv"):
    q = pd.read_csv(R + "rule_seeds.csv").set_index("contrast")
    for lab, n in [("Rule-selected network vs rule-selected ridge", "RuleSeeds"), ("Published network vs ridge without alterations", "NetNoaltSeeds"),
                   ("Published network vs ridge with the four modalities", "NetFullSeeds")]:
        x = q.loc[lab]; mac(f"d{n}", f3(x["diff"], True)); mac(f"ci{n}", ci(x.lo95, x.hi95)); mac(f"p{n}", fp(x.p))
    chs = pd.read_csv(R + "rule_seeds_choice.csv")
    mac("nRuleSeedsNoalt", sum(v.split().count("without") for v in chs.network)); mac("nRuleSeedsFolds", 5 * len(chs))
if os.path.exists(R + "published_eval.csv"):
    q = pd.read_csv(R + "published_eval.csv").set_index("key")
    for a, n in [("pasnet", "Pasnet"), ("snn", "Snn"), ("multisurv", "Multisurv")]:
        mac(f"C{n}", f3(q.loc[f"PUB.C.{a}", "value"]))
        for k, s in [("net", "Net"), ("ridge", "Ridge"), ("noalt", "Noalt")]:
            x = q.loc[f"PUB.{a}.{k}"]; mac(f"d{n}{s}", f3(x.value, True)); mac(f"ci{n}{s}", ci(x.lo95, x.hi95)); mac(f"p{n}{s}", fp(x.p))
if os.path.exists(R + "published_seeds.csv"):
    q = pd.read_csv(R + "published_seeds.csv").set_index("contrast")
    for nm, n in [("MultiSurv", "Multisurv"), ("Cox-PASNet", "Pasnet"), ("SNN", "Snn")]:
        for lab, s in [(f"{nm} vs ridge without alterations", "NoaltSeeds"), (f"{nm} vs ridge with the four modalities", "RidgeSeeds"), (f"Network vs {nm}", "NetSeeds")]:
            if lab in q.index:
                x = q.loc[lab]; mac(f"d{n}{s}", f3(x["diff"], True)); mac(f"ci{n}{s}", ci(x.lo95, x.hi95)); mac(f"p{n}{s}", fp(x.p)); mac(f"J{n}{s}", int(x.J))
open("/home/claude/w/tex/generated/numbers_rev20.tex", "w").write("\n".join(M) + "\n")
