"""Score the rule-based R1 extraction against the manual annotation (r1_validation_sheet.py).
Per field: n_manual (reports where the item is stated), n_auto (reports where R1 returns a value),
precision = correct / n_auto, recall = correct / n_manual, with Wilson 95% intervals.
Correct: same value (binary, grade, node counts); |size difference| <= 0.2 cm; node ratio within 0.01.
Usage: python r1_validation_score.py [annotated_csv] -> ../validation_R1/r1_validation_results.csv
"""
import sys, numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
man = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../validation_R1/annotation_sheet.csv")
auto = pd.read_csv("../validation_R1/auto_values_HIDDEN.csv").set_index("id")
man = man.set_index("id")
num = lambda s: pd.to_numeric(s, errors="coerce")
M = pd.DataFrame({k: num(man[f"manual_{k}"]) for k in ["grade", "lvi", "pni", "margin_pos", "nodes_pos", "nodes_exam", "size_cm", "necrosis", "extension"]})
M["nodes_ratio"] = M.nodes_pos / M.nodes_exam.where(M.nodes_exam > 0)
rows = []
for k in ["grade", "lvi", "pni", "margin_pos", "nodes_pos", "nodes_ratio", "size_cm", "necrosis", "extension"]:
    a, m = auto[k], M[k].reindex(auto.index)
    both = a.notna() & m.notna()
    tol = 0.2 if k == "size_cm" else (0.01 if k == "nodes_ratio" else 1e-9)
    correct = int(((a - m).abs() <= tol)[both].sum())
    n_auto, n_man = int(a.notna().sum()), int(m.notna().sum())
    pr = correct / n_auto if n_auto else np.nan; rc = correct / n_man if n_man else np.nan
    plo, phi = proportion_confint(correct, n_auto, method="wilson") if n_auto else (np.nan, np.nan)
    rlo, rhi = proportion_confint(correct, n_man, method="wilson") if n_man else (np.nan, np.nan)
    rows.append(dict(field=k, n_manual=n_man, n_auto=n_auto, correct=correct, precision=pr, precision_lo=plo, precision_hi=phi,
                     recall=rc, recall_lo=rlo, recall_hi=rhi, false_positive_auto=int((a.notna() & m.isna()).sum())))
out = pd.DataFrame(rows).round(3); print(out.to_string(index=False))
out.to_csv("../validation_R1/r1_validation_results.csv", index=False)
