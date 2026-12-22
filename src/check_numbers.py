"""Audit of the numbers written literally in the article (not generated): every decimal number of the form 0.xxx
in article.tex (bibliography excluded) is looked up in results_master.csv (value, lo95, hi95, after rounding to the
same number of decimals, sign ignored). Output: ../results/report/number_audit.csv and a summary on stdout.
Usage: python check_numbers.py /home/claude/w/tex/article.tex
"""
import re
import sys

import numpy as np
import pandas as pd

tex = open(sys.argv[1]).read()
tex = tex[:tex.find("\\begin{thebibliography}")] if "\\begin{thebibliography}" in tex else tex
M = pd.read_csv("../results/report/results_master.csv")
vals = pd.concat([M[c] for c in ["value", "lo95", "hi95"] if c in M]).dropna().abs().values
rows = []
for ln, line in enumerate(tex.split("\n"), 1):
    if line.lstrip().startswith("%"):
        continue
    for m in re.finditer(r"(?<![\d.])0\.(\d{2,4})(?!\d)", line):
        x = float(m.group(0)); d = len(m.group(1))
        hit = bool(np.any(np.round(vals, d) == round(x, d)))
        rows.append(dict(line=ln, number=m.group(0), in_master=hit, context=line[max(0, m.start() - 70):m.end() + 30]))
df = pd.DataFrame(rows)
df.to_csv("../results/report/number_audit.csv", index=False)
print(f"{len(df)} literal numbers; found in master: {df.in_master.sum()}; not found: {(~df.in_master).sum()}")
