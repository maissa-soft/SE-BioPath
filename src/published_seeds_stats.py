"""Published pooled architectures over the four outer-fold seeds: corrected resampled t-test (J = 5 x seeds) and
two-stage bootstrap, as repcv_stats. -> ../results/report/published_seeds.csv"""
from pathlib import Path
import pandas as pd
import repcv_stats as RC
from rule_seeds import SRC
R = Path("../results")
runs = {}
for s, d in SRC.items():
    pre = "PUBLISHED" if s == "2024" else f"PUBLISHED_seed{s}"
    runs[s] = dict(net=d["net"], ridge=d["ridge"], ridge_noalt=d["ridge_noalt"],
                   **{a: f"{pre}/{a}" for a in ["pasnet", "snn", "multisurv"]})
RC.RUNS = runs
RC.CONTRASTS = []
for a, nm in [("multisurv", "MultiSurv"), ("pasnet", "Cox-PASNet"), ("snn", "SNN")]:
    RC.CONTRASTS += [(a, "ridge_noalt", f"{nm} vs ridge without alterations"), (a, "ridge", f"{nm} vs ridge with the four modalities"),
                     ("net", a, f"Network vs {nm}")]
out = R / "report" / "published_seeds.csv"
orig = pd.DataFrame.to_csv
pd.DataFrame.to_csv = lambda self, p, **k: orig(self, out if str(p).endswith("repcv_stats.csv") else p, **k)
RC.main()
