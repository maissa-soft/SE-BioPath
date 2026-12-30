"""27 - Light per-cohort OOF files for a TXT33 variant (no data loading): results/TXT33/<V>/{P1,P2}/<C>.json and baselines."""
import json, sys
from pathlib import Path
import numpy as np
from lifelines.utils import concordance_index as ci
from pretrain33 import TARGETS
import os
EP = os.environ.get("EP", "os")
R = Path("../results/TXT33" + ("" if EP == "os" else "_" + EP.upper()))
BASE = "../results" if EP == "os" else "../results_DSS"
for v in sys.argv[1:]:
    F = [json.load(open(R / v / f"fold{f}.json")) for f in range(5)]
    print(v, "inner", round(np.mean([f["inner_best"] for f in F]), 4))
    for m in [k for k in ["P1", "P2"] if k in F[0]["variants"]]:
        d = R / v / m; d.mkdir(exist_ok=True); ms = []
        for c in TARGETS:
            n = len(json.load(open(f"{BASE}/{c}/_split.json"))["time"]); r = [None] * n
            for f in F:
                for i, x in zip(f["variants"][m][c]["test_idx"], f["variants"][m][c]["risk"]): r[i] = x
            cs = [f["variants"][m][c]["cindex"] for f in F]; ms.append(np.mean(cs))
            json.dump(dict(oof_risk=r, mean=float(np.mean(cs))), open(d / f"{c}.json", "w"))
        print(" ", m, " ".join(f"{c}={x:.3f}" for c, x in zip(TARGETS, ms)), f"| mean {np.mean(ms):.4f}")
B = [json.load(open(R / "baselines" / f"fold{f}.json")) for f in range(5)] if (R / "baselines" / "fold4.json").exists() else []
if B:
    names = list(B[0]["BRCA"]["risks"]); d = R / "baselines"; out = {k: [] for k in names}
    for c in TARGETS:
        s = json.load(open(f"{BASE}/{c}/_split.json")); t, e = np.array(s["time"]), np.array(s["event"]); n = len(t)
        for k in names:
            r = [None] * n; cs = []
            for b in B:
                te = np.array(b[c]["test_idx"]); rr = np.array(b[c]["risks"][k])
                for i, x in zip(te, rr): r[i] = float(x)
                cs.append(ci(t[te], -rr, e[te]))
            out[k].append(np.mean(cs)); (d / c).mkdir(exist_ok=True)
            json.dump(dict(oof_risk=r), open(d / c / f"{k.replace(' ', '_')}.json", "w"))
    for k in names:
        print(f"  {k:30s}", " ".join(f"{x:.3f}" for x in out[k]), f"| mean {np.mean(out[k]):.4f}")
