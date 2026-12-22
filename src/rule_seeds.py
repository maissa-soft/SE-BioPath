"""Input rule on the four outer-fold seeds (2024, 7, 99, 31), with the reduced but symmetric budget:
  network: in each outer fold, the higher inner C of the published network (two configurations, four modalities)
           and of the same network without alterations (two configurations)  -> 4 candidates;
  ridge:   the higher inner C of the ridge model with and without alterations (7 penalties each) -> 14 candidates.
Writes rule-selected fold files (RULE/net4_seed<s>, RULE/ridge_rule_seed<s>), the choices per fold, and the
repeated-CV statistics of three contrasts (corrected resampled t-test over J = 20 folds, two-stage bootstrap)
to ../results/report/rule_seeds.csv. Also adds published pooled architectures, if available, against the
ridge model without alterations on the main split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import repcv_stats as RC

R = Path("../results")
SRC = {"2024": dict(net="TXT33/T3", net_noalt="REV2_ABL33/M_clinrep_expr", ridge="POOLED/ridge_33", ridge_noalt="REV2_CLINX/ridge_clin_rep_expr"),
       "7": dict(net="TXT33_seed7/T3", net_noalt="REV2_ABL33_seed7/M_clinrep_expr", ridge="POOLED_seed7/ridge_33", ridge_noalt="REV2_CLINX_seed7/ridge_clin_rep_expr"),
       "99": dict(net="TXT33_seed99/T3", net_noalt="REV2_ABL33_seed99/M_clinrep_expr", ridge="POOLED_seed99/ridge_33", ridge_noalt="REV2_CLINX_seed99/ridge_clin_rep_expr"),
       "31": dict(net="REV2_ABL33_seed31/T3", net_noalt="REV2_ABL33_seed31/M_clinrep_expr", ridge="REV2_CLINX_seed31/ridge_full", ridge_noalt="REV2_CLINX_seed31/ridge_clin_rep_expr")}


def inner(d, f):
    o = json.load(open(R / d / f"fold{f}.json"))
    return o.get("inner_best", o.get("info", {}).get("inner_best")), o


def select(a, b, out):
    (R / out).mkdir(parents=True, exist_ok=True); ch = []
    for f in range(5):
        ia, oa = inner(a, f); ib, ob = inner(b, f)
        src = oa if ia >= ib else ob; ch.append("with" if ia >= ib else "without")
        json.dump(dict(variants=dict(P1=src["variants"]["P1"]), inner_best=max(ia, ib), chosen=ch[-1]), open(R / out / f"fold{f}.json", "w"))
    return ch


def main():
    choices = []
    for s, d in SRC.items():
        if not all((R / v / "fold4.json").exists() for v in d.values()):
            print("seed", s, "incomplete"); continue
        cn = select(d["net"], d["net_noalt"], f"RULE/net4_seed{s}")
        cr = select(d["ridge"], d["ridge_noalt"], f"RULE/ridge_rule_seed{s}")
        choices.append(dict(seed=s, network=" ".join(cn), ridge=" ".join(cr)))
    print(pd.DataFrame(choices).to_string())
    RC.RUNS = {s: dict(net=SRC[s]["net"], net_rule=f"RULE/net4_seed{s}", ridge=SRC[s]["ridge"], ridge_rule=f"RULE/ridge_rule_seed{s}",
                       ridge_noalt=SRC[s]["ridge_noalt"]) for s in [c["seed"] for c in choices]}
    RC.CONTRASTS = [("net_rule", "ridge_rule", "Rule-selected network vs rule-selected ridge"),
                    ("net", "ridge_noalt", "Published network vs ridge without alterations"),
                    ("net", "ridge", "Published network vs ridge with the four modalities")]
    out = R / "report" / "rule_seeds.csv"
    orig = pd.DataFrame.to_csv
    pd.DataFrame.to_csv = lambda self, p, **k: orig(self, out if str(p).endswith("repcv_stats.csv") else p, **k)
    RC.main()
    pd.DataFrame.to_csv = orig
    pd.DataFrame(choices).to_csv(R / "report" / "rule_seeds_choice.csv", index=False)


if __name__ == "__main__":
    main()
