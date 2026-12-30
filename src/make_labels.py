"""Writes ../results_<EP>/<cohort>/_split.json (time, event, folds, patients) for an endpoint, with the outer folds
of the training scripts (StratifiedKFold(5, shuffle, seed 2024) on the endpoint event, after swap_endpoint).
Usage: python make_labels.py pfs"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from run_cv import swap_endpoint
import pretrain33 as P

ep = sys.argv[1]
for c in P.TARGETS:
    d = pickle.load(open(f"../data/processed/{c}.pkl", "rb"))
    if ep != "os":
        swap_endpoint(d, ep)
    L = d["labels"]; ev = L["os_event"].values
    folds = [te.tolist() for _, te in StratifiedKFold(5, shuffle=True, random_state=P.OUTER_SEED).split(ev, ev)]
    out = Path(f"../results_{ep.upper()}/{c}"); out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(time=L["os_time"].astype(float).tolist(), event=L["os_event"].astype(int).tolist(), folds=folds,
                   patients=list(d["patients"])), open(out / "_split.json", "w"))
    print(c, len(ev), int(ev.sum()))
