"""Build a BLIND annotation sheet for validating the rule-based report variables (R1) on 100 reports,
and keep the automatic values aside for scoring (r1_validation_score.py).
Sampling: 100 patients from the 11 evaluated cohorts that have reports (none for SKCM), stratified by cohort (9 or 10 each), seed 0.
Usage: python r1_validation_sheet.py -> ../validation_R1/annotation_sheet.csv (to fill by hand) + auto_values.csv (hidden)
"""
import numpy as np, pandas as pd
from text_feats import load_reports, structured, R1_NAMES
import pretrain33 as P

rep = load_reports(); rng = np.random.default_rng(0); rows = []
COH = [c for c in P.TARGETS if c != "SKCM"]          # TCGA-Reports has no SKCM report
per = {c: 9 for c in COH}; per[COH[0]] = 10            # 10 + 10 x 9 = 100
for c in COH:
    pats = sorted({p[:12] for p in pd.read_pickle(f"../data/processed/{c}.pkl")["patients"] if p[:12] in rep.index})
    for p in rng.choice(pats, per[c], replace=False):
        rows.append((c, p))
FIELDS = {"grade": "histologic grade as a number 1-4 (G1/well=1, G2/moderate=2, G3/poor=3, G4/undifferentiated=4); blank if not stated",
          "lvi": "lymphovascular invasion: 1 present, 0 absent; blank if not stated",
          "pni": "perineural invasion: 1 present, 0 absent; blank if not stated",
          "margin_pos": "surgical margin involved by tumour: 1 positive, 0 negative/free; blank if not stated",
          "nodes_pos": "number of lymph nodes with metastasis (integer); blank if no node count",
          "nodes_exam": "number of lymph nodes examined (integer); blank if no node count",
          "size_cm": "largest tumour dimension in cm; blank if not stated",
          "necrosis": "tumour necrosis: 1 present, 0 absent; blank if not stated",
          "extension": "extracapsular / extranodal extension: 1 present, 0 absent; blank if not stated"}
sheet, auto = [], []
for i, (c, p) in enumerate(rows):
    v = dict(zip(R1_NAMES, structured(rep[p])))
    sheet.append(dict(id=i + 1, cohort=c, patient=p, report_text=rep[p], **{f"manual_{k}": "" for k in FIELDS}, annotator_comment=""))
    auto.append(dict(id=i + 1, patient=p, grade=v["grade"], lvi=v["lvi"], pni=v["pni"], margin_pos=v["margin_pos"],
                     nodes_pos=v["nodes_pos"], nodes_ratio=v["nodes_ratio"],
                     size_cm=(np.expm1(v["size_logcm"]) if pd.notna(v["size_logcm"]) else np.nan),
                     necrosis=v["necrosis"], extension=v["extension"]))
pd.DataFrame(sheet).to_csv("../validation_R1/annotation_sheet.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(auto).to_csv("../validation_R1/auto_values_HIDDEN.csv", index=False)
with open("../validation_R1/INSTRUCTIONS.txt", "w") as f:
    f.write("Annotation of 100 pathology reports (blind to the automatic extraction).\n"
            "Fill the columns manual_* from the report text only. Leave blank when the report does not state the item.\n"
            "Use only the diagnostic specimen; ignore later events. Do NOT open auto_values_HIDDEN.csv before finishing.\n\n" +
            "\n".join(f"- manual_{k}: {d}" for k, d in FIELDS.items()) + "\n")
print(pd.DataFrame(sheet).cohort.value_counts().to_dict())
