"""Finer rule-based extraction of prognostic pathology fields (R1x), complementing R1 (text_feats.structured).
Same leak-filtered OCR text; no label is used. NaN = not mentioned (handled by missing flags downstream).
Fields (cancer-specific ones are simply NaN in other cancers):
  myo_half      myometrial invasion >= 50% (1) / < 50% (0)                         [UCEC]
  pleural       visceral pleural invasion present / absent                          [LUAD, LUSC]
  fibrosis      cirrhosis or advanced fibrosis (Ishak 5-6 / METAVIR F4 / 'cirrhosis') [LIHC]
  satellite     satellite nodules / multiple tumour nodules present / absent         [LIHC, lung]
  muscularis    invasion into or through muscularis propria / detrusor present/absent [BLCA, STAD, COADREAD]
  serosa        serosal / visceral peritoneum / omental involvement present/absent    [OV, STAD, COADREAD, UCEC]
  parametrium   parametrial involvement present / absent                              [CESC, UCEC]
  cx_stroma     cervical stromal involvement present / absent                         [UCEC]
  depth_mm      depth of invasion, log(1 + mm)                                       [CESC, HNSC, UCEC]
  mitotic       Nottingham mitotic score 1-3                                         [BRCA]
  n_examined    number of lymph nodes examined, log(1 + n)
  margin_mm     closest margin distance, log(1 + mm)
  deposits      tumour deposits present / absent                                    [COADREAD]
  multifocal    multifocal / multicentric tumour present / absent
"""
import re
import numpy as np
from text_feats import _presence

R1X_NAMES = ["myo_half", "pleural", "fibrosis", "satellite", "muscularis", "serosa", "parametrium", "cx_stroma",
             "depth_mm", "mitotic", "n_examined", "margin_mm", "deposits", "multifocal"]


def _num_mm(s, unit):
    v = float(s)
    return v * 10 if unit == "cm" else v


def structured_ext(text):
    t = text.lower()
    # myometrial invasion: explicit percentage, fraction or "less/more than half"
    myo = np.nan
    m = re.search(r"myometri\w*[^.;\n]{0,60}?(\d{1,3})\s*%", t) or re.search(r"(\d{1,3})\s*%[^.;\n]{0,40}?myometri", t)
    if m and 0 <= int(m.group(1)) <= 100:
        myo = float(int(m.group(1)) >= 50)
    else:
        m = re.search(r"invad\w*\s+(\d+(?:\.\d)?)\s*(mm|cm)[^.;\n]{0,40}?(?:of|into|in)\s+(?:a|the)?\s*(\d+(?:\.\d)?)\s*(mm|cm)[^.;\n]{0,20}myometri", t)
        if m:
            a, b = _num_mm(m.group(1), m.group(2)), _num_mm(m.group(3), m.group(4))
            if b > 0 and a <= b:
                myo = float(a / b >= 0.5)
        elif re.search(r"(outer half|more than (one-?)?half|greater than (50%|one-?half)|>\s*50\s*%|deep myometrial|full thickness)[^.;\n]{0,40}myometri|myometri\w*[^.;\n]{0,40}(outer half|more than (one-?)?half|greater than (50%|one-?half)|>\s*50\s*%)", t):
            myo = 1.0
        elif re.search(r"(inner half|less than (one-?)?half|less than 50%|<\s*50\s*%|superficial)[^.;\n]{0,40}myometri|myometri\w*[^.;\n]{0,40}(inner half|less than (one-?)?half|less than 50%|<\s*50\s*%)|no myometrial invasion|confined to (the )?endometrium", t):
            myo = 0.0
    if np.isnan(myo):                                   # generic: invasion depth and wall thickness near 'myometri'
        for mm in re.finditer(r"myometri", t):
            w = t[max(0, mm.start() - 150): mm.start() + 120]
            if re.search(r"more than (1/2|one half|half)|entire (myometrial )?thickness|full[- ]thickness|through the (entire )?myometrium|outer (1/2|half)", w):
                myo = 1.0; break
            if re.search(r"less than (1/2|one half|half)|inner (1/2|half)", w):
                myo = 0.0; break
            v = [(_num_mm(x, u)) for x, u in re.findall(r"(\d{1,2}(?:\.\d{1,2})?)\s*(mm|cm)", w)]
            if len(v) >= 2 and 0 < v[0] <= v[1] <= 60:
                myo = float(v[0] / v[1] >= 0.5); break
    pleural = _presence(t, r"(visceral\s+)?pleura\w*\s+(surface\s+)?(invasion|involvement)")
    if np.isnan(pleural) and re.search(r"pleura\w*\s+(is\s+)?(not\s+involved|uninvolved|free of tumou?r|intact)", t):
        pleural = 0.0
    fib = np.nan
    NEG = r"non-?cirrhotic|cirrho\w*\s*[:\-]?\s*(no|absent|not (seen|identified|present))\b|(no|without|negative for|absence of)\s+(\w+\s){0,4}?cirrho|no (significant |evidence of )?(bridging )?fibrosis"
    m = re.search(r"(ishak|fibrosis|stage)[^.;\n]{0,30}?\b(\d)(?:\s*-\s*\d)?\s*(?:/|of|out of)\s*(6|4)\b", t)
    if m:
        fib = float((int(m.group(2)) >= 5) if m.group(3) == "6" else (int(m.group(2)) >= 4))
    elif re.search(r"cirrho", t) and not re.search(NEG, t):
        fib = 1.0
    elif re.search(NEG, t):
        fib = 0.0
    sat = _presence(t, r"(satellite\s+(nodules?|lesions?|tumou?rs?)|intrapulmonary metastas\w*)")
    mus = _presence(t, r"(muscularis\s+propria|detrusor\s+muscle|muscularis)")
    if re.search(r"(invad\w*|extend\w*|infiltrat\w*)\s+(into|through)\s+(the\s+)?(muscularis propria|detrusor|muscularis)", t):
        mus = 1.0
    ser = _presence(t, r"(serosa\w*|visceral peritoneum|omentum|omental)\s*(surface\s+)?(involvement|invasion|implants?|metasta\w*)?")
    par = _presence(t, r"parametri\w*\s*(tissue\s+|soft tissue\s+)?(involvement|invasion|extension)?")
    cxs = _presence(t, r"cervical\s+stroma\w*\s*(involvement|invasion)?")
    depth = np.nan
    m = re.search(r"depth of (stromal\s+)?invasion[^.;\n]{0,25}?(\d{1,2}(?:\.\d{1,2})?)\s*(mm|cm)", t)
    if m:
        d = _num_mm(m.group(2), m.group(3))
        if 0 < d <= 80:
            depth = np.log1p(d)
    mit = np.nan
    m = re.search(r"mitotic\s+(rate|count|score|activity|index)?[^.;\n]{0,20}?(?:score\s*)?(?:=|:)?\s*\(?([1-3])\b(?!\s*(?:/|per)\s*\d{2})", t)
    if m:
        mit = float(m.group(2))
    nex = np.nan
    m = re.search(r"(\d{1,2})\s+(?:\w+\s){0,2}?(?:regional\s+)?lymph\s*nodes?\s+(?:were\s+)?examined|lymph\s*nodes?\s+examined[:\s]*(\d{1,2})|(?:number of\s+)?(?:regional\s+)?lymph\s*nodes?\s+(?:examined|identified|recovered)[^.;\n]{0,10}?(\d{1,2})", t)
    if m:
        n = int([g for g in m.groups() if g][0])
        if 0 < n <= 90:
            nex = np.log1p(n)
    else:
        tot = [int(b) for a, b in re.findall(r"(\d{1,2})\s*(?:/|of|out of)\s*(\d{1,2})\s*(?:\w+\s){0,3}?(?:lymph\s*)?nodes?", t)
               if 0 <= int(a) <= int(b) <= 80 and int(b) > 0]
        if tot:
            nex = np.log1p(sum(tot))
    mar = np.nan
    m = re.search(r"(?:closest|nearest)\s+(?:\w+\s){0,3}?margin[^.;\n]{0,40}?(\d{1,2}(?:\.\d{1,2})?)\s*(mm|cm)", t) or \
        re.search(r"(\d{1,2}(?:\.\d{1,2})?)\s*(mm|cm)\s+(?:from|to)\s+(?:the\s+)?(?:closest|nearest)?\s*(?:\w+\s){0,3}?margin", t)
    if m:
        d = _num_mm(m.group(1), m.group(2))
        if 0 <= d <= 100:
            mar = np.log1p(d)
    dep = _presence(t, r"tumou?r\s+deposits?")
    mul = _presence(t, r"(multifocal|multicentric|multiple foci)")
    if np.isnan(mul) and re.search(r"\b(multifocal|multicentric)\b", t) and not re.search(r"(not|no)\s+(multifocal|multicentric)", t):
        mul = 1.0
    return [myo, pleural, fib, sat, mus, ser, par, cxs, depth, mit, nex, mar, dep, mul]
