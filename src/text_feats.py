"""
25 - Pathology report features (TCGA-Reports, Kefeli et al. 2024).
R1: rule-based structured variables (+ missing indicators); R2: TF-IDF (1-2 grams) -> 64-d SVD, fitted on training reports.
Sentences mentioning death / autopsy are removed first (leakage guard).
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

LEAK = re.compile(r"[^.]*\b(deceased|expired|autopsy|died|death)\b[^.]*\.?", re.I)
# sensitivity analysis (env LEAK_STRICT=1): also drop every sentence mentioning treatment, recurrence, follow-up,
# addenda or prior procedures, i.e. any text that could post-date the diagnostic specimen
import os
LEAK_STRICT = re.compile(r"[^.]*\b(recurren\w*|relaps\w*|progress\w*|chemo\w*|radiat\w*|radiother\w*|irradiat\w*|neoadjuvant|adjuvant|treatment|therapy|addend\w*|follow[- ]?up|previous|prior|metasta\w*\s+recurrence)\b[^.]*\.?", re.I)
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 3, "1": 1, "2": 2, "3": 3, "4": 3}
R1_NAMES = ["grade", "lvi", "pni", "margin_pos", "nodes_pos", "nodes_ratio", "size_logcm", "necrosis", "extension"]


@lru_cache(maxsize=1)
def load_reports(path="../data/reports/TCGA_Reports.csv"):
    path = os.environ.get("REPORTS_CSV", path)   # rev30: placeholder reports for no-report models (see bench_linear.py)
    d = pd.read_csv(path)
    d["pid"] = d["patient_filename"].str[:12]
    d["text"] = d["text"].fillna("").map(lambda s: LEAK.sub(" ", s))
    if os.environ.get("LEAK_STRICT") == "1":
        d["text"] = d["text"].map(lambda s: LEAK_STRICT.sub(" ", s))
    return d.drop_duplicates("pid").set_index("pid")["text"]


def _presence(t, pat):
    """1 if '<pat> ... present/identified/seen', 0 if 'not identified/absent/negative/no <pat>', else NaN."""
    neg = re.search(rf"(no|without|negative for)\s+(evidence of\s+)?[\w\s/-]{{0,15}}{pat}|{pat}[^.;\n]{{0,40}}?(not identified|not seen|absent|negative|none|not present)", t)
    pos = re.search(rf"{pat}[^.;\n]{{0,40}}?(present|identified|seen|positive|extensive|focal)", t)
    if pos and not (neg and neg.start() <= pos.start() + 5):
        return 1.0
    if neg:
        return 0.0
    return np.nan


def structured(text):
    t = text.lower()
    g = re.search(r"(?:histologic|nuclear|nottingham|figo|fuhrman|tumor|overall)?\s*grade[:\s]*(?:\w+\s){0,2}?\(?\b(iv|iii|ii|i|[1-4])\b", t)
    grade = ROMAN.get(g.group(1)) if g else np.nan
    if np.isnan(grade) if isinstance(grade, float) else False:
        pass
    if g is None:
        if "poorly differentiated" in t or "undifferentiated" in t:
            grade = 3
        elif "moderately differentiated" in t:
            grade = 2
        elif "well differentiated" in t:
            grade = 1
    lvi = _presence(t, r"(lympho-?vascular|angiolymphatic|vascular|lymphatic)\s+(space\s+)?invasion")
    pni = _presence(t, r"peri-?neural\s+invasion")
    mpos = re.search(r"margins?[^.;\n]{0,40}?(positive|involved|transected|at the inked)", t)
    mneg = re.search(r"margins?[^.;\n]{0,40}?(negative|free|uninvolved|clear|not involved)", t)
    margin = 1.0 if mpos else (0.0 if mneg else np.nan)
    pos, tot = [], []
    for a, b in re.findall(r"(\d{1,2})\s*(?:/|of|out of)\s*(\d{1,2})\s*(?:\w+\s){0,3}?(?:lymph\s*)?nodes?", t):
        a, b = int(a), int(b)
        if 0 <= a <= b <= 80 and b > 0:
            pos.append(a); tot.append(b)
    if not pos:                                   # 'lymph nodes ... (2/15)' or '... 2 of 15'
        for m in re.finditer(r"lymph\s*nodes?", t):
            w = t[m.start(): m.start() + 120]
            q = re.search(r"\(?(\d{1,2})\s*(?:/|of|out of)\s*(\d{1,2})\)?", w)
            if q and 0 <= int(q.group(1)) <= int(q.group(2)) <= 80 and int(q.group(2)) > 0:
                pos.append(int(q.group(1))); tot.append(int(q.group(2)))
    if re.search(r"(\d{1,2})\s+(?:\w+\s){0,2}lymph nodes?[^.;]{0,30}negative", t) and not pos:
        pos, tot = [0], [1]
    npos = float(sum(pos)) if pos else np.nan
    nratio = float(sum(pos) / max(sum(tot), 1)) if pos else np.nan
    sizes = [float(x) for x in re.findall(r"(\d{1,2}(?:\.\d)?)\s*(?:x\s*\d{1,2}(?:\.\d)?\s*)*cm", t) if 0 < float(x) <= 40]
    size = np.log1p(max(sizes)) if sizes else np.nan
    nec = _presence(t, r"necrosis")
    ext = _presence(t, r"(extracapsular|extranodal|extra-?capsular)\s+extension")
    return [grade, lvi, pni, margin, npos, nratio, size, nec, ext]


class ReportFeaturizer:
    def __init__(self, use_r1=True, use_r2=True, use_lm=False, n_svd=64, n_lm=32, use_r1x=False):
        self.use_r1, self.use_r2, self.use_lm, self.n_svd, self.n_lm = use_r1, use_r2, use_lm, n_svd, n_lm
        self.use_r1x = use_r1x                      # finer cancer-specific fields (text_feats_ext.py)
        if use_lm:                                    # PubMedBERT report embeddings (report_lm.py), label-free
            z = np.load("../data/reports/report_lm_pubmedbert.npz")
            self.lm = dict(zip(z["pids"].tolist(), z["emb"]))
        self.rep = load_reports()
        self.cache = {}

    def _r1(self, pid):
        if pid not in self.cache:
            n = len(R1_NAMES)
            if self.use_r1x:
                from text_feats_ext import structured_ext, R1X_NAMES
                n += len(R1X_NAMES)
                self.cache[pid] = (structured(self.rep[pid]) + structured_ext(self.rep[pid])) if pid in self.rep.index else [np.nan] * n
            else:
                self.cache[pid] = structured(self.rep[pid]) if pid in self.rep.index else [np.nan] * n
        return self.cache[pid]

    def fit(self, pids):
        pids = list(pids)
        has = [p for p in pids if p in self.rep.index]
        if self.use_r1:
            X = np.array([self._r1(p) for p in pids], float)
            self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
            self.mu = np.nan_to_num(self.mu); self.sd = np.where(np.isfinite(self.sd), self.sd, 1)
        if self.use_r2:
            self.tf = TfidfVectorizer(ngram_range=(1, 2), min_df=10, max_features=20000, sublinear_tf=True,
                                      stop_words="english", token_pattern=r"(?u)\b[a-z][a-z]+\b")
            T = self.tf.fit_transform(self.rep.loc[has].str.lower())
            self.svd = TruncatedSVD(self.n_svd, random_state=0).fit(T)
            Z = self.svd.transform(T); self.zmu, self.zsd = Z.mean(0), Z.std(0) + 1e-6
        if self.use_lm:                               # PCA fitted on the training reports only
            from sklearn.decomposition import PCA
            E = np.stack([self.lm[p] for p in has if p in self.lm])
            self.pca = PCA(self.n_lm, random_state=0).fit(E)
            Q = self.pca.transform(E); self.qmu, self.qsd = Q.mean(0), Q.std(0) + 1e-6
        return self

    def transform(self, pids):
        pids = list(pids); has = np.array([p in self.rep.index for p in pids])
        parts = [(~has).astype(np.float32)[:, None]]                       # report absent
        if self.use_r1:
            X = np.array([self._r1(p) for p in pids], float)
            miss = np.isnan(X)
            parts += [np.nan_to_num((X - self.mu) / self.sd).clip(-5, 5) * ~miss, (miss & has[:, None]).astype(float)]
        if self.use_r2:
            Z = np.zeros((len(pids), self.n_svd))
            if has.any():
                Z[has] = (self.svd.transform(self.tf.transform(self.rep.loc[np.array(pids)[has]].str.lower())) - self.zmu) / self.zsd
            parts.append(Z.clip(-5, 5))
        if self.use_lm:
            Q = np.zeros((len(pids), self.n_lm))
            hl = np.array([p in self.lm for p in pids])
            if hl.any():
                Q[hl] = (self.pca.transform(np.stack([self.lm[p] for p in np.array(pids)[hl]])) - self.qmu) / self.qsd
            parts.append(Q.clip(-5, 5))
        return np.concatenate(parts, 1).astype(np.float32)
