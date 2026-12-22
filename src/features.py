"""
03 - Featurizer ajusté UNIQUEMENT sur le pli d'entraînement (fit) puis appliqué au test (transform).

Expression : log2(RSEM+1) (déjà fait) -> gènes Hallmark présents + R gènes résiduels (top variance du train,
             hors Hallmark) -> z-score PAR GÈNE (moyenne/écart-type du train).
Altérations: gènes des 10 voies Sanchez-Vega + top-K gènes les plus mutés du train ; pour chaque gène,
             colonnes [mut, amp(GISTIC=+2), del(GISTIC=-2)] gardées si fréquence train >= 1 %.
             + 5 scores d'instabilité génomique (TMB, MSI x2, aneuploïdie, FGA) imputés/z-scorés sur le train.
Clinique   : variable retirée si > 40 % de NaN dans le train ; numériques : médiane + standardisation (train) ;
             catégorielles : modalités vues >= 5 fois dans le train, sinon 'rare' ; NaN -> modalité 'missing'.
"""
import numpy as np
import pandas as pd

NAN_THRESHOLD = 0.40
N_RESIDUAL_GENES = 500
TOP_K_MUT = 50
N_PC = 4
# Pre-specified "core" clinical set: established prognostic factors available at diagnosis.
CORE_CLINICAL = {"age", "stage", "grade", "histology", "T", "N", "M", "ER", "PR", "HER2", "sex", "sample_type"}


class FoldFeaturizer:
    def __init__(self, data, n_residual=N_RESIDUAL_GENES, top_k_mut=TOP_K_MUT, nan_threshold=NAN_THRESHOLD,
                 expr_gene_sets="hallmark", clinical_set="core", n_pc=N_PC, random_seed=None):
        self.d = data
        self.n_residual, self.top_k_mut, self.nan_thr = n_residual, top_k_mut, nan_threshold
        self.expr_gene_sets = expr_gene_sets
        self.clinical_set, self.n_pc = clinical_set, n_pc
        self.random_seed = random_seed      # ablation: gene sets of identical sizes filled with random genes

    # ------------------------------------------------------------------ fit
    def fit(self, idx):
        d = self.d
        ex = d["expr"].iloc[idx]
        # --- expression tokens
        gs = d["hallmark"]
        avail = set(ex.columns)
        sd = ex.std(axis=0)
        expressed = set(sd.index[sd > 1e-3])
        self.expr_sets = {k.replace("HALLMARK_", ""): [g for g in v if g in avail and g in expressed] for k, v in gs.items()}
        self.expr_sets = {k: v for k, v in self.expr_sets.items() if len(v) >= 5}
        in_sets = set(g for v in self.expr_sets.values() for g in v)
        resid = sd.drop(labels=list(in_sets), errors="ignore").sort_values(ascending=False)
        self.expr_sets["RESIDUAL_TOPVAR"] = list(resid.index[: self.n_residual])
        if self.random_seed is not None:
            rng = np.random.default_rng(self.random_seed)
            pool = np.array(sorted(expressed))
            self.expr_sets = {k: list(rng.choice(pool, len(v), replace=False)) for k, v in self.expr_sets.items()}
        self.expr_genes = sorted(set(g for v in self.expr_sets.values() for g in v))
        self.e_mu = ex[self.expr_genes].mean(0)
        self.e_sd = ex[self.expr_genes].std(0).replace(0, 1.0)
        gpos = {g: i for i, g in enumerate(self.expr_genes)}
        self.expr_idx = {k: np.array([gpos[g] for g in v]) for k, v in self.expr_sets.items()}
        # pathway-activity tokens: n_pc principal components per gene set (PCA fitted on the training fold)
        from sklearn.decomposition import PCA
        Z = ((ex[self.expr_genes] - self.e_mu) / self.e_sd).clip(-6, 6).to_numpy(np.float32)
        self.pcas, self.pc_idx, c = {}, {}, 0
        for k, ix in self.expr_idx.items():
            p = min(self.n_pc, len(ix))
            self.pcas[k] = PCA(p, random_state=0).fit(Z[:, ix])
            self.pc_sd = getattr(self, "pc_sd", {})
            self.pc_sd[k] = self.pcas[k].transform(Z[:, ix]).std(0) + 1e-6
            self.pc_idx[k] = np.arange(c, c + p); c += p
        self.n_pc_total = c

        # --- alteration tokens
        mut, cna = d["mut"].iloc[idx], d["cna"].iloc[idx]
        sv = d["sanchez_vega"]
        sv_genes = set(g for v in sv.values() for g in v)
        freq = mut.mean(0).sort_values(ascending=False)
        top = [g for g in freq.index if g not in sv_genes and freq[g] >= 0.02][: self.top_k_mut]
        cols = []                                   # (token, gene, kind)
        def add(token, g):
            if g in mut.columns and mut[g].mean() >= 0.01: cols.append((token, g, "mut"))
            if g in cna.columns:
                if (cna[g] >= 2).mean() >= 0.01: cols.append((token, g, "amp"))
                if (cna[g] <= -2).mean() >= 0.01: cols.append((token, g, "del"))
        for p, genes in sv.items():
            for g in genes: add(p, g)
        for g in top: add("RECURRENT_TOPK", g)
        self.alt_cols = cols
        inst = d["instab"].iloc[idx]
        self.i_med = inst.median()
        filled = inst.fillna(self.i_med)
        self.i_mu, self.i_sd = filled.mean(), filled.std().replace(0, 1.0)
        tokens = list(dict.fromkeys([c[0] for c in cols])) + ["GENOMIC_INSTABILITY"]
        self.alt_idx = {t: np.array([i for i, c in enumerate(cols) if c[0] == t]) for t in tokens[:-1]}
        self.alt_idx["GENOMIC_INSTABILITY"] = np.arange(len(cols), len(cols) + inst.shape[1])
        self.alt_idx = {k: v for k, v in self.alt_idx.items() if len(v) > 0}

        # --- clinical
        cl = d["clin"].iloc[idx]
        self.num_vars, self.cat_vars, self.dropped_vars = [], [], []
        self.num_med, self.num_mu, self.num_sd, self.cat_levels = {}, {}, {}, {}
        for v, t in d["clin_types"].items():
            if self.clinical_set == "core" and v not in CORE_CLINICAL:
                continue
            x = cl[v]
            if x.isna().mean() > self.nan_thr or x.nunique(dropna=True) < 2:
                self.dropped_vars.append(v); continue
            if t == "num":
                self.num_vars.append(v)
                med = x.median(); self.num_med[v] = med
                xf = x.fillna(med); self.num_mu[v] = xf.mean(); self.num_sd[v] = xf.std() or 1.0
                if x.isna().any():                  # missingness indicator as its own categorical variable
                    self.cat_vars.append(v + "__missing"); self.cat_levels[v + "__missing"] = ["0", "1"]
            else:
                vc = x.astype(str).where(x.notna(), "missing").value_counts()
                lev = [l for l in vc.index if vc[l] >= 5 and l != "missing"]
                self.cat_vars.append(v); self.cat_levels[v] = lev + ["rare", "missing"]
        return self

    # ------------------------------------------------------------------ transform
    def transform(self, idx):
        d = self.d
        ex = d["expr"].iloc[idx][self.expr_genes]
        Xe = ((ex - self.e_mu) / self.e_sd).clip(-6, 6).to_numpy(np.float32)
        Xpc = np.concatenate([self.pcas[k].transform(Xe[:, ix]) / self.pc_sd[k] for k, ix in self.expr_idx.items()], 1).astype(np.float32)
        mut, cna = d["mut"].iloc[idx], d["cna"].iloc[idx]
        A = np.zeros((len(idx), len(self.alt_cols)), np.float32)
        for j, (_, g, k) in enumerate(self.alt_cols):
            A[:, j] = mut[g].values if k == "mut" else ((cna[g] >= 2).values if k == "amp" else (cna[g] <= -2).values)
        inst = ((d["instab"].iloc[idx].fillna(self.i_med) - self.i_mu) / self.i_sd).clip(-6, 6).to_numpy(np.float32)
        Xa = np.concatenate([A, inst], 1)
        cl = d["clin"].iloc[idx]
        Xn = np.stack([((cl[v].fillna(self.num_med[v]) - self.num_mu[v]) / self.num_sd[v]).values
                       for v in self.num_vars], 1).astype(np.float32) if self.num_vars else np.zeros((len(idx), 0), np.float32)
        Xc = []
        for v in self.cat_vars:
            if v.endswith("__missing"):
                Xc.append(cl[v[:-9]].isna().astype(int).values)
            else:
                lev = self.cat_levels[v]
                s = cl[v].astype(str).where(cl[v].notna(), "missing")
                s = s.where(s.isin(lev), "rare")
                Xc.append(s.map({l: i for i, l in enumerate(lev)}).values)
        Xc = np.stack(Xc, 1).astype(np.int64) if Xc else np.zeros((len(idx), 0), np.int64)
        lab = d["labels"].iloc[idx]
        return dict(expr=Xe, expr_pc=np.clip(Xpc, -6, 6), alt=Xa, num=Xn, cat=Xc, time=lab["os_time"].to_numpy(np.float32),
                    event=lab["os_event"].to_numpy(np.float32))

    def clinical_onehot(self, idx):
        """Design matrix for linear Cox / RSF baselines (same fitted encoding)."""
        t = self.transform(idx)
        parts = [t["num"]]
        for j, v in enumerate(self.cat_vars):
            k = len(self.cat_levels[v])
            oh = np.eye(k, dtype=np.float32)[t["cat"][:, j]][:, :-1] if k > 1 else np.zeros((len(idx), 0))
            parts.append(oh)
        return np.concatenate(parts, 1)

    def summary(self):
        ne = {k: len(v) for k, v in self.expr_idx.items()}
        na = {k: len(v) for k, v in self.alt_idx.items()}
        return dict(n_expr_genes=len(self.expr_genes), expr_tokens=ne, n_alt_cols=len(self.alt_cols) + 5,
                    alt_tokens=na, num_vars=self.num_vars, cat_vars=self.cat_vars, dropped_clinical=self.dropped_vars,
                    residual_share=ne["RESIDUAL_TOPVAR"] / len(self.expr_genes))
