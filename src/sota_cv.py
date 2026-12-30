"""
Point 4 - SurvPath (Jaume et al., CVPR 2024) and MCAT (Chen et al., ICCV 2021) on OUR outer folds.

Model code: official repositories (mahmoodlab/SurvPath, mahmoodlab/MCAT), imported unchanged.
Adaptation (only one, forced by the data): both models take a bag of whole-slide-image patch embeddings;
TCGA slides are not available here, so the bag is the set of pathology-report chunk embeddings
(PubMedBERT, <=3 chunks of 510 tokens, embed_reports.py). Patients without report: one zero vector.
Everything else follows the papers / official defaults:
  * per-cohort training, batch size 1, 20 epochs, 4 discrete-time bins (quartiles of uncensored training times),
    NLL survival loss, class-balanced sampling (bin x censorship), risk = -sum_t S(t).
  * SurvPath: 50 Hallmark pathway tokens from RNA (official hallmarks_signatures.csv), RAdam, alpha=0.5;
    lr 5e-4, weight decay 1e-4 (inside the grid of the official script; no per-fold search, for compute).
  * MCAT: 6 genomic signature groups (official signatures.csv; RNA z-scores + CNA + mutation where measured),
    co-attention, Adam lr 2e-4, weight decay 1e-5, gradient accumulation 32, alpha=0.
  * No clinical variables (as in the original models).
Outer folds: StratifiedKFold(5, seed 2024) on the OS event, i.e. the folds of every other model in the paper.
Usage: python sota_cv.py --model survpath|mcat [--cohorts ...] [--endpoint os|dss]
Output: ../results/SOTA/<model>/<cohort>.json  (oof_risk, per-fold C)
"""
import os
import argparse, json, pickle, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

TARGETS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
EXT = Path(os.environ.get("EXT_CODE", "../ext_code"))
torch.set_num_threads(1)


def nll_loss(h, y, c, alpha, eps=1e-7):
    """Official NLLSurvLoss (Zadeh & Schmid 2020), reduction='sum' over the batch of 1."""
    hazards = torch.sigmoid(h); S = torch.cumprod(1 - hazards, dim=1)
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    s_prev = torch.gather(S_padded, 1, y).clamp(min=eps); h_this = torch.gather(hazards, 1, y).clamp(min=eps)
    s_this = torch.gather(S_padded, 1, y + 1).clamp(min=eps)
    unc = -(1 - c) * (torch.log(s_prev) + torch.log(h_this)); cen = -c * torch.log(s_this)
    return ((1 - alpha) * (unc + cen) + alpha * unc).sum()


def load_model(name):
    root = EXT / ("sp" if name == "survpath" else "mc")
    sys.path.insert(0, str(root))
    if name == "survpath":
        from models.model_SurvPath import SurvPath
        return SurvPath
    from models.model_coattn import MCAT_Surv
    return MCAT_Surv


def bags():
    z = np.load("../data/reports/lm_chunks.npz", allow_pickle=True)
    out = {}
    for p, e in zip(z["pid"], z["emb"]):
        out.setdefault(str(p), []).append(e)
    return {p: np.stack(v).astype(np.float32) for p, v in out.items()}


def groups(name, d):
    expr_genes, cna_genes, mut_genes = set(d["expr"].columns), set(d["cna"].columns), set(d["mut"].columns)
    if name == "survpath":
        sig = pd.read_csv(EXT / "sp/datasets_csv/metadata/hallmarks_signatures.csv")
        G = [[("rna", g) for g in sorted(set(sig[c].dropna()) & expr_genes)] for c in sig.columns]
    else:
        sig = pd.read_csv(EXT / "mc/datasets_csv_sig/signatures.csv")
        G = []
        for c in sig.columns:
            gs = sorted(set(sig[c].dropna()))
            G.append([("rna", g) for g in gs if g in expr_genes] + [("cnv", g) for g in gs if g in cna_genes]
                     + [("mut", g) for g in gs if g in mut_genes])
    return [g for g in G if len(g) >= 2]


def featurise(d, G, tr):
    ex = d["expr"]; mu, sd = ex.iloc[tr].mean(), ex.iloc[tr].std().replace(0, 1)
    Z = ((ex - mu) / sd).clip(-6, 6)
    cols = {"rna": Z, "cnv": d["cna"].astype(np.float32), "mut": d["mut"].astype(np.float32)}
    return [np.stack([cols[k][g].values for k, g in grp], 1).astype(np.float32) for grp in G]


def make_bins(t, e, tr, n=4):
    q = np.quantile(t[tr][e[tr] > 0], np.linspace(0, 1, n + 1)[1:-1])
    return np.digitize(t, q)                       # 0..n-1


def train_eval(name, Model, X, B, t, e, ybin, tr, te, cfg, epochs=20, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sizes = [x.shape[1] for x in X]
    if name == "survpath":
        from fast_survpath import FastSurvPath      # official model, per-pathway SNNs packed (identical function)
        m = FastSurvPath(Model(omic_sizes=sizes, wsi_embedding_dim=768, dropout=0.1, num_classes=4, wsi_projection_dim=256))
        opt = torch.optim.RAdam(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); alpha, gc = 0.5, 1
    else:
        m = Model(fusion="concat", omic_sizes=sizes, n_classes=4)
        m.wsi_net[0] = torch.nn.Linear(768, 256)       # bag-embedding dimension 768 instead of 1024
        opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); alpha, gc = 0.0, 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if name == "survpath" else None
    cls = ybin[tr] * 2 + (1 - e[tr]).astype(int)                       # weighted sampling (bin x censorship)
    w = 1.0 / np.bincount(cls, minlength=8)[cls]; w /= w.sum()

    def fwd(i):
        omics = [torch.from_numpy(x[i]) for x in X]
        bag = torch.from_numpy(B[i])
        if name == "survpath":
            return m(bag.unsqueeze(0), omics)
        hz, S, _, _ = m(x_path=bag, **{f"x_omic{k + 1}": o for k, o in enumerate(omics)})
        return torch.log(hz.clamp(1e-7, 1 - 1e-7) / (1 - hz.clamp(1e-7, 1 - 1e-7)))   # back to logits for the loss
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        for k, i in enumerate(rng.choice(tr, size=len(tr), replace=True, p=w)):
            h = fwd(i)
            loss = nll_loss(h, torch.tensor([[ybin[i]]]), torch.tensor([[1.0 - e[i]]]), alpha) / gc
            loss.backward()
            if (k + 1) % gc == 0:
                opt.step(); opt.zero_grad()
        opt.step(); opt.zero_grad()
        if sched: sched.step()
    m.eval(); risk = []
    with torch.no_grad():
        for i in te:
            S = torch.cumprod(1 - torch.sigmoid(fwd(i)), 1)
            risk.append(float(-S.sum()))
    return np.array(risk)


def cidx(t, e, r):
    return float(concordance_index(t, -r, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["survpath", "mcat"])
    ap.add_argument("--cohorts", nargs="*", default=TARGETS)
    ap.add_argument("--endpoint", default="os")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    Model = load_model(a.model); BAG = bags()
    out = Path(f"../results/SOTA{'' if a.endpoint == 'os' else '_' + a.endpoint.upper()}/{a.model}"); out.mkdir(parents=True, exist_ok=True)
    grid = [dict(lr=5e-4, wd=1e-4)] if a.model == "survpath" else [dict(lr=2e-4, wd=1e-5)]
    for c in a.cohorts:
        p = out / f"{c}.json"
        if p.exists():
            continue
        d = pickle.load(open(f"../data/processed/{c}.pkl", "rb"))
        if a.endpoint != "os":
            from run_cv import swap_endpoint; swap_endpoint(d, a.endpoint)
        ev_os = d["labels"]["os_event"].values if a.endpoint == "os" else pickle.load(open(f"../data/processed/{c}.pkl", "rb"))["labels"]["os_event"].values
        t, e = d["labels"]["os_time"].values.astype(float), d["labels"]["os_event"].values.astype(float)
        G = groups(a.model, d)
        B = [BAG.get(pid, np.zeros((1, 768), np.float32)) for pid in d["patients"]]
        res = dict(model=a.model, cohort=c, n_groups=len(G), folds=[], oof_risk=[None] * len(t),
                   no_report=int(sum(pid not in BAG for pid in d["patients"])))
        t0 = time.time()
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2024).split(ev_os, ev_os)):
            X = featurise(d, G, tr)
            ybin = make_bins(t, e, tr)
            if len(grid) > 1:                                         # inner 3-fold CV for lr (SurvPath)
                sc = []
                for cfg in grid:
                    cs = []
                    for itr, iva in StratifiedKFold(3, shuffle=True, random_state=2025).split(e[tr], e[tr]):
                        itr, iva = tr[itr], tr[iva]
                        cs.append(cidx(t[iva], e[iva], train_eval(a.model, Model, X, B, t, e, make_bins(t, e, itr), itr, iva, cfg, a.epochs)))
                    sc.append(float(np.mean(cs)))
                cfg = grid[int(np.argmax(sc))]
            else:
                cfg, sc = grid[0], []
            r = train_eval(a.model, Model, X, B, t, e, ybin, tr, te, cfg, a.epochs)
            ci = cidx(t[te], e[te], r)
            for j, i in enumerate(te):
                res["oof_risk"][i] = float(r[j])
            res["folds"].append(dict(fold=f, cindex=ci, cfg=cfg, inner=sc))
            print(f"[{a.model}] {c} fold {f}: C={ci:.3f} cfg={cfg} {time.time() - t0:.0f}s", flush=True)
        res["mean"] = float(np.mean([x["cindex"] for x in res["folds"]]))
        json.dump(res, open(p, "w"))
        print(f"[{a.model}] {c}: mean C={res['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
