"""Published multimodal survival architectures retrained in the pooled regime of the benchmark: 32 TCGA studies
(33 types), cohort-stratified Cox likelihood, the four modalities of the network (clinical one-hot incl. report
features, gene-level expression, alterations), same outer folds and inner splits as all pooled models.

  pasnet    : Cox-PASNet (Hao et al. 2018). Sparse gene -> pathway layer (Hallmark sets for expression, Sanchez-Vega
              pathways for alterations), two hidden layers, clinical variables joined at the last hidden layer.
  snn       : self-normalising network (Klambauer et al. 2017), the genomic branch of PORPOISE/MCAT (Chen et al.):
              Linear -> ELU -> AlphaDropout blocks on the concatenated inputs.
  multisurv : MultiSurv (Vale-Silva & Rohr 2021): one fully connected encoder per modality (clinical + report,
              expression, alterations) to a common embedding, fused by element-wise maximum (or attention), then
              a fully connected risk head.

All three replace the original losses by the cohort-stratified Cox partial likelihood, so that only the
architecture differs from the other pooled models. Each compares two configurations by the mean inner C over the
3 inner splits (early stopping on the inner validation part); the final model averages 3 training seeds at the
median selected number of epochs.
Usage: python pooled_published.py <arch> [--fold-seed S]
Output: ../results/PUBLISHED[_seed<S>]/<arch>/fold{f}.json and P1/<cohort>.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

import pretrain33 as P
from pooled_baselines import mean_c, strat_cox, N_REP
from review2_linear import fold_data, save, setup

torch.set_num_threads(1)
import os
SMOKE = os.environ.get("SMOKE") == "1"
MAX_EP, PATIENCE, SEEDS = (2, 1, [42]) if SMOKE else (80, 8, [42, 123, 456])

GRID = {
    "pasnet": [dict(h1=100, h2=30, drop=0.3, lr=1e-3, wd=1e-3), dict(h1=200, h2=50, drop=0.5, lr=5e-4, wd=1e-2)],
    "snn": [dict(width=256, layers=2, drop=0.25, lr=5e-4, wd=1e-4), dict(width=512, layers=3, drop=0.25, lr=2e-4, wd=1e-3)],
    "multisurv": [dict(emb=128, drop=0.3, fusion="max", lr=1e-3, wd=1e-4), dict(emb=256, drop=0.3, fusion="attention", lr=5e-4, wd=1e-3)],
}


class PASNet(nn.Module):
    def __init__(self, n_expr, n_alt, n_clin, sets_e, sets_a, h1, h2, drop):
        super().__init__()
        sets = [np.asarray(s) for s in sets_e] + [n_expr + np.asarray(s) for s in sets_a]
        M = torch.zeros(len(sets), n_expr + n_alt)
        for k, s in enumerate(sets):
            M[k, s] = 1.0
        self.register_buffer("mask", M)
        self.Wp = nn.Parameter(torch.randn(len(sets), n_expr + n_alt) * 0.01); self.bp = nn.Parameter(torch.zeros(len(sets)))
        self.h1, self.h2 = nn.Linear(len(sets), h1), nn.Linear(h1, h2)
        self.out = nn.Linear(h2 + n_clin, 1); self.drop = nn.Dropout(drop)

    def forward(self, xe, xa, xc):
        x = torch.cat([xe, xa], 1)
        p = torch.tanh(F.linear(x, self.Wp * self.mask, self.bp))
        h = self.drop(torch.tanh(self.h1(self.drop(p)))); h = self.drop(torch.tanh(self.h2(h)))
        return self.out(torch.cat([h, xc], 1)).squeeze(-1)


class SNN(nn.Module):
    def __init__(self, p, width, layers, drop):
        super().__init__()
        mods, d = [], p
        for _ in range(layers):
            lin = nn.Linear(d, width); nn.init.normal_(lin.weight, 0, (1 / d) ** 0.5); nn.init.zeros_(lin.bias)
            mods += [lin, nn.ELU(), nn.AlphaDropout(drop)]; d = width
        self.f = nn.Sequential(*mods); self.out = nn.Linear(d, 1)

    def forward(self, xe, xa, xc):
        return self.out(self.f(torch.cat([xc, xe, xa], 1))).squeeze(-1)


class MultiSurv(nn.Module):
    def __init__(self, dims, emb, drop, fusion):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * emb), nn.ReLU(), nn.Dropout(drop), nn.Linear(2 * emb, emb), nn.ReLU())
                                  for d in dims])
        self.fusion = fusion
        if fusion == "attention":
            self.att = nn.Linear(emb, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(emb, emb // 2), nn.ReLU(), nn.Linear(emb // 2, 1))

    def forward(self, xe, xa, xc):
        Z = torch.stack([e(x) for e, x in zip(self.enc, (xc, xe, xa))], 1)          # (n, 3, emb)
        if self.fusion == "max":
            z = Z.max(1).values
        else:
            w = torch.softmax(self.att(torch.tanh(Z)), 1); z = (w * Z).sum(1)
        return self.head(z).squeeze(-1)


def build(arch, hp, dims, meta):
    if arch == "pasnet":
        return PASNet(dims[1], dims[2], dims[0], meta["expr_sets"], meta["alt_sets"], hp["h1"], hp["h2"], hp["drop"])
    if arch == "snn":
        return SNN(sum(dims), hp["width"], hp["layers"], hp["drop"])
    return MultiSurv(dims, hp["emb"], hp["drop"], hp["fusion"])


def blocks(D):
    return D["onehot"].astype(np.float32), D["expr"].astype(np.float32), D["alt"].astype(np.float32)


def train(arch, hp, meta, Xtr, t, e, s, seed, epochs=MAX_EP, val=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    xc, xe, xa = map(torch.as_tensor, Xtr); dims = (xc.shape[1], xe.shape[1], xa.shape[1])
    m = build(arch, hp, dims, meta); opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    tt, et, st = map(torch.as_tensor, (t, e, s)); n = len(t); best, best_ep, wait = -1, epochs, 0
    for ep in range(epochs):
        m.train()
        for i in np.array_split(rng.permutation(n), max(1, n // 512)):
            i = torch.as_tensor(i)
            if et[i].sum() < 1:
                continue
            loss = strat_cox(m(xe[i], xa[i], xc[i]), tt[i], et[i], st[i]); opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            (vc, ve, va), Dv = val
            m.eval()
            with torch.no_grad():
                c = mean_c(Dv, m(torch.as_tensor(ve), torch.as_tensor(va), torch.as_tensor(vc)).numpy(), P.TARGETS)
            if c > best + 1e-4:
                best, best_ep, wait = c, ep + 1, 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    return m, best, best_ep


def predict(m, X):
    m.eval()
    with torch.no_grad():
        xc, xe, xa = map(torch.as_tensor, X)
        return m(xe, xa, xc).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arch", choices=list(GRID)); ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED)
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    root = Path("../results/PUBLISHED" + ("_smoke" if SMOKE else "") + ("" if a.fold_seed == P.OUTER_SEED else f"_seed{a.fold_seed}")) / a.arch
    data, jf, folds = setup(fold_seed=a.fold_seed) if "fold_seed" in setup.__code__.co_varnames else setup()
    for f in a.folds:
        if (root / f"fold{f}.json").exists():
            continue
        D12, Daux, Dte = fold_data(data, jf, folds, f); meta = jf.meta()
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        X = blocks(Dtr); t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        scores = []
        for hp in GRID[a.arch]:
            cs, eps = [], []
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(t))]
                Dv = {k: v[iva] for k, v in D12.items()}
                _, c, ep = train(a.arch, hp, meta, tuple(x[ia] for x in X), t[ia], e[ia], s[ia], SEEDS[0], val=(tuple(x[iva] for x in X), Dv))
                cs.append(c); eps.append(ep)
            scores.append((float(np.mean(cs)), int(np.median(eps)))); print(a.arch, f, hp, scores[-1], flush=True)
        k = int(np.argmax([sc for sc, _ in scores])); hp, ep = GRID[a.arch][k], scores[k][1]
        risk = {c: np.zeros(len(Dte[c]["time"])) for c in P.TARGETS}
        for sd in SEEDS:
            m, _, _ = train(a.arch, hp, meta, X, t, e, s, sd, epochs=max(ep, 1))
            for c in P.TARGETS:
                r = predict(m, blocks(Dte[c])); risk[c] += (r - r.mean()) / (r.std() + 1e-9) / len(SEEDS)
        outv = {c: dict(test_idx=folds[c][f][1].tolist(), risk=risk[c].tolist(),
                        cindex=float(concordance_index(Dte[c]["time"], -risk[c], Dte[c]["event"]))) for c in P.TARGETS}
        save(root, f, outv, dict(hp=hp, epochs=ep, inner=scores), scores[k][0])
        print(a.arch, "fold", f, "C", np.mean([v["cindex"] for v in outv.values()]), flush=True)
    if all((root / f"fold{f}.json").exists() for f in range(5)):
        (root / "P1").mkdir(exist_ok=True)
        for c in P.TARGETS:
            n = len(data[c]["patients"]); r = np.full(n, np.nan)
            for f in range(5):
                v = json.load(open(root / f"fold{f}.json"))["variants"]["P1"][c]; r[np.array(v["test_idx"])] = v["risk"]
            json.dump(dict(cohort=c, oof_risk=r.tolist()), open(root / "P1" / f"{c}.json", "w"))


if __name__ == "__main__":
    main()
