"""
Simple pan-cancer baselines (review point a): the same inputs and folds as the final SE-BioPath model
(clinical one-hot + report R1/R2 + PCA activity tokens of the expression + alterations), but simple models
trained on the pooled cohorts with a Cox partial likelihood STRATIFIED by cohort (each cohort keeps its own
baseline hazard), exactly like SE-BioPath:
  ridge  : linear Cox, L2 penalty, lambda chosen by 3-fold inner CV (same inner splits as SE-BioPath)
  mlp    : DeepSurv-style MLP (2 hidden layers 128-64, ReLU, dropout 0.3), epochs chosen by inner CV, 3 seeds
Training sets: 12 (evaluated cohorts only) or 33 (all 32 studies). Report features on or off.
Usage: python pooled_baselines.py --models ridge mlp --types 12 33 [--no-report] [--fold-seed 2024] [--site]
Output: ../results/POOLED[_seedX|_SITE]/<model>_<types>[_norep]/fold{f}.json and P1/<C>.json (oof)
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, torch
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import pretrain33 as P, joint_cv
from txt33 import TextJF, SPEC
from text_feats import R1_NAMES

torch.set_num_threads(2)
N_REP = 1 + 2 * len(R1_NAMES) + 64                    # report columns at the end of the one-hot block


def strat_cox(r, t, e, s):
    loss, n_ev = 0.0, e.sum().clamp(min=1)
    for k in torch.unique(s):
        i = torch.where(s == k)[0]
        o = i[torch.argsort(t[i], descending=True)]
        loss = loss - ((r[o] - torch.logcumsumexp(r[o], 0)) * e[o]).sum()
    return loss / n_ev


def mean_c(D, r, cohorts):
    cs = []
    for k in range(len(cohorts)):
        m = D["strata"] == k
        if m.sum() > 5 and D["event"][m].sum() > 1:
            cs.append(concordance_index(D["time"][m], -r[m], D["event"][m]))
    return float(np.mean(cs))


NR1 = len(R1_NAMES)
OVERLAP = [R1_NAMES.index(k) for k in ("grade", "nodes_pos", "nodes_ratio", "size_logcm")]   # also in clinical tables
REPCOLS = {  # indices inside the report block [absent, R1 values, R1 missing, SVD64]
    True: np.arange(N_REP), False: np.array([], int),
    "r1": np.arange(1 + 2 * NR1), "r2": np.r_[0, np.arange(1 + 2 * NR1, N_REP)],
    "r1_nonoverlap": np.r_[0, [1 + i for i in range(NR1) if i not in OVERLAP], [1 + NR1 + i for i in range(NR1) if i not in OVERLAP]],
    "r1_nonoverlap_r2": np.r_[0, [1 + i for i in range(NR1) if i not in OVERLAP], [1 + NR1 + i for i in range(NR1) if i not in OVERLAP], np.arange(1 + 2 * NR1, N_REP)],
}


def design(D, report):
    base, rb = D["onehot"][:, :-N_REP], D["onehot"][:, -N_REP:]
    return np.concatenate([base, rb[:, REPCOLS[report]], D["expr_pc"], D["alt"]], 1).astype(np.float32)


def fit_ridge(X, t, e, s, lam):
    Xt, tt, et, st = map(torch.as_tensor, (X, t, e, s))
    b = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = strat_cox(Xt @ b, tt, et, st) + lam * (b ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return b.detach().numpy()


class MLP(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(p, 128), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                     torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(64, 1))
    def forward(self, x):
        return self.f(x).squeeze(-1)


def train_mlp(X, t, e, s, epochs, seed, Xv=None, Dv=None, cohorts=None, patience=10):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = MLP(X.shape[1]); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt, tt, et, st = map(torch.as_tensor, (X, t, e, s)); n = len(t); bs = 512; best, best_ep, wait = -1, 0, 0
    for ep in range(epochs):
        m.train()
        for i in np.array_split(rng.permutation(n), max(1, n // bs)):
            i = torch.as_tensor(i)
            if et[i].sum() < 1: continue
            l = strat_cox(m(Xt[i]), tt[i], et[i], st[i]); opt.zero_grad(); l.backward(); opt.step()
        if Xv is not None:
            m.eval()
            with torch.no_grad(): c = mean_c(Dv, m(torch.as_tensor(Xv)).numpy(), cohorts)
            if c > best + 1e-4: best, best_ep, wait = c, ep + 1, 0
            else:
                wait += 1
                if wait >= patience: break
    return m, best, best_ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ridge", "mlp"])
    ap.add_argument("--types", nargs="+", default=["12", "33"])
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--fold-seed", type=int, default=P.OUTER_SEED)
    ap.add_argument("--site", action="store_true")
    ap.add_argument("--report-cols", default=None, choices=["r1", "r2", "r1_nonoverlap", "r1_nonoverlap_r2"])
    ap.add_argument("--endpoint", default="os", choices=["os", "dss", "pfs"])
    a = ap.parse_args()
    data = P.load(a.endpoint); joint_cv.COHORTS = P.ALL
    jf = TextJF({c: data[c] for c in P.TARGETS})
    P.trim(data, jf.expr_genes, set(g for v in data["BRCA"]["sanchez_vega"].values() for g in v)); jf.data = data
    jf.set_text(*SPEC["T3"])
    ev = {c: data[c]["labels"]["os_event"].values for c in P.TARGETS}
    if a.site:
        folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=a.fold_seed).split(ev[c], ev[c], [p[5:7] for p in data[c]["patients"]])) for c in P.TARGETS}
    else:
        folds = {c: list(StratifiedKFold(5, shuffle=True, random_state=a.fold_seed).split(ev[c], ev[c])) for c in P.TARGETS}
    root = Path("../results/POOLED" + ("" if a.endpoint == "os" else "_" + a.endpoint.upper()) + ("_SITE" if a.site else "") + ("" if a.fold_seed == P.OUTER_SEED else f"_seed{a.fold_seed}"))
    rep = a.report_cols or (not a.no_report)
    sfx = ("" if rep is True else "_norep" if rep is False else "_" + rep) + ("_strict" if __import__("os").environ.get("LEAK_STRICT") == "1" else "")
    for f in range(5):
        names = [f"{m}_{ty}" + sfx for m in a.models for ty in a.types]
        if all((root / n / f"fold{f}.json").exists() for n in names):
            continue
        t0 = time.time()
        tr = {c: (folds[c][f][0] if c in P.TARGETS else np.arange(len(data[c]["patients"]))) for c in data}
        jf.fit(tr)
        D12 = P.cat([jf.transform(c, tr[c]) for c in P.TARGETS])
        Daux = P.cat([jf.transform(c, tr[c]) for c in data if c in P.AUX])
        Dte = {c: jf.transform(c, folds[c][f][1]) for c in P.TARGETS}
        for ty in a.types:
            Dtr = P.cat([D12, Daux]) if ty == "33" else D12
            X = design(Dtr, rep); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
            strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
            inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
            n12 = len(D12["time"])
            for mname in a.models:
                name = f"{mname}_{ty}" + sfx; d = root / name; d.mkdir(parents=True, exist_ok=True)
                if (d / f"fold{f}.json").exists():
                    continue
                Xs, t, e, s = Z(X), Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
                if mname == "ridge":
                    grid = [3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0]; sc = []
                    for lam in grid:
                        cs = []
                        for itr, iva in inner:            # inner split on the 12 evaluated cohorts; aux always in training
                            itr_all = np.r_[itr, np.arange(n12, len(t))] if ty == "33" else itr
                            b = fit_ridge(Xs[itr_all], t[itr_all], e[itr_all], s[itr_all], lam)
                            Dv = {k: v[iva] for k, v in D12.items()}
                            cs.append(mean_c(Dv, Xs[iva] @ b, P.TARGETS))
                        sc.append(float(np.mean(cs)))
                    lam = grid[int(np.argmax(sc))]; b = fit_ridge(Xs, t, e, s, lam)
                    pred = lambda M: Z(design(M, rep)) @ b; info = dict(lam=lam, inner=sc)
                else:
                    eps, cs = [], []
                    for itr, iva in inner:
                        itr_all = np.r_[itr, np.arange(n12, len(t))] if ty == "33" else itr
                        Dv = {k: v[iva] for k, v in D12.items()}
                        _, c, ep = train_mlp(Xs[itr_all], t[itr_all], e[itr_all], s[itr_all], 100, 0, Xs[iva], Dv, P.TARGETS)
                        eps.append(ep); cs.append(c)
                    n_ep = max(3, int(np.median(eps))); ms = [train_mlp(Xs, t, e, s, n_ep, sd_)[0].eval() for sd_ in (42, 123, 456)]
                    def pred(M, ms=ms):
                        with torch.no_grad():
                            rs = [mm(torch.as_tensor(Z(design(M, rep)))).numpy() for mm in ms]
                        return np.mean(rs, 0)
                    info = dict(n_epochs=n_ep, inner=float(np.mean(cs)))
                out = dict(fold=f, info=info, variants={"P1": {}}, inner_best=float(max(info["inner"]) if mname == "ridge" else info["inner"]))
                for c in P.TARGETS:
                    r = pred(Dte[c])
                    out["variants"]["P1"][c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                                                    cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
                json.dump(out, open(d / f"fold{f}.json", "w"))
                print(f"{name} fold {f}: mean C={np.mean([v['cindex'] for v in out['variants']['P1'].values()]):.4f} {info if mname=='mlp' else 'lam=%g' % lam} {time.time()-t0:.0f}s", flush=True)
    # out-of-fold files for ext12_stats
    for n in [p.name for p in root.iterdir() if p.is_dir()]:
        if not (root / n / "fold4.json").exists():
            continue
        F = [json.load(open(root / n / f"fold{f}.json")) for f in range(5)]
        (root / n / "P1").mkdir(exist_ok=True)
        for c in P.TARGETS:
            r = [None] * len(data[c]["patients"])
            for fo in F:
                for i, v in zip(fo["variants"]["P1"][c]["test_idx"], fo["variants"]["P1"][c]["risk"]):
                    r[i] = v
            json.dump(dict(model=n, cohort=c, oof_risk=r, mean=float(np.mean([fo["variants"]["P1"][c]["cindex"] for fo in F]))),
                      open(root / n / "P1" / f"{c}.json", "w"))


if __name__ == "__main__":
    main()
