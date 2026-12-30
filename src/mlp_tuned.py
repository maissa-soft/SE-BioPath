"""Pooled MLP (DeepSurv-type) with a tuning budget matched to the gradient-boosted trees: 20 Optuna trials (TPE, seed 0)
per outer fold, each scored by the mean inner C over the 3 inner splits (with early stopping on the inner validation
set); the final model averages 3 training seeds with the median selected number of epochs.
Same patients, folds, four-modality inputs ("full") and cohort-stratified Cox likelihood as the pooled ridge model.
Output: ../results/REV2_POOLED_MOD/mlptuned_full/fold{f}.json and P1/<cohort>.json (OS, seed 2024)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import torch
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

import pretrain33 as P
from pooled_baselines import mean_c, strat_cox
from review2_linear import SETS, design, fold_data, save, setup

torch.set_num_threads(2)
optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path("../results/REV2_POOLED_MOD/mlptuned_full")


class Net(torch.nn.Module):
    def __init__(self, p, width, layers, drop):
        super().__init__()
        mods, d = [], p
        for _ in range(layers):
            mods += [torch.nn.Linear(d, width), torch.nn.ReLU(), torch.nn.Dropout(drop)]; d = width
        mods.append(torch.nn.Linear(d, 1)); self.f = torch.nn.Sequential(*mods)

    def forward(self, x):
        return self.f(x).squeeze(-1)


def train(X, t, e, s, hp, epochs, seed, Xv=None, Dv=None, patience=10):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Net(X.shape[1], hp["width"], hp["layers"], hp["dropout"])
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    Xt, tt, et, st = map(torch.as_tensor, (X, t, e, s)); n = len(t); best, best_ep, wait = -1, 0, 0
    for ep in range(epochs):
        m.train()
        for i in np.array_split(rng.permutation(n), max(1, n // hp["batch"])):
            i = torch.as_tensor(i)
            if et[i].sum() < 1:
                continue
            l = strat_cox(m(Xt[i]), tt[i], et[i], st[i]); opt.zero_grad(); l.backward(); opt.step()
        if Xv is not None:
            m.eval()
            with torch.no_grad():
                c = mean_c(Dv, m(torch.as_tensor(Xv)).numpy(), P.TARGETS)
            if c > best + 1e-4:
                best, best_ep, wait = c, ep + 1, 0
            else:
                wait += 1
                if wait >= patience:
                    break
    return m, best, best_ep


def main():
    folds_to_run = [int(x) for x in sys.argv[1:]] or range(5)
    data, jf, folds = setup()
    for f in folds_to_run:
        if (ROOT / f"fold{f}.json").exists():
            continue
        t0 = time.time()
        D12, Daux, Dte = fold_data(data, jf, folds, f)
        Dtr = P.cat([D12, Daux]); n12 = len(D12["time"])
        strat_ev = D12["strata"] * 2 + D12["event"].astype(int)
        inner = list(StratifiedKFold(3, shuffle=True, random_state=P.OUTER_SEED + 1).split(strat_ev, strat_ev))
        t, e, s = Dtr["time"].astype(np.float32), Dtr["event"].astype(np.float32), Dtr["strata"].astype(np.int64)
        X = design(Dtr, SETS["full"]); mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = lambda M: ((M - mu) / sd).clip(-6, 6).astype(np.float32)
        Xs = Z(X)
        eps_of = {}

        def objective(tr):
            hp = dict(width=tr.suggest_categorical("width", [32, 64, 128, 256, 512]), layers=tr.suggest_int("layers", 1, 3),
                      dropout=tr.suggest_float("dropout", 0.0, 0.6), lr=tr.suggest_float("lr", 1e-4, 3e-3, log=True),
                      wd=tr.suggest_float("wd", 1e-5, 1e-1, log=True), batch=tr.suggest_categorical("batch", [128, 256, 512, 1024]))
            cs, eps = [], []
            for itr, iva in inner:
                ia = np.r_[itr, np.arange(n12, len(t))]
                _, c, ep = train(Xs[ia], t[ia], e[ia], s[ia], hp, 100, 0, Xs[iva], {k: v[iva] for k, v in D12.items()})
                cs.append(c); eps.append(ep)
            eps_of[tr.number] = eps
            return float(np.mean(cs))

        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(objective, n_trials=20)
        hp = dict(st.best_params); n_ep = max(3, int(np.median(eps_of[st.best_trial.number])))
        ms = [train(Xs, t, e, s, hp, n_ep, sd_)[0].eval() for sd_ in (42, 123, 456)]
        outv = {}
        for c in P.TARGETS:
            with torch.no_grad():
                r = np.mean([mm(torch.as_tensor(Z(design(Dte[c], SETS["full"])))).numpy() for mm in ms], 0)
            outv[c] = dict(test_idx=folds[c][f][1].tolist(), risk=r.tolist(),
                           cindex=float(concordance_index(Dte[c]["time"], -r, Dte[c]["event"])))
        save(ROOT, f, outv, dict(best=hp, n_epochs=n_ep, trials=[(tr.value, tr.params) for tr in st.trials]), float(st.best_value))
        print(f"fold {f}: inner {st.best_value:.4f} test {np.mean([v['cindex'] for v in outv.values()]):.4f} {hp} ({time.time() - t0:.0f}s)", flush=True)
    if all((ROOT / f"fold{k}.json").exists() for k in range(5)):
        F = [json.load(open(ROOT / f"fold{k}.json")) for k in range(5)]
        (ROOT / "P1").mkdir(exist_ok=True)
        for c in P.TARGETS:
            n = sum(len(F[k]["variants"]["P1"][c]["test_idx"]) for k in range(5)); r = np.full(n, np.nan)
            for k in range(5):
                v = F[k]["variants"]["P1"][c]; r[v["test_idx"]] = v["risk"]
            json.dump({"oof_risk": r.tolist()}, open(ROOT / "P1" / f"{c}.json", "w"))


if __name__ == "__main__":
    main()
