"""05 - Training loop, C-index, ensembling helpers."""
import copy
import time

import numpy as np
import torch
from lifelines.utils import concordance_index

from models import MODELS, hybrid_loss

torch.set_num_threads(1)


def cindex_strat(D, risk):
    """Mean of per-stratum (cohort) C-indices when D has 'strata', else plain C-index."""
    if "strata" not in D:
        return cindex(D["time"], D["event"], risk)
    s = D["lstrata"] if "lstrata" in D else D["strata"]       # lstrata: loss/selection strata (e.g. cohort x stage)
    return float(np.nanmean([cindex(D["time"][s == k], D["event"][s == k], risk[s == k]) for k in np.unique(s)]))


def strat_loss(risk, b, rw, mg):
    if "strata" not in b:
        return hybrid_loss(risk, b["time"], b["event"], rw, mg)
    st = b["lstrata"] if "lstrata" in b else b["strata"]
    tot, w = 0.0, 0.0
    for k in torch.unique(st):
        m = st == k
        ne = b["event"][m].sum()
        if ne < 1:
            continue
        tot = tot + ne * hybrid_loss(risk[m], b["time"][m], b["event"][m], rw, mg)
        w = w + ne
    return tot / max(float(w), 1.0)


def distill_loss(risk, b, tau=1.0):
    """Listwise rank distillation (privileged teacher): within each cohort of the batch, KL between the softmax of the
    teacher's (cross-fitted, per-cohort standardised) risks and the softmax of the student's risks. Patients without a
    teacher target (NaN, e.g. auxiliary cohorts) are ignored."""
    t = b["teacher"]; ok = torch.isfinite(t)
    st = b["strata"] if "strata" in b else torch.zeros_like(t, dtype=torch.long)
    tot, w = 0.0, 0.0
    for k in torch.unique(st[ok]):
        m = ok & (st == k)
        n = int(m.sum())
        if n < 4:
            continue
        p = torch.softmax(t[m] / tau, 0)
        tot = tot + n * torch.sum(p * (torch.log(p + 1e-12) - torch.log_softmax(risk[m] / tau, 0)))
        w += n
    return tot / max(w, 1.0)


def cindex(time_, event, risk):
    try:
        return float(concordance_index(time_, -np.asarray(risk), event))
    except ZeroDivisionError:
        return float("nan")


def make_meta(fz):
    return dict(expr_sets=list(fz.expr_idx.values()), expr_names=list(fz.expr_idx.keys()),
                alt_sets=list(fz.alt_idx.values()), alt_names=list(fz.alt_idx.keys()),
                n_num=len(fz.num_vars), cat_cards=[len(fz.cat_levels[v]) for v in fz.cat_vars],
                clin_names=fz.num_vars + fz.cat_vars,
                n_expr=len(fz.expr_genes), n_alt=len(fz.alt_cols) + 5, n_onehot=None,
                pc_sets=list(fz.pc_idx.values()), n_pc_total=fz.n_pc_total)


def prep(meta, D, cfg):
    """Select gene-level or pathway-activity (PCA) expression tokens according to cfg['expr_mode']."""
    if cfg.get("expr_mode", "genes") != "pca":
        return meta, {k: v for k, v in D.items() if k != "expr_pc"}
    m = dict(meta, expr_sets=meta["pc_sets"], n_expr=meta["n_pc_total"])
    D2 = {k: v for k, v in D.items() if k != "expr_pc"}
    D2["expr"] = D["expr_pc"]
    return m, D2


def to_tensors(D):
    return {k: torch.as_tensor(v) for k, v in D.items()}


def subset(D, idx):
    return {k: v[idx] for k, v in D.items()}


def train_model(name, cfg, meta, Dtr, Dval, seed=0, max_epochs=80, patience=15, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    meta, Dtr = prep(meta, Dtr, cfg)
    if Dval is not None:
        Dval = prep_eval(cfg, Dval)
    model = MODELS[name](meta, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-3))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)
    Ttr = to_tensors(Dtr)
    Tval = to_tensors(Dval) if Dval is not None else None
    n = len(Dtr["time"])
    bs = cfg.get("batch_size", 128)
    bs = n if n < 2 * bs else bs                      # small cohorts: full batch (stable Cox risk sets)
    rw, mg = cfg.get("rank_weight", 0.5), cfg.get("margin", 0.1)
    best, best_ci, best_ep, wait = None, -1, 0, 0
    rng = np.random.default_rng(seed)
    for ep in range(max_epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            bi = perm[i:i + bs]
            if len(bi) < 8 or Ttr["event"][bi].sum() < 1:
                continue
            b = {k: v[bi] for k, v in Ttr.items()}
            r_ = model(b)
            loss = strat_loss(r_, b, rw, mg)
            if cfg.get("distill", 0) > 0 and "teacher" in b:
                loss = loss + cfg["distill"] * distill_loss(r_, b, cfg.get("distill_tau", 1.0))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if Dval is None:                              # fixed-epoch mode (epochs chosen by inner CV)
            continue
        model.eval()
        with torch.no_grad():
            ci = cindex_strat(Dval, model(Tval).numpy())
        if ci > best_ci + 1e-4:
            best_ci, best_ep, wait, best = ci, ep, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    if Dval is not None:
        model.load_state_dict(best)
    model.eval()
    return model, best_ci, best_ep


def prep_eval(cfg, D):
    D2 = {k: v for k, v in D.items() if k != "expr_pc"}
    if cfg.get("expr_mode", "genes") == "pca":
        D2["expr"] = D["expr_pc"]
    return D2


@torch.no_grad()
def predict(model, D, extras=False, cfg=None):
    model.eval()
    D = prep_eval(cfg or {}, D)
    T = to_tensors(D)
    if not extras:
        return model(T).numpy()
    r, ex = model(T, return_extras=True)
    return r.numpy(), ex
