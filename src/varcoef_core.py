"""
Cancer-conditioned varying-coefficient Cox models (data-agnostic core, no project imports).

All models share one linear predictor per patient i of cohort s:
    eta_i = x_i . beta + x_i^dev . d_s
with a cohort-specific deviation d_s of the coefficients of a subset of columns ("dev" columns):
    pooled : d_s = 0                                         (pooled ridge Cox)
    hier   : d_s free, penalised more than beta              (hierarchical / multi-task ridge Cox)
    lowrank: d_s = U g(onehot_s)                             (low-rank multi-task Cox; same network as hyper,
                                                              cohort identity instead of a description)
    hyper  : d_s = U g(e_s), e_s = description of cancer s  (hypernetwork Cox; zero-shot to unseen cancers)
The likelihood is the Cox partial likelihood stratified by cohort (each cohort keeps its baseline hazard).
A cohort without training patients has d_s = 0 for hier / lowrank (penalty only), but a non-zero d_s for
hyper, computed from its description e_s.
"""
import numpy as np
import torch

torch.set_num_threads(2)


def strat_cox(r, t, e, s):
    """Negative Cox partial log-likelihood (Breslow), stratified by s, averaged over events."""
    loss, n_ev = 0.0, e.sum().clamp(min=1)
    for k in torch.unique(s):
        i = torch.where(s == k)[0]
        o = i[torch.argsort(t[i], descending=True)]
        loss = loss - ((r[o] - torch.logcumsumexp(r[o], 0)) * e[o]).sum()
    return loss / n_ev


def strata_orders(t, s):
    """Pre-computed index order (descending time) of every stratum, reused at each likelihood evaluation."""
    return [i[torch.argsort(t[i], descending=True)] for i in (torch.where(s == k)[0] for k in torch.unique(s))]


def strat_cox_fast(r, e, orders, n_ev):
    loss = 0.0
    for o in orders:
        ro = r[o]
        loss = loss - ((ro - torch.logcumsumexp(ro, 0)) * e[o]).sum()
    return loss / n_ev


class VarCoefCox(torch.nn.Module):
    def __init__(self, p, n_strata, mode="pooled", dev_mask=None, rank=2, E=None, hidden=16, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mode, self.S = mode, n_strata
        self.beta = torch.nn.Parameter(torch.zeros(p))
        m = torch.ones(p) if dev_mask is None else torch.as_tensor(dev_mask, dtype=torch.float32)
        self.register_buffer("mask", m)
        if mode == "hier":
            self.delta = torch.nn.Parameter(torch.zeros(n_strata, p))
        elif mode in ("lowrank", "hyper"):
            self.U = torch.nn.Parameter(0.1 * torch.randn(p, rank, generator=g))
            if mode == "lowrank":
                self.V = torch.nn.Parameter(0.1 * torch.randn(n_strata, rank, generator=g))
            else:
                assert E is not None, "hyper needs cohort descriptions E (n_strata x k)"
                self.register_buffer("E", torch.as_tensor(E, dtype=torch.float32))
                k = self.E.shape[1]
                self.g = torch.nn.Sequential(torch.nn.Linear(k, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, rank))
                with torch.no_grad():
                    for lyr in self.g:
                        if isinstance(lyr, torch.nn.Linear):
                            lyr.weight.copy_(0.1 * torch.randn(lyr.weight.shape, generator=g)); lyr.bias.zero_()

    def z(self):
        """Low-dimensional cohort code (S x r)."""
        return self.V if self.mode == "lowrank" else self.g(self.E)

    def deviations(self):
        """Coefficient deviations d_s (S x p), already masked."""
        if self.mode == "pooled":
            return torch.zeros(self.S, self.beta.numel())
        if self.mode == "hier":
            return self.delta * self.mask
        return (self.z() @ self.U.T) * self.mask

    def forward(self, X, s):
        eta = X @ self.beta
        if self.mode == "hier":
            eta = eta + ((X * self.mask) * self.delta[s]).sum(1)
        elif self.mode in ("lowrank", "hyper"):
            eta = eta + (((X * self.mask) @ self.U) * self.z()[s]).sum(1)
        return eta

    def penalty(self, lam, lam_d, lam_g):
        pen = lam * (self.beta ** 2).sum()
        if self.mode == "hier":
            pen = pen + lam_d * (self.delta ** 2).sum()
        elif self.mode == "lowrank":
            pen = pen + lam_d * ((self.U ** 2).sum() + (self.V ** 2).sum())
        elif self.mode == "hyper":
            pen = pen + lam_d * (self.U ** 2).sum() + lam_g * sum((w ** 2).sum() for w in self.g.parameters())
        return pen


def fit(X, t, e, s, n_strata, mode="pooled", lam=1.0, lam_d=10.0, lam_g=1e-2, dev_mask=None, rank=2, E=None,
        seed=0, beta0=None, max_iter=300):
    if mode == "lowrank":          # same hypernetwork, but the description of cancer s is its identity (one-hot):
        mode, E = "hyper", np.eye(n_strata, dtype=np.float32)    # the exact no-description control of "hyper"
    X, t, e, s = (torch.as_tensor(np.asarray(a)) for a in (X, t, e, s))
    X, t, e, s = X.float(), t.float(), e.float(), s.long()
    m = VarCoefCox(X.shape[1], n_strata, mode, dev_mask, rank, E, seed=seed)
    if beta0 is not None:                                    # warm start from the pooled solution
        with torch.no_grad():
            m.beta.copy_(torch.as_tensor(beta0, dtype=torch.float32))
    opt = torch.optim.LBFGS(m.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe", tolerance_grad=1e-6)
    orders, n_ev = strata_orders(t, s), e.sum().clamp(min=1)

    def closure():
        opt.zero_grad()
        loss = strat_cox_fast(m(X, s), e, orders, n_ev) + m.penalty(lam, lam_d, lam_g)
        loss.backward()
        return loss
    opt.step(closure)
    return m.eval()


def predict(m, X, s):
    with torch.no_grad():
        return m(torch.as_tensor(np.asarray(X), dtype=torch.float32), torch.as_tensor(np.asarray(s), dtype=torch.long)).numpy()


def cindex(t, e, r):
    """Harrell's C (higher risk = shorter time)."""
    from lifelines.utils import concordance_index
    return float(concordance_index(t, -r, e))


def mean_c(t, e, s, r, strata):
    cs = []
    for k in strata:
        i = s == k
        if i.sum() > 5 and e[i].sum() > 1:
            cs.append(cindex(t[i], e[i], r[i]))
    return float(np.mean(cs))


def cohort_codes(profiles, k=8):
    """Standardise cohort profiles (S x q) across cohorts and reduce them to k principal components."""
    P = np.asarray(profiles, float)
    P = (P - P.mean(0)) / (P.std(0) + 1e-8)
    U, S_, Vt = np.linalg.svd(P, full_matrices=False)
    k = min(k, len(S_))
    Z = U[:, :k] * S_[:k]
    return (Z / (Z.std(0) + 1e-8)).astype(np.float32)
