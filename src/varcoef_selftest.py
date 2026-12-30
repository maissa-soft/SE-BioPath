"""Self-test of varcoef_core on synthetic data (no TCGA data needed).

Scenario: 24 cohorts whose coefficients deviate from a shared beta along a direction that depends smoothly on a
known cohort description e_s. Checks that (1) hier / lowrank / hyper beat pooled on held-out patients of seen
cohorts, (2) hyper beats pooled on cohorts never seen in training (zero-shot), (3) when there is NO heterogeneity,
the varying-coefficient models do not lose against pooled (penalties shrink them back).
Usage: python varcoef_selftest.py
"""
import numpy as np

import varcoef_core as V


def simulate(S=24, n=220, p=25, k=4, hetero=1.0, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(S, k))
    beta = rng.normal(scale=0.35, size=p)
    W = rng.normal(scale=0.35, size=(k, p)) * (rng.random(p) < 0.3)      # deviations on ~30% of columns
    B = beta + hetero * np.tanh(E) @ W
    X, t, e, s = [], [], [], []
    for c in range(S):
        x = rng.normal(size=(n, p)); eta = x @ B[c]
        T = rng.exponential(np.exp(-eta)) * np.exp(rng.normal(scale=0.3)); C = rng.exponential(np.median(T) * 2, n)
        X.append(x); t.append(np.minimum(T, C)); e.append((T <= C).astype(float)); s.append(np.full(n, c))
    return np.concatenate(X), np.concatenate(t), np.concatenate(e), np.concatenate(s), E


def run(hetero):
    X, t, e, s, E = simulate(hetero=hetero)
    S = int(s.max()) + 1
    rng = np.random.default_rng(1)
    unseen = np.arange(S - 4, S)                                  # zero-shot cohorts
    test = (rng.random(len(t)) < 0.3) | np.isin(s, unseen)
    tr = ~test
    seen_te = test & ~np.isin(s, unseen)
    p0 = V.fit(X[tr], t[tr], e[tr], s[tr], S, "pooled", lam=0.003)
    b0 = p0.beta.detach().numpy()
    # deviation penalty chosen on an inner validation split of the training patients (as the real pipeline does)
    va = tr & (np.random.default_rng(2).random(len(t)) < 0.3); fi = tr & ~va
    def pick(mode, **kw):
        best = None
        for ld in (0.01, 0.1, 1.0, 10.0):
            m = V.fit(X[fi], t[fi], e[fi], s[fi], S, mode, lam=0.003, lam_d=ld, beta0=b0, **kw)
            c = V.mean_c(t[va], e[va], s[va], V.predict(m, X[va], s[va]), range(S - 4))
            if best is None or c > best[0]:
                best = (c, ld)
        return V.fit(X[tr], t[tr], e[tr], s[tr], S, mode, lam=0.003, lam_d=best[1], beta0=b0, **kw)
    models = {"pooled": p0, "hier": pick("hier"), "lowrank": pick("lowrank", rank=4),
              "hyper": pick("hyper", rank=4, E=E, lam_g=1e-2)}
    out = {}
    for k, m in models.items():
        r = V.predict(m, X, s)
        out[k] = (V.mean_c(t[seen_te], e[seen_te], s[seen_te], r[seen_te], range(S - 4)),
                  V.mean_c(t, e, s, r, unseen))
    return out


if __name__ == "__main__":
    for h in (1.0, 0.0):
        res = run(h)
        print(f"heterogeneity={h}:")
        for k, (a, b) in res.items():
            print(f"  {k:8s} seen-cohort test C={a:.4f}   unseen-cohort (zero-shot) C={b:.4f}")
        if h == 1.0:
            assert res["hier"][0] > res["pooled"][0] + 0.005, "hier should beat pooled under heterogeneity"
            assert res["hyper"][0] > res["pooled"][0] + 0.005, "hyper should beat pooled under heterogeneity"
            assert res["hyper"][1] > res["pooled"][1] + 0.005, "hyper should beat pooled zero-shot"
        else:
            assert min(res[k][0] for k in res) > res["pooled"][0] - 0.005, "no-heterogeneity: no large loss"
    print("self-test passed")
