"""Harrell's C, vectorised (O(n^2) memory, fine for test folds); same convention as
lifelines.utils.concordance_index(t, -risk, e): comparable pairs t_i < t_j with e_i = 1, plus pairs with
t_i == t_j where i is an event and j is censored; risk ties count 1/2."""
import numpy as np


def cindex(t, risk, e):
    t = np.asarray(t, float); r = np.asarray(risk, float); e = np.asarray(e, bool)
    lt = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & ~e[None, :])
    A = lt & e[:, None]
    np.fill_diagonal(A, False)
    den = A.sum()
    if den == 0:
        raise ZeroDivisionError
    D = r[:, None] - r[None, :]
    return ((A & (D > 0)).sum() + 0.5 * (A & (D == 0)).sum()) / den
