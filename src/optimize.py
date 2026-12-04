"""Mean-CVaR optimisation of the loan mix (Rockafellar & Uryasev, 2000) as a linear program.

The loan is split into tracks with weights w (w >= 0, sum w = 1). Every track is an
independent sub-loan, so the cost of the mix in scenario s is  C[s] @ w.

    minimise   (1 - lam) * mean_s(C[s] @ w) + lam * CVaR_alpha(C @ w)
    CVaR_alpha = zeta + 1 / ((1 - alpha) S) * sum_s u_s,   u_s >= C[s] @ w - zeta,  u_s >= 0
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack


def mean_cvar_mix(costs: pd.DataFrame, lam: float, alpha: float = 0.95) -> pd.Series:
    C = costs.values
    S, k = C.shape
    # variables: [w (k), zeta (1), u (S)]
    c = np.concatenate([(1 - lam) * C.mean(0), [lam], np.full(S, lam / ((1 - alpha) * S))])
    A_ub = hstack([csr_matrix(C), csr_matrix(-np.ones((S, 1))), -identity(S, format="csr")]).tocsr()
    b_ub = np.zeros(S)
    A_eq = np.concatenate([np.ones(k), [0.0], np.zeros(S)])[None]
    bounds = [(0, 1)] * k + [(None, None)] + [(0, None)] * S
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return pd.Series(np.round(r.x[:k], 4) + 0.0, index=costs.columns)


def min_cost_given_cvar(costs: pd.DataFrame, cvar_limit: float, alpha: float = 0.95) -> pd.Series:
    """Cheapest mix (lowest expected cost) whose CVaR_alpha does not exceed ``cvar_limit``."""
    C = costs.values
    S, k = C.shape
    c = np.concatenate([C.mean(0), [0.0], np.zeros(S)])
    A_scen = hstack([csr_matrix(C), csr_matrix(-np.ones((S, 1))), -identity(S, format="csr")])
    A_cvar = csr_matrix(np.concatenate([np.zeros(k), [1.0], np.full(S, 1 / ((1 - alpha) * S))])[None])
    A_ub = vstack([A_scen, A_cvar]).tocsr()
    b_ub = np.concatenate([np.zeros(S), [cvar_limit]])
    A_eq = np.concatenate([np.ones(k), [0.0], np.zeros(S)])[None]
    bounds = [(0, 1)] * k + [(None, None)] + [(0, None)] * S
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return pd.Series(np.round(r.x[:k], 4) + 0.0, index=costs.columns)


def budget_frontier(costs: pd.DataFrame, n_points: int = 9, alpha: float = 0.95) -> pd.DataFrame:
    """Efficient frontier: for each CVaR budget (from the safest to the cheapest mix), the cheapest mix."""
    safest = mean_cvar_mix(costs, 1.0, alpha)
    cheapest = mean_cvar_mix(costs, 0.0, alpha)

    def stats(w):
        mix = costs.values @ w.values
        q = np.quantile(mix, alpha)
        return mix.mean(), mix[mix >= q].mean()

    lo, hi = stats(safest)[1], stats(cheapest)[1]
    rows = []
    for lim in np.linspace(lo, hi, n_points):
        w = min_cost_given_cvar(costs, lim + 1e-6, alpha)
        m, cv = stats(w)
        rows.append({"CVaR95_budget": lim, **w.to_dict(), "expected_cost": m, "CVaR95": cv})
    return pd.DataFrame(rows)


def frontier(costs: pd.DataFrame, lams=np.linspace(0, 1, 11), alpha=0.95) -> pd.DataFrame:
    rows = []
    for lam in lams:
        w = mean_cvar_mix(costs, lam, alpha)
        mix = costs.values @ w.values
        q = np.quantile(mix, alpha)
        rows.append({"lambda": round(lam, 2), **w.to_dict(),
                     "expected_cost": mix.mean(), "CVaR95": mix[mix >= q].mean()})
    return pd.DataFrame(rows)
