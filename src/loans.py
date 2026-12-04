"""Loan cash-flow engine (Spitzer / annuity amortisation, monthly payments).

All functions are vectorised over scenarios: a path argument of shape
(n_paths, n_months) gives payments of the same shape.

Conventions
-----------
* Monthly rate = annual nominal rate / 12 (standard for Israeli consumer loans).
* CPI-linked loan: the outstanding balance and the payment are linked to the CPI
  ratio CPI_t / CPI_0 (the 1-month publication lag is ignored).
* Variable (Prime) loan: Prime = Bank of Israel rate + 1.5%. Every month the
  payment is re-computed on the remaining balance and remaining term.
* "Real cost" = sum of all payments expressed in today's prices (deflated by the
  same CPI path). This makes nominal and CPI-linked loans comparable.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

PRIME_SPREAD = 1.5  # Prime = BoI rate + 1.5 percentage points


def annuity_payment(balance, monthly_rate, n_remaining):
    """Spitzer payment; works with scalars or numpy arrays."""
    monthly_rate = np.asarray(monthly_rate, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = balance * monthly_rate / (1 - (1 + monthly_rate) ** (-n_remaining))
    return np.where(np.abs(monthly_rate) < 1e-12, balance / n_remaining, pay)


def payments_fixed(principal: float, annual_rate_pct: float, n: int, n_paths: int = 1):
    """Fixed, non-linked loan: the same nominal payment every month."""
    p = annuity_payment(principal, annual_rate_pct / 1200, n)
    return np.full((n_paths, n), float(p))


def payments_cpi_linked(principal: float, real_rate_pct: float, cpi_ratio: np.ndarray):
    """Fixed real rate, CPI-linked. cpi_ratio[:, t] = CPI at payment t / CPI at start."""
    cpi_ratio = np.atleast_2d(cpi_ratio)
    n = cpi_ratio.shape[1]
    p_real = annuity_payment(principal, real_rate_pct / 1200, n)
    return p_real * cpi_ratio


def payments_variable(principal: float, annual_rate_path_pct: np.ndarray):
    """Variable-rate loan; annual_rate_path_pct[:, t] is the loan rate in month t."""
    rates = np.atleast_2d(annual_rate_path_pct) / 1200
    n_paths, n = rates.shape
    bal = np.full(n_paths, float(principal))
    pays = np.empty((n_paths, n))
    for t in range(n):
        pay = annuity_payment(bal, rates[:, t], n - t)
        bal = bal * (1 + rates[:, t]) - pay
        pays[:, t] = pay
    return pays


def real_cost(payments: np.ndarray, cpi_ratio: np.ndarray) -> np.ndarray:
    """Total of payments in today's prices, one number per path."""
    return (payments / np.atleast_2d(cpi_ratio)).sum(axis=1)


def constant_inflation_ratio(annual_infl_pct: float, n: int) -> np.ndarray:
    t = np.arange(1, n + 1)
    return ((1 + annual_infl_pct / 100) ** (t / 12))[None, :]


# ---------------------------------------------------------------- break-even
def real_cost_fixed(principal, fixed_rate_pct, annual_infl_pct, n):
    ratio = constant_inflation_ratio(annual_infl_pct, n)
    return real_cost(payments_fixed(principal, fixed_rate_pct, n), ratio)[0]


def real_cost_linked(principal, real_rate_pct, n):
    # under any inflation path the real payment is constant -> cost does not depend on inflation
    return float(annuity_payment(principal, real_rate_pct / 1200, n) * n)


def breakeven_inflation(principal, fixed_rate_pct, linked_real_rate_pct, n):
    """Constant annual inflation at which fixed and CPI-linked loans cost the same."""
    target = real_cost_linked(principal, linked_real_rate_pct, n)
    f = lambda pi: real_cost_fixed(principal, fixed_rate_pct, pi, n) - target
    return brentq(f, -10, 50)


def breakeven_fixed_rate(principal, linked_real_rate_pct, annual_infl_pct, n):
    """Fixed rate at which the fixed loan costs the same as the CPI-linked loan."""
    target = real_cost_linked(principal, linked_real_rate_pct, n)
    f = lambda r: real_cost_fixed(principal, r, annual_infl_pct, n) - target
    return brentq(f, -5, 60)
