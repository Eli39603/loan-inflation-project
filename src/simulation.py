"""Monte Carlo: joint inflation + BoI-rate scenarios -> cost of every loan track."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .loans import (PRIME_SPREAD, payments_cpi_linked, payments_fixed,
                    payments_variable, real_cost)


def simulate_scenarios(df, infl_model, rate_rule, n_paths=10_000, horizon=84, seed=42):
    """Returns dict with monthly log-inflation paths, CPI ratio paths and BoI rate paths."""
    rng = np.random.default_rng(seed)
    infl = infl_model.simulate(df, n_paths, horizon, rng)          # (n, h) monthly log %
    cpi_ratio = np.exp(np.cumsum(infl, axis=1) / 100)               # CPI_t / CPI_0
    boi = rate_rule.simulate(df, infl, rng)                         # (n, h) %
    return dict(infl=infl, cpi_ratio=cpi_ratio, boi=boi)


def track_costs(sc, principal, linked_real_rate, prime_spreads=(0.0, -0.5), fixed_rates=(),
                measure="real"):
    """Cost of each track in every scenario -> DataFrame (n_paths x tracks).

    measure="real":    sum of payments in today's prices (borrower whose income follows prices)
    measure="nominal": plain sum of shekels paid      (borrower whose income is fixed in shekels)
    """
    ratio, n_paths = sc["cpi_ratio"], sc["cpi_ratio"].shape[0]
    agg = (lambda p: real_cost(p, ratio)) if measure == "real" else (lambda p: p.sum(axis=1))
    out = {}
    for s in prime_spreads:
        rate = sc["boi"] + PRIME_SPREAD + s
        out[f"Prime {s:+.1f}"] = agg(payments_variable(principal, rate))
    out[f"CPI-linked {linked_real_rate:.1f}%"] = agg(payments_cpi_linked(principal, linked_real_rate, ratio))
    for r in fixed_rates:
        out[f"Fixed {r:.2f}%"] = agg(payments_fixed(principal, r, ratio.shape[1], n_paths))
    return pd.DataFrame(out)


def prob_fixed_beats(sc, principal, other_cost: np.ndarray, fixed_grid):
    """P(fixed loan at rate r is cheaper than the 'other' track) for each r in the grid.
    Compared on real cost, so ``other_cost`` must be real cost as well."""
    ratio = sc["cpi_ratio"]
    probs = []
    for r in fixed_grid:
        c = real_cost(payments_fixed(principal, r, ratio.shape[1], ratio.shape[0]), ratio)
        probs.append(np.mean(c < other_cost))
    return np.array(probs)


def cvar(x: np.ndarray, alpha=0.95) -> float:
    """Mean of the worst (1 - alpha) share of costs."""
    q = np.quantile(x, alpha)
    return float(x[x >= q].mean())
