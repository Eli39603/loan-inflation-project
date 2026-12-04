import numpy as np
import pandas as pd
import pytest

from src.loans import (annuity_payment, breakeven_fixed_rate, breakeven_inflation,
                       constant_inflation_ratio, payments_cpi_linked, payments_fixed,
                       payments_variable, real_cost, real_cost_fixed, real_cost_linked)
from src.optimize import mean_cvar_mix, min_cost_given_cvar

L, N = 75_000, 84


def test_fixed_payment_known_value():
    # 75,000 at 5% for 84 months -> 1,060.04 per month (standard annuity formula)
    assert payments_fixed(L, 5.0, N)[0, 0] == pytest.approx(1060.04, abs=0.01)


def test_zero_rate_is_straight_division():
    assert annuity_payment(L, 0.0, N) == pytest.approx(L / N)


def test_variable_with_constant_rate_equals_fixed():
    v = payments_variable(L, np.full((1, N), 5.0))
    assert np.allclose(v, payments_fixed(L, 5.0, N))


def test_variable_loan_is_fully_repaid():
    rng = np.random.default_rng(0)
    rates = 3 + 3 * rng.random((5, N))
    pays = payments_variable(L, rates)
    bal = np.full(5, float(L))
    for t in range(N):
        bal = bal * (1 + rates[:, t] / 1200) - pays[:, t]
    assert np.allclose(bal, 0, atol=1e-6)


def test_linked_without_inflation_equals_fixed_at_real_rate():
    c = payments_cpi_linked(L, 0.2, np.ones((1, N)))
    assert np.allclose(c, payments_fixed(L, 0.2, N))


def test_linked_real_cost_does_not_depend_on_inflation():
    for pi in [0.0, 2.0, 8.0]:
        ratio = constant_inflation_ratio(pi, N)
        assert real_cost(payments_cpi_linked(L, 0.2, ratio), ratio)[0] == pytest.approx(
            real_cost_linked(L, 0.2, N))


def test_breakeven_inflation_makes_costs_equal():
    pi = breakeven_inflation(L, 4.0, 0.2, N)
    assert real_cost_fixed(L, 4.0, pi, N) == pytest.approx(real_cost_linked(L, 0.2, N), rel=1e-9)
    # roughly Fisher: (1.04 / 1.002) - 1
    assert pi == pytest.approx(3.86, abs=0.05)


def test_breakeven_directions_are_consistent():
    r = breakeven_fixed_rate(L, 0.2, 2.0, N)
    assert breakeven_inflation(L, r, 0.2, N) == pytest.approx(2.0, abs=1e-6)


def test_optimiser_picks_dominant_track():
    # track A is cheaper in every scenario -> any risk preference chooses 100% A
    rng = np.random.default_rng(1)
    b = 100 + rng.normal(0, 5, 2000)
    costs = pd.DataFrame({"A": b - 10, "B": b})
    for lam in [0.0, 0.5, 1.0]:
        assert mean_cvar_mix(costs, lam)["A"] == pytest.approx(1.0)


def test_cvar_budget_gives_interior_mix():
    # riskless track vs. cheaper risky track -> a mid budget must split the loan
    rng = np.random.default_rng(2)
    costs = pd.DataFrame({"safe": np.full(4000, 100.0), "risky": 95 + rng.normal(0, 10, 4000)})
    w = min_cost_given_cvar(costs, cvar_limit=105.0)
    assert 0.05 < w["risky"] < 0.95
