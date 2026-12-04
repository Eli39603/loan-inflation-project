"""Rolling-origin out-of-sample evaluation of the inflation models.

For each forecast origin (every month of the test period) a model simulates
``n_paths`` inflation paths using only data available at that origin. Models are
re-estimated once a year (every January) on an expanding window.

Scored target: cumulative CPI inflation over the next ``h`` months (in %), for
h = 12 and h = 36 - the quantity that drives the cost of a CPI-linked loan.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

LEVELS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def cumulative_pct(log_paths_pct: np.ndarray) -> np.ndarray:
    return 100 * (np.exp(log_paths_pct.sum(axis=1) / 100) - 1)


def pinball(qs: np.ndarray, y: float) -> float:
    d = y - qs
    return float(np.mean(np.maximum(LEVELS * d, (LEVELS - 1) * d)))


def run_backtest(df, model_factories, test_start="2015-01-01", horizons=(12, 36),
                 n_paths=1000, train_start="1994-02-01", seed=0, verbose=True):
    df = df.loc[train_start:]
    H = max(horizons)
    origins = df.loc[pd.Timestamp(test_start) - pd.DateOffset(months=1):].index
    origins = [o for o in origins if df.index.get_loc(o) + min(horizons) < len(df)]
    rows, fitted = [], {}
    for name, factory in model_factories.items():
        rng = np.random.default_rng(seed)
        model, t0 = None, time.time()
        for o in origins:
            hist = df.loc[:o]
            if model is None or o.month == 12:          # refit with data up to December
                model = factory().fit(hist)
            sims = model.simulate(hist, n_paths, H, rng)
            i = df.index.get_loc(o)
            for h in horizons:
                if i + h >= len(df):
                    continue
                actual = 100 * (np.exp(df["infl"].values[i + 1:i + h + 1].sum() / 100) - 1)
                cum = cumulative_pct(sims[:, :h])
                qs = np.quantile(cum, LEVELS)
                rows.append(dict(model=name, origin=o, h=h, actual=actual,
                                 median=qs[LEVELS == 0.5][0], q10=qs[1], q90=qs[-2],
                                 q05=qs[0], q95=qs[-1], pinball=pinball(qs, actual)))
        fitted[name] = model
        if verbose:
            print(f"{name:<20s} done in {time.time() - t0:5.0f}s")
    return pd.DataFrame(rows), fitted


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    g = res.assign(abs_err=(res["median"] - res["actual"]).abs(),
                   in80=(res["actual"] >= res["q10"]) & (res["actual"] <= res["q90"]),
                   in90=(res["actual"] >= res["q05"]) & (res["actual"] <= res["q95"]))
    out = g.groupby(["h", "model"]).agg(pinball=("pinball", "mean"), MAE_median=("abs_err", "mean"),
                                        coverage_80=("in80", "mean"), coverage_90=("in90", "mean"),
                                        n=("pinball", "size"))
    return out.round(3).sort_values(["h", "pinball"])
