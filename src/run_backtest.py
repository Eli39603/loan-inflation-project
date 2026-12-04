"""Run the full back-test once and cache the results (the notebook loads the cache;
set RUN_BACKTEST = True in the notebook to recompute, ~10-15 min on CPU)."""
from pathlib import Path

from .backtest import run_backtest
from .data import load_data
from .lstm import QuantileLSTMModel
from .models import ALL_MODELS

ROOT = Path(__file__).resolve().parents[1]


def factories():
    f = {M.name: M for M in ALL_MODELS}
    f[QuantileLSTMModel.name] = QuantileLSTMModel
    return f


if __name__ == "__main__":
    df = load_data(ROOT / "data")
    res, _ = run_backtest(df, factories())
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_csv(ROOT / "results" / "backtest.csv", index=False)
    print("saved", len(res), "rows")
