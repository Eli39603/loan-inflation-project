"""Export simulated scenarios for the web calculator (docs/index.html).

Inflation paths come from the model that won the back-test (ARIMA), and every path gets
its own Bank of Israel rate path from the policy rule - exactly as in the notebook.
Values are stored as base64-encoded int16 arrays to keep the file small:
    infl : monthly log-inflation in % x 1000
    boi  : BoI rate in % x 100
"""
import base64
import json
from pathlib import Path

import numpy as np

from .data import load_data
from .models import ARMAModel, RateRule

ROOT = Path(__file__).resolve().parents[1]
N_PATHS, HORIZON, SEED = 2000, 120, 7


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(a.astype("<i2").tobytes()).decode("ascii")


def main():
    df = load_data(ROOT / "data").loc["1994-02":]
    model = ARMAModel().fit(df)
    rule = RateRule().fit(df)
    rng = np.random.default_rng(SEED)
    infl = model.simulate(df, N_PATHS, HORIZON, rng)
    boi = rule.simulate(df, infl, rng)
    infl_q = np.round(infl * 1000)
    boi_q = np.round(boi * 100)
    assert np.abs(infl_q).max() < 32767 and boi_q.max() < 32767
    out = {
        "model": "ARIMA" + str(model.order),
        "data_until": f"{df.index[-1]:%Y-%m}",
        "boi_today": float(df["boi_rate"].dropna().iloc[-1]),
        "prime_spread": 1.5,
        "n_paths": N_PATHS,
        "horizon": HORIZON,
        "infl": _b64(infl_q),
        "boi": _b64(boi_q),
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    path = ROOT / "docs" / "scenarios.json"
    path.write_text(json.dumps(out), encoding="utf-8")
    print(f"saved {path} ({path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
