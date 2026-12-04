"""Download and prepare the two time series used in the project.

* Israeli CPI (general index, code 120010) - Central Bureau of Statistics API.
* Bank of Israel policy rate (series MNT_RIB_BOI_D) - Bank of Israel SDMX API.

Both are saved as monthly CSV files in ``data/`` so the notebook is reproducible
without internet access.
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CBS_URL = (
    "https://api.cbs.gov.il/index/data/price?id=120010&format=json&download=false"
    "&startPeriod=01-{start}&endPeriod=12-2100&PageSize=1000&Page={page}"
)
BOI_URL = (
    "https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/data/dataflow/"
    "BOI.STATISTICS/BR/1.0/MNT_RIB_BOI_D?format=csv&startperiod=1990-01-01"
)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "loan-inflation-project"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download_cpi(start_year: int = 1990) -> pd.DataFrame:
    """Monthly CPI percent change, chained into an index (Jan of start year = 100 before change)."""
    rows, page = [], 1
    while True:
        d = json.loads(_get(CBS_URL.format(start=start_year, page=page)).decode("utf-8"))
        for rec in d["month"][0]["date"]:
            rows.append({"date": pd.Timestamp(rec["year"], rec["month"], 1),
                         "cpi_mom_pct": rec["percent"]})
        if d["paging"]["next_url"] is None:
            break
        page += 1
    df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").set_index("date")
    # chain the published monthly % changes into an index
    df["cpi_index"] = 100 * np.cumprod(1 + df["cpi_mom_pct"] / 100)
    return df


def download_boi_rate() -> pd.DataFrame:
    """Daily policy rate -> month-end level (percent)."""
    raw = pd.read_csv(io.BytesIO(_get(BOI_URL)), usecols=["TIME_PERIOD", "OBS_VALUE"])
    raw["TIME_PERIOD"] = pd.to_datetime(raw["TIME_PERIOD"])
    s = raw.set_index("TIME_PERIOD")["OBS_VALUE"].sort_index()
    m = s.resample("MS").last()  # value in force at the end of each month, dated to month start
    return m.rename("boi_rate").to_frame()


def refresh_data(data_dir: str | Path) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    download_cpi().to_csv(data_dir / "cpi_israel_monthly.csv")
    download_boi_rate().to_csv(data_dir / "boi_rate_monthly.csv")


def load_data(data_dir: str | Path) -> pd.DataFrame:
    """Merged monthly frame: cpi_mom_pct, cpi_index, boi_rate, infl (log % change), infl_12m."""
    data_dir = Path(data_dir)
    cpi = pd.read_csv(data_dir / "cpi_israel_monthly.csv", index_col=0, parse_dates=True)
    rate = pd.read_csv(data_dir / "boi_rate_monthly.csv", index_col=0, parse_dates=True)
    df = cpi.join(rate, how="left")
    df["infl"] = 100 * np.log1p(df["cpi_mom_pct"] / 100)          # monthly log inflation, %
    df["infl_12m"] = 100 * (df["cpi_index"] / df["cpi_index"].shift(12) - 1)
    df.index.freq = "MS"
    return df


if __name__ == "__main__":
    refresh_data(Path(__file__).resolve().parents[1] / "data")
