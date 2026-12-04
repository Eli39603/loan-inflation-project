"""Probabilistic models of monthly Israeli inflation.

Every model works on *seasonally adjusted* monthly log-inflation (in %):
    y_sa[t] = infl[t] - seasonal[month(t)]
and exposes the same interface:

    model.fit(train_df)                       # train_df: output of data.load_data, up to the origin
    paths = model.simulate(hist_df, n_paths, horizon, rng)
        -> np.ndarray (n_paths, horizon) of monthly log-inflation in % (seasonality added back)

``hist_df`` may be longer than ``train_df`` (the model then conditions on newer data
with the parameters estimated at the last fit) - this is how the back-test re-fits
once a year but forecasts every month.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
# imported eagerly: statsmodels installs its own "always" warning filters on first import,
# which would override _quiet if the import happened inside a fit
from arch import arch_model
from statsmodels.tsa.api import VAR
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _quiet(fn):
    """Run a fit/simulate call without statsmodels/arch optimiser warnings.
    (statsmodels sets its own 'always' filters on import, so a module-level filter is not enough.)"""
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------------- seasonality
class Seasonal:
    def fit(self, df: pd.DataFrame):
        y = df["infl"]
        eff = y.groupby(y.index.month).mean()
        self.effects = eff - eff.mean()
        return self

    def remove(self, df: pd.DataFrame) -> pd.Series:
        return df["infl"] - self.effects.reindex(df.index.month).values

    def add_future(self, last_date: pd.Timestamp, horizon: int) -> np.ndarray:
        months = pd.date_range(last_date, periods=horizon + 1, freq="MS")[1:].month
        return self.effects.reindex(months).values


class BaseModel:
    name = "base"

    @_quiet
    def fit(self, train_df):
        self.seas = Seasonal().fit(train_df)
        self._fit(self.seas.remove(train_df), train_df)
        return self

    @_quiet
    def simulate(self, hist_df, n_paths, horizon, rng):
        y = self.seas.remove(hist_df)
        sims = self._simulate(y, hist_df, n_paths, horizon, rng)
        return sims + self.seas.add_future(hist_df.index[-1], horizon)[None, :]


# --------------------------------------------------------------------------- 0. naive
class NaiveModel(BaseModel):
    """i.i.d. normal with the mean / std of the last 36 months (benchmark)."""
    name = "Naive (36m)"

    def _fit(self, y, df):
        pass

    def _simulate(self, y, df, n_paths, horizon, rng):
        w = y.iloc[-36:]
        return rng.normal(w.mean(), w.std(), size=(n_paths, horizon))


# --------------------------------------------------------------------------- 1. ARMA
class ARMAModel(BaseModel):
    name = "ARIMA"

    def __init__(self, order=None):
        self.order = order

    def _fit(self, y, df):
        if self.order is None:  # pick (p, q) by AIC at the first fit, keep it afterwards
            best = None
            for p in range(3):
                for q in range(3):
                    r = SARIMAX(y.values, order=(p, 0, q), trend="c").fit(disp=False)
                    if best is None or r.aic < best[0]:
                        best = (r.aic, (p, 0, q))
            self.order = best[1]
        self.res = SARIMAX(y.values, order=self.order, trend="c").fit(disp=False)

    def _simulate(self, y, df, n_paths, horizon, rng):
        # y_t = c + sum(phi_i y_{t-i}) + e_t + sum(theta_j e_{t-j}),  e_t ~ N(0, sigma2)
        r = self.res.apply(y.values)                      # same parameters, newer data
        p, _, q = self.order
        c = r.params[0]
        phi, theta = r.params[1:1 + p], r.params[1 + p:1 + p + q]
        sigma = np.sqrt(r.params[-1])
        ylag = np.repeat(y.values[::-1][:max(p, 1)][None], n_paths, 0)       # newest first
        elag = np.repeat(np.asarray(r.resid)[::-1][:max(q, 1)][None], n_paths, 0)
        out = np.empty((n_paths, horizon))
        for t in range(horizon):
            e = rng.standard_normal(n_paths) * sigma
            v = c + ylag[:, :p] @ phi + elag[:, :q] @ theta + e
            out[:, t] = v
            ylag = np.concatenate([v[:, None], ylag[:, :-1]], 1)
            elag = np.concatenate([e[:, None], elag[:, :-1]], 1)
        return out


# --------------------------------------------------------------------------- 2. GARCH
class GARCHModel(BaseModel):
    """AR(1) mean + GARCH(1,1) volatility, Student-t shocks."""
    name = "AR-GARCH"
    SCALE = 10.0  # arch prefers data with variance ~1

    def _spec(self, y):
        return arch_model(y.values * self.SCALE, mean="AR", lags=1, vol="GARCH",
                          p=1, q=1, dist="t", rescale=False)

    def _fit(self, y, df):
        self.params = self._spec(y).fit(disp="off").params

    def _simulate(self, y, df, n_paths, horizon, rng):
        am = self._spec(y)
        fc = am.forecast(params=self.params, horizon=horizon, method="simulation",
                         simulations=n_paths, reindex=False,
                         rng=lambda size: rng.standard_t(self.params["nu"], size=size)
                         * np.sqrt((self.params["nu"] - 2) / self.params["nu"]))
        return fc.simulations.values[-1] / self.SCALE


# --------------------------------------------------------------------------- 3. Regime switching
class RegimeSwitchingModel(BaseModel):
    """Hamilton (1989) 2-regime Markov-switching AR(1): regime-dependent mean and variance."""
    name = "Regime-Switching"

    def _mod(self, y):
        return MarkovAutoregression(y.values, k_regimes=2, order=1,
                                    switching_ar=False, switching_variance=True)

    def _fit(self, y, df):
        mod = self._mod(y)
        res = mod.fit(search_reps=20, disp=False)
        p = dict(zip(mod.param_names, res.params))
        self.params = res.params
        P = np.array([[p["p[0->0]"], 1 - p["p[0->0]"]],
                      [p["p[1->0]"], 1 - p["p[1->0]"]]])   # P[i, j] = Pr(j | i)
        self.P = P
        self.mu = np.array([p["const[0]"], p["const[1]"]])
        self.sigma = np.sqrt([p["sigma2[0]"], p["sigma2[1]"]])
        self.phi = p["ar.L1"]

    @_quiet
    def regime_probs(self, y):
        """Smoothed probability of each regime over the sample."""
        return self._mod(y).smooth(self.params).smoothed_marginal_probabilities

    def _simulate(self, y, df, n_paths, horizon, rng):
        f = self._mod(y).filter(self.params)
        pr = np.asarray(f.filtered_marginal_probabilities)[-1]
        s = (rng.random(n_paths) > pr[0]).astype(int)          # regime at the origin
        y_prev = np.full(n_paths, y.values[-1])
        out = np.empty((n_paths, horizon))
        for t in range(horizon):
            s_new = (rng.random(n_paths) > self.P[s, 0]).astype(int)
            e = rng.standard_normal(n_paths) * self.sigma[s_new]
            y_new = self.mu[s_new] + self.phi * (y_prev - self.mu[s]) + e
            out[:, t] = y_new
            s, y_prev = s_new, y_new
        return out


# --------------------------------------------------------------------------- 4. VAR
class VARModel(BaseModel):
    """VAR on [seasonally adjusted inflation, monthly change of the BoI rate]."""
    name = "VAR (infl + rate)"

    def _fit(self, y, df):
        X = pd.concat([y, df["boi_rate"].diff()], axis=1).dropna().values
        res = VAR(X).fit(maxlags=6, ic="aic")
        self.p = max(res.k_ar, 1)
        if res.k_ar == 0:
            res = VAR(X).fit(1)
        self.c, self.A = res.intercept, res.coefs           # A: (p, 2, 2)
        self.chol = np.linalg.cholesky(res.sigma_u)

    def _simulate(self, y, df, n_paths, horizon, rng):
        X = pd.concat([y, df["boi_rate"].diff()], axis=1).dropna().values
        lags = np.repeat(X[-self.p:][::-1][None], n_paths, axis=0)  # (n, p, 2), newest first
        out = np.empty((n_paths, horizon))
        for t in range(horizon):
            x = self.c + np.einsum("lij,nlj->ni", self.A, lags)
            x = x + rng.standard_normal((n_paths, 2)) @ self.chol.T
            out[:, t] = x[:, 0]
            lags = np.concatenate([x[:, None], lags[:, :-1]], axis=1)
        return out


# --------------------------------------------------------------------------- policy rate rule
class RateRule:
    """Partial-adjustment policy rule estimated by OLS (inflation-targeting era):
        R_t = c + rho * R_{t-1} + phi * infl_12m_{t-1} + e_t
    Used to generate a BoI rate path that reacts to each simulated inflation path.
    """

    def fit(self, df: pd.DataFrame, start="2003-01-01"):
        d = df.loc[start:, ["boi_rate", "infl_12m"]].dropna()
        X = np.column_stack([np.ones(len(d) - 1), d["boi_rate"].values[:-1], d["infl_12m"].values[:-1]])
        yv = d["boi_rate"].values[1:]
        self.beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        self.resid = yv - X @ self.beta
        self.r2 = 1 - self.resid.var() / yv.var()
        return self

    @property
    def long_run_rate(self):
        c, rho, phi = self.beta
        return lambda infl: (c + phi * infl) / (1 - rho)

    def simulate(self, hist_df, infl_paths, rng, floor=0.1):
        """infl_paths: monthly log-inflation % (n, h). Returns BoI rate paths (n, h)."""
        n, h = infl_paths.shape
        c, rho, phi = self.beta
        past = hist_df["infl"].values[-11:]
        full = np.concatenate([np.repeat(past[None], n, 0), infl_paths], axis=1)
        r = np.full(n, hist_df["boi_rate"].dropna().values[-1])
        infl12_prev = 100 * (np.exp(hist_df["infl"].values[-12:].sum() / 100) - 1)
        infl12_prev = np.full(n, infl12_prev)
        out = np.empty((n, h))
        for t in range(h):
            e = rng.choice(self.resid, size=n)
            r = np.maximum(c + rho * r + phi * infl12_prev + e, floor)
            out[:, t] = r
            # 12 months ending at future month t: full[:, t : t+12]  (11 past months come first)
            infl12_prev = 100 * (np.exp(full[:, t:t + 12].sum(axis=1) / 100) - 1)
        return out


ALL_MODELS = [NaiveModel, ARMAModel, GARCHModel, RegimeSwitchingModel, VARModel]
