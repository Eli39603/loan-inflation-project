"""Quantile LSTM for monthly inflation (PyTorch).

The network reads the last ``WINDOW`` months of seasonally adjusted inflation and
outputs 19 quantiles (5%, 10%, ..., 95%) of next month's value. It is trained with
the pinball (quantile) loss. To produce multi-month scenarios it is run
autoregressively: at every step a value is sampled from the predicted quantile
function (inverse-CDF interpolation) and fed back as input.

A small ensemble (several seeds) is averaged to reduce the variance that comes
from training on only a few hundred monthly observations.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .models import BaseModel

QUANTILES = np.round(np.arange(0.05, 0.951, 0.05), 2)
WINDOW = 24


class _Net(nn.Module):
    def __init__(self, hidden=16, n_q=len(QUANTILES)):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(hidden, n_q)

    def forward(self, x):
        h, _ = self.lstm(x)
        q = self.head(self.drop(h[:, -1]))
        # monotone quantiles: first quantile + cumulative positive increments
        return torch.cat([q[:, :1], q[:, :1] + torch.cumsum(nn.functional.softplus(q[:, 1:]), 1)], 1)


def pinball_loss(pred, target, taus):
    diff = target[:, None] - pred
    return torch.mean(torch.maximum(taus * diff, (taus - 1) * diff))


class QuantileLSTMModel(BaseModel):
    name = "Quantile LSTM"

    def __init__(self, n_seeds=3, epochs=400, lr=5e-3, seed=0):
        self.n_seeds, self.epochs, self.lr, self.seed = n_seeds, epochs, lr, seed

    def _windows(self, z):
        X = np.stack([z[i:i + WINDOW] for i in range(len(z) - WINDOW)])
        return X[..., None].astype(np.float32), z[WINDOW:].astype(np.float32)

    def _fit(self, y, df):
        z = y.values
        self.mu, self.sd = z.mean(), z.std()
        X, t = self._windows((z - self.mu) / self.sd)
        n_val = max(int(0.15 * len(X)), 12)              # last 15% = validation (early stopping)
        Xtr, ttr, Xva, tva = map(torch.tensor, (X[:-n_val], t[:-n_val], X[-n_val:], t[-n_val:]))
        taus = torch.tensor(QUANTILES, dtype=torch.float32)
        self.nets, self.history = [], []
        for s in range(self.n_seeds):
            torch.manual_seed(self.seed + s)
            net = _Net()
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
            best, best_state, hist = np.inf, None, []
            for ep in range(self.epochs):
                net.train(); opt.zero_grad()
                loss = pinball_loss(net(Xtr), ttr, taus)
                loss.backward(); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = pinball_loss(net(Xva), tva, taus).item()
                hist.append((loss.item(), vl))
                if vl < best:
                    best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state); net.eval()
            self.nets.append(net); self.history.append(np.array(hist))

    @torch.no_grad()
    def predict_quantiles(self, windows_std):
        x = torch.tensor(windows_std[..., None], dtype=torch.float32)
        return np.mean([n(x).numpy() for n in self.nets], axis=0)

    @staticmethod
    def _sample(q, u):
        """Inverse-CDF sampling from quantiles q (n, 19) with linear tail extrapolation."""
        taus = QUANTILES
        out = np.empty(len(u))
        lo, hi = u < taus[0], u > taus[-1]
        mid = ~(lo | hi)
        idx = np.clip(np.searchsorted(taus, u[mid]) - 1, 0, len(taus) - 2)
        w = (u[mid] - taus[idx]) / (taus[idx + 1] - taus[idx])
        qm = q[mid]
        out[mid] = qm[np.arange(mid.sum()), idx] * (1 - w) + qm[np.arange(mid.sum()), idx + 1] * w
        slope_lo = (q[lo, 1] - q[lo, 0]) / (taus[1] - taus[0])
        out[lo] = q[lo, 0] - slope_lo * (taus[0] - u[lo])
        slope_hi = (q[hi, -1] - q[hi, -2]) / (taus[-1] - taus[-2])
        out[hi] = q[hi, -1] + slope_hi * (u[hi] - taus[-1])
        return out

    def _simulate(self, y, df, n_paths, horizon, rng):
        z = (y.values[-WINDOW:] - self.mu) / self.sd
        win = np.repeat(z[None], n_paths, axis=0)
        out = np.empty((n_paths, horizon))
        for t in range(horizon):
            q = self.predict_quantiles(win)
            v = self._sample(q, rng.random(n_paths))
            out[:, t] = v
            win = np.concatenate([win[:, 1:], v[:, None]], axis=1)
        return out * self.sd + self.mu
