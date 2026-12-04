"""Standalone LSTM demand forecaster for "predict, then optimise" planners (pre-registration §17.4).

The forecaster reads the lagged observation vector the agent sees, one per decision, and
outputs the mean and log-variance of the log demand level of the period being priced. It is
trained per market on simulated history (the same 3,000 nights and random-walk own prices as
the §17.1 rival model). Trained weights are stored under data/forecasters/<key>.pt, where
<key> identifies the market definition; `scripts/train_forecaster.py` builds them.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import ExperimentConfig

STORE = Path(__file__).resolve().parents[3] / "data" / "forecasters"
HIDDEN, EPOCHS, LR, BATCH = 64, 30, 1e-3, 64


def market_key(cfg: ExperimentConfig) -> str:
    m = replace(cfg.market, crn=False, reward_scale=1.0, information_regime="lagged")
    return hashlib.sha1(repr((m, cfg.demand, cfg.hotels)).encode()).hexdigest()[:12]


def history(cfg: ExperimentConfig, nights: int = 3000, seed0: int = 50_000):
    """Observation sequences (lagged regime) and log demand levels from simulated history."""
    from .env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from .planning import BRANCH_OFFSET  # noqa: PLC0415

    c = replace(cfg, market=replace(cfg.market, crn=False, information_regime="lagged"))
    env = CompetitiveHotelMarketEnv(c)
    lo, hi = c.market.price_min, c.market.price_max
    rng = np.random.default_rng([BRANCH_OFFSET + 13])            # the rival model's own-price stream
    X, Y = [], []
    for n in range(nights):
        obs, _ = env.reset(seed=seed0 + n)
        p_own, xs, ys, done = float(rng.uniform(150, 400)), [], [], False
        while not done:
            xs.append(obs.copy())
            ys.append(np.log(max(env.current_level, 0.05)))      # level of the period being priced
            p_own = float(np.clip(p_own + rng.normal(0, 25), lo, hi))
            obs, _, done, _, _ = env.step(np.array([2 * (p_own - lo) / (hi - lo) - 1], dtype=np.float32))
        X.append(np.array(xs, dtype=np.float32))
        Y.append(np.array(ys, dtype=np.float32))
    return X, Y


def _net(n_in: int):
    import torch  # noqa: PLC0415

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = torch.nn.LSTM(n_in, HIDDEN, batch_first=True)
            self.head = torch.nn.Linear(HIDDEN, 2)

        def forward(self, x, state=None):
            h, state = self.lstm(x, state)
            out = self.head(h)
            return out[..., 0], out[..., 1].clamp(-8, 4), state     # mean, log-variance

    return Net()


def train(cfg: ExperimentConfig, out: Path | None = None, nights: int = 3000) -> dict:
    """Fit the forecaster on simulated history; returns a fit report (held-out last 10%)."""
    import torch  # noqa: PLC0415

    torch.manual_seed(0)
    torch.set_num_threads(1)
    X, Y = history(cfg, nights)
    n_val = nights // 10
    pad = max(len(x) for x in X)

    def batch(idx):
        L = [len(X[i]) for i in idx]
        xb = np.zeros((len(idx), pad, X[0].shape[1]), dtype=np.float32)
        yb = np.zeros((len(idx), pad), dtype=np.float32)
        mb = np.zeros((len(idx), pad), dtype=np.float32)
        for k, i in enumerate(idx):
            xb[k, :L[k]], yb[k, :L[k]], mb[k, :L[k]] = X[i], Y[i], 1.0
        return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(mb)

    net = _net(X[0].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    tr = np.arange(nights - n_val)
    rng = np.random.default_rng(0)
    for _ in range(EPOCHS):
        rng.shuffle(tr)
        for s in range(0, len(tr), BATCH):
            xb, yb, mb = batch(tr[s:s + BATCH])
            mu, lv, _ = net(xb)
            loss = (0.5 * (lv + (yb - mu) ** 2 / lv.exp()) * mb).sum() / mb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        xb, yb, mb = batch(np.arange(nights - n_val, nights))
        mu, lv, _ = net(xb)
        rmse = float(torch.sqrt((((yb - mu) ** 2) * mb).sum() / mb.sum()))
        prior = float(torch.sqrt((((yb - (yb * mb).sum() / mb.sum()) ** 2) * mb).sum() / mb.sum()))
    out = out or STORE / f"{market_key(cfg)}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "n_in": X[0].shape[1]}, out)
    return {"file": str(out), "val_rmse_log_level": rmse, "val_rmse_constant": prior}


class Forecaster:
    """Loaded forecaster with a running LSTM state over one night."""

    _cache: dict = {}

    def __init__(self, cfg: ExperimentConfig):
        import torch  # noqa: PLC0415

        key = market_key(cfg)
        if key not in self._cache:
            f = STORE / f"{key}.pt"
            if not f.exists():
                raise FileNotFoundError(f"no forecaster for this market ({f}); run scripts/train_forecaster.py")
            blob = torch.load(f, weights_only=False)
            net = _net(blob["n_in"])
            net.load_state_dict(blob["state"])
            net.eval()
            self._cache[key] = net
        self.net, self.torch = self._cache[key], torch
        self.reset()

    def reset(self) -> None:
        self.state, self.mu, self.sd = None, 0.0, 1.0

    def observe(self, obs) -> None:
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32))[None, None]
            mu, lv, self.state = self.net(x, self.state)
        self.mu, self.sd = float(mu[0, 0]), float(np.exp(0.5 * float(lv[0, 0])))

    def mean_level(self) -> float:
        return float(np.exp(self.mu + 0.5 * self.sd ** 2))

    def draw(self, k: int, rng) -> list[tuple[float, float]]:
        return [(float(np.exp(self.mu + self.sd * rng.normal())), 0.0) for _ in range(k)]
