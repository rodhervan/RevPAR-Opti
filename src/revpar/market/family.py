"""A family of hotel markets for training one agent that serves any hotel
(pre-registration §13, X5).

Each episode draws a market: rival group, room counts, demand per room, price level and
WTP dispersion. The agent observes the lagged (or blind) market observation plus two
things a hotelier knows from its own records: its room count and its usual demand per
room. Prices are normalised by the market's own bounds, so the policy works in relative
prices and one agent can serve markets at different price levels.

`FamilyMarketEnv(regime, fixed=params)` runs one fixed market (used for test markets);
`build_config` with the right parameters reproduces the k = all and X2 presets exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import (V2_BASE_ARRIVALS, V2_RESORT_PROFILE, MarketConfig, preset_v2)
from .env import CompetitiveHotelMarketEnv

BASE_ROOMS = 400            # 4 hotels x 100 rooms: the market the frozen arrivals were solved for
CAP_RANGE = (60, 226)
TAU_RANGE = (0.6, 1.7)
LAM_RANGE = (0.6, 1.4)
SIGMA_MULT_RANGE = (1.0, 2.97)


@dataclass(frozen=True)
class FamilyParams:
    roster: str = "R1"
    caps: tuple = (100, 100, 100, 100)     # learner first
    tau: float = 1.0                      # demand per room relative to the medium cell
    lam: float = 1.0                      # price level relative to NYC
    wtp_sigma_mult: float = 1.0
    curve: str = "city"                   # booking curve: "city" (training) or "resort" (test)


def sample_params(rng) -> FamilyParams:
    return FamilyParams(
        roster="R1" if rng.random() < 0.5 else "R0",
        caps=tuple(int(rng.integers(CAP_RANGE[0], CAP_RANGE[1] + 1)) for _ in range(4)),
        tau=float(rng.uniform(*TAU_RANGE)),
        lam=float(rng.uniform(*LAM_RANGE)),
        wtp_sigma_mult=float(rng.uniform(*SIGMA_MULT_RANGE)),
    )


def build_config(p: FamilyParams, regime: str = "lagged"):
    cfg = preset_v2("medium", p.roster, consideration_k=None, wtp_sigma_mult=p.wtp_sigma_mult,
                    curve=p.curve)
    hotels = []
    for h, cap in zip(cfg.hotels, p.caps):
        bp = dict(h.behavior_params)
        if "anchor" in bp:
            bp["anchor"] = bp["anchor"] * p.lam
        hotels.append(replace(h, capacity=int(cap), unit_cost=h.unit_cost * p.lam, behavior_params=bp))
    scale = sum(p.caps) / BASE_ROOMS * p.tau
    d = cfg.demand
    demand = replace(
        d,
        arrivals=(V2_BASE_ARRIVALS[0], V2_BASE_ARRIVALS[1] * scale, V2_BASE_ARRIVALS[2] * scale),
        wtp=(d.wtp[0], d.wtp[1] * p.lam, d.wtp[2]),
        wtp_by_lead={b: (s[0], s[1] * p.lam, s[2]) for b, s in d.wtp_by_lead.items()},
    )
    mk = cfg.market
    market = replace(mk, price_min=mk.price_min * p.lam, price_max=mk.price_max * p.lam,
                     information_regime=regime)
    return replace(cfg, hotels=hotels, demand=demand, market=market)


class FamilyMarketEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, regime: str = "lagged", fixed: FamilyParams | None = None, seed: int | None = None,
                 reward_scale: float = 1.0):
        super().__init__()
        self.regime, self.fixed, self.reward_scale = regime, fixed, reward_scale
        self._prng = np.random.default_rng(seed)
        self.inner = CompetitiveHotelMarketEnv(self._config(fixed or FamilyParams()))
        self.action_space = self.inner.action_space
        n = self.inner.observation_space.shape[0] + 2
        self.observation_space = spaces.Box(low=np.zeros(n, np.float32), high=np.ones(n, np.float32),
                                            dtype=np.float32)
        self.params = fixed or FamilyParams()

    def _config(self, p: FamilyParams):
        cfg = build_config(p, self.regime)
        return replace(cfg, market=replace(cfg.market, reward_scale=self.reward_scale))

    def _features(self) -> np.ndarray:
        return np.array([min(1.0, self.params.caps[0] / 250.0), min(1.0, self.params.tau / 2.0)],
                        dtype=np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None and self.fixed is None:
            self._prng = np.random.default_rng(seed)
        self.params = self.fixed or sample_params(self._prng)
        self.inner = CompetitiveHotelMarketEnv(self._config(self.params))
        obs, info = self.inner.reset(seed=seed if seed is not None else int(self._prng.integers(2**31)))
        info = {**info, "family_params": self.params}
        return np.concatenate([obs, self._features()]), info

    def step(self, action):
        obs, r, term, trunc, info = self.inner.step(action)
        return np.concatenate([obs, self._features()]), r, term, trunc, info

    # evaluation helpers read these through the wrapper
    @property
    def mkt(self) -> MarketConfig:
        return self.inner.mkt

    def __getattr__(self, name):
        if name in ("inner",):
            raise AttributeError(name)
        return getattr(self.inner, name)
