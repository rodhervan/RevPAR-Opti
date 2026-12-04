"""Competitive hotel market environment (single-learner POMDP, design doc §2–3, §6).

Each period: competitors price via their rules (acting on LAGGED public
info), the learner prices via its action, customers arrive and choose,
capacities deplete, the learner earns its revenue as reward.

Observation (Box, all normalized to [0, 1]):
    [ t/T,
      own capacity fraction,
      own last price (price-range normalized),
      own sales history, W entries newest-first (normalized by capacity),
      competitor prices (N-1 entries, per the information regime),
      market median of those prices ]

A hidden episode demand level (DemandConfig.episode_multiplier, base level
m_bar; with Demand v2's level_ar1 the level in force is
m_t = m_bar * exp(x_t), x_{t+1} = phi * x_t + sigma_x * eps) is drawn at
reset and scales every period's arrivals; it never appears in the
observation — the sales-history window is what makes inferring it feasible
(docs/rl_market_model.md §3, §5).

Notation (course text, Ch. 4; docs/mdp_formulation_book_notation.md):
epochs E = {1..T} with lead ell(t) = T - t + 1 (this class's `t` counter is
the lead); state X_t = (m_bar, x_t, capacities, last prices, learner sales
window, rule states); decision set A_t(i) = [price_min, price_max];
immediate return c_t(i, a) = reward_scale * (a - unit_cost) * E[q_L];
transition probability p_t(j | i, a) with the competitor rules folded in;
observation Y_t = _obs(...) (an extension of the text).

Information regimes:
    "lagged" (default) — competitors' PREVIOUS-period prices (rate shopping)
    "full"             — competitors' CURRENT-period prices (they commit
                         first each period, so this is well-defined)
    "blind"            — competitor entries and median are zeroed
Exploratory variants (config.EXPLORE_REGIMES) mask some rivals
(MarketConfig.observe_rivals) or put the true demand level in the median slot
(MarketConfig.observe_level); the observation size never changes.

If no hotel has behavior "learner", the env still runs (ZI/rule-only
markets for Phase-2 validation): call step() with any action; it is ignored.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .behaviors import make_behavior
from .config import ExperimentConfig, sample
from .demand import allocate_period, allocate_period_crn


class CompetitiveHotelMarketEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: ExperimentConfig):
        super().__init__()
        self.cfg = cfg
        self.mkt = cfg.market
        self.hotels = list(cfg.hotels)
        self.n = len(self.hotels)
        self.names = [h.name for h in self.hotels]
        self.tiers = [h.quality_tier for h in self.hotels]
        self.learner_idx = next(
            (i for i, h in enumerate(self.hotels) if h.behavior == "learner"), None
        )

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.window = max(1, self.mkt.sales_history)
        obs_dim = 3 + self.window + (self.n - 1) + 1
        self.observation_space = spaces.Box(
            low=np.zeros(obs_dim, dtype=np.float32),
            high=np.ones(obs_dim, dtype=np.float32),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ #

    def _price_from_action(self, action) -> float:
        a = float(np.clip(np.asarray(action).flat[0], -1.0, 1.0))
        return self.mkt.price_min + 0.5 * (a + 1.0) * (self.mkt.price_max - self.mkt.price_min)

    def _norm_price(self, p: float) -> float:
        return (p - self.mkt.price_min) / (self.mkt.price_max - self.mkt.price_min)

    def _public(self) -> dict:
        """Lagged public info for behaviors."""
        return {"prices": dict(zip(self.names, self.last_prices))}

    def _own(self, i: int) -> dict:
        return {
            "name": self.names[i],
            "capacity": self.capacities[i],
            "initial_capacity": self.hotels[i].capacity,
            "t": self.t,
            "horizon": self.mkt.horizon,
            "last_price": self.last_prices[i],
            "cum_sales": self.cum_sales[i],
            # TRUE current demand level; only informed rules may read it (with noise)
            "demand_level": self.current_level,
        }

    def _obs(self, competitor_prices: list[float]) -> np.ndarray:
        li = self.learner_idx if self.learner_idx is not None else 0
        regime = self.mkt.information_regime
        if regime == "blind":
            comp = [0.0] * (self.n - 1)
            median = 0.0
        else:
            shown = self.mkt.observe_rivals
            visible = [shown is None or self.names[j] in shown
                       for j in range(self.n) if j != li]
            comp = [self._norm_price(p) for j, p in enumerate(competitor_prices) if j != li]
            seen = [c for c, v in zip(comp, visible) if v]
            comp = [c if v else 0.0 for c, v in zip(comp, visible)]
            median = float(np.median(seen)) if seen else 0.0
        if self.mkt.observe_level:
            # true current demand level m_t (about 0.6-1.5 at sigma-hat), scaled by 1/2
            median = self.current_level / 2.0
        own_cap = self.capacities[li] / max(1, self.hotels[li].capacity)
        cap0 = max(1, self.hotels[li].capacity)
        return np.array(
            [
                self.t / self.mkt.horizon,
                own_cap,
                self._norm_price(self.last_prices[li]),
                *[min(1.0, s / cap0) for s in self.sales_history],  # newest first
                *[min(max(c, 0.0), 1.0) for c in comp],
                min(max(median, 0.0), 1.0),
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ #

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None
              ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self.t = self.mkt.horizon
        self.capacities = [h.capacity for h in self.hotels]
        self.cum_sales = [0] * self.n
        self.cum_revenue = [0.0] * self.n
        mid = (self.mkt.price_min + self.mkt.price_max) / 2
        self.last_prices = [mid] * self.n
        self.last_sales = [0] * self.n
        self.sales_history = [0] * self.window  # learner's own, newest first
        self.total_lost = 0
        self.total_surplus = 0.0
        # Fixed-customer mode: one stream for the demand path, one per period for the
        # customers (created in step), one per rival. Default: everything from np_random.
        if self.mkt.crn:
            self._crn_base = int(seed) if seed is not None else int(self.np_random.integers(2**31))
            self._level_rng = np.random.default_rng([self._crn_base, 1])
        else:
            self._level_rng = self.np_random
        # Hidden episode demand level (frozen; scales all arrivals this episode)
        self.episode_multiplier = max(0.0, sample(
            self.cfg.demand.episode_multiplier, self._level_rng))
        # Demand v2: the level evolves as m * exp(x_t), x AR(1) (None -> constant m)
        self._level_x = 0.0
        self.current_level = self.episode_multiplier

        self.behaviors = {
            i: make_behavior(h.behavior,
                             np.random.default_rng([self._crn_base, 3, i]) if self.mkt.crn else self.np_random,
                             self.mkt.price_min, self.mkt.price_max,
                             h.behavior_params)
            for i, h in enumerate(self.hotels) if h.behavior != "learner"
        }
        # For the "full" regime we need competitors' current prices in the obs:
        self._pending_comp_prices = self._decide_competitor_prices()
        obs_prices = (self._pending_comp_prices
                      if self.mkt.information_regime == "full" else self.last_prices)
        return self._obs(obs_prices), {
            "names": self.names,
            "episode_multiplier": self.episode_multiplier,
        }

    def _decide_competitor_prices(self) -> list[float]:
        """Competitors commit using lagged public info; learner slot holds
        its last price as placeholder."""
        prices = list(self.last_prices)
        public = self._public()
        for i, beh in self.behaviors.items():
            raw = beh.price(self._own(i), public)
            prices[i] = float(min(max(raw, self.mkt.price_min), self.mkt.price_max))
        return prices

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        prices = self._pending_comp_prices
        if self.learner_idx is not None:
            if self.capacities[self.learner_idx] > 0:
                prices[self.learner_idx] = self._price_from_action(action)
            else:   # sold out (only reachable with end_on_learner_sellout=False)
                prices[self.learner_idx] = self.last_prices[self.learner_idx]

        if self.mkt.crn:
            sales, lost, surplus = allocate_period_crn(
                self.cfg.demand, prices, self.capacities, self.tiers,
                np.random.default_rng([self._crn_base, 2, self.t]),
                multiplier=self.current_level, lead=self.t, horizon=self.mkt.horizon,
            )
        else:
            sales, lost, surplus = allocate_period(
                self.cfg.demand, prices, self.capacities, self.tiers, self.np_random,
                multiplier=self.current_level, lead=self.t, horizon=self.mkt.horizon,
            )
        ar1 = self.cfg.demand.level_ar1
        if ar1 is not None:
            rho, sigma = ar1
            self._level_x = rho * self._level_x + sigma * float(self._level_rng.normal())
            self.current_level = max(0.05, self.episode_multiplier * float(np.exp(self._level_x)))
        for i in range(self.n):
            self.capacities[i] -= sales[i]
            self.cum_sales[i] += sales[i]
            self.cum_revenue[i] += prices[i] * sales[i]
        self.total_lost += lost
        self.total_surplus += surplus

        li = self.learner_idx
        revenue = prices[li] * sales[li] if li is not None else 0.0
        # Reward is PROFIT: (price - unit_cost) * sales. unit_cost defaults to 0,
        # in which case reward == revenue; KPIs always report revenue separately.
        profit = (prices[li] - self.hotels[li].unit_cost) * sales[li] if li is not None else 0.0
        reward = profit * self.mkt.reward_scale

        self.last_prices = list(prices)
        self.last_sales = list(sales)
        if self.learner_idx is not None:
            self.sales_history = [sales[self.learner_idx]] + self.sales_history[:-1]
        self.t -= 1
        terminated = bool(
            self.t <= 0
            or (li is not None and self.capacities[li] <= 0 and self.mkt.end_on_learner_sellout)
        )

        info: Dict[str, Any] = {
            "prices": dict(zip(self.names, prices)),
            "sales": dict(zip(self.names, sales)),
            "lost_customers": lost,
            "learner_revenue": revenue,
            "learner_profit": profit,
            "demand_level": self.current_level,
            "t": self.t,
        }
        if terminated:
            info["episode"] = self.episode_kpis()

        if not terminated:
            self._pending_comp_prices = self._decide_competitor_prices()
            obs_prices = (self._pending_comp_prices
                          if self.mkt.information_regime == "full" else self.last_prices)
        else:
            obs_prices = self.last_prices
        return self._obs(obs_prices), reward, terminated, False, info

    # ------------------------------------------------------------------ #

    def episode_kpis(self) -> dict:
        """Per-hotel and market KPIs at episode end (design doc §8)."""
        total_sales = sum(self.cum_sales)
        per_hotel = {}
        for i, h in enumerate(self.hotels):
            occ = self.cum_sales[i] / max(1, h.capacity)
            adr = self.cum_revenue[i] / self.cum_sales[i] if self.cum_sales[i] else 0.0
            per_hotel[h.name] = {
                "revenue": round(self.cum_revenue[i], 2),
                "profit": round(self.cum_revenue[i] - h.unit_cost * self.cum_sales[i], 2),
                "revpar": round(self.cum_revenue[i] / max(1, h.capacity), 2),
                "occupancy": round(occ, 4),
                "adr": round(adr, 2),
                "market_share": round(self.cum_sales[i] / total_sales, 4) if total_sales else 0.0,
            }
        return {
            "hotels": per_hotel,
            "market_revenue": round(sum(self.cum_revenue), 2),
            "lost_customers": self.total_lost,
            "consumer_surplus": round(self.total_surplus, 2),
            "episode_multiplier": round(self.episode_multiplier, 4),
        }
