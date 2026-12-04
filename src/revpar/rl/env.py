"""Calibrated hotel pricing environment (Step B of transfer-and-rescale).

Same MDP skeleton as the legacy `RL/hotel_pricing_env.py` (one stay night
sold over a booking horizon; obs = [capacity frac, time frac, demand index];
continuous or discrete price action; reward = revenue) so that LP/stochastic
/RL comparisons remain structurally identical — but every demand internal is
calibrated instead of invented. In the notation of the course text
(docs/mdp_formulation_book_notation.md §4): epochs E = {1..T} with lead
ell(t) = T - t + 1 (`current_time`); state X_t = (C_t, m_t), fully observed;
decision a in A_t(i) = [min_price, max_price]; immediate return
c_t(i, a) = a * E[min(N_t, C_t)], N_t ~ Poisson(mu_t(a, m)); transition
probability p_t((C - k, m) | (C, m), a) = truncated Poisson; undiscounted.

- Arrival intensity per lead day  <- 119k lead-time profile
- Price response                  <- power law, elasticity -0.4 (sweep to -2.0)
- Cancellations                   <- lead-dependent hazard, binomial thinning
- Episode demand index            <- day-of-week multiplier x optional event
                                     uplift x idiosyncratic draw
- Scale                           <- pinned to NYC 2025 anchors
                                     (84.1% occupancy at $333.71 ADR)

Differences from the legacy env, both deliberate:
1. `context_drift` defaults to 0.0 — the episode's demand level is FROZEN
   unless explicitly enabled (fixes the VSS experiment flaw where the env
   random-walked while WS/RP/EEV assumed a fixed context).
2. Reward counts NET sales (post-cancellation). Set `cancellations: False`
   to recover gross behavior.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from revpar.demand.curves import (
    DOW_DEMAND_MULT,
    CalibratedDemand,
)

DOW_NAMES = list(DOW_DEMAND_MULT)  # Monday..Sunday


class CalibratedHotelPricingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    # Bounds of the episode demand multiplier used to normalize the obs feature.
    MULT_LO, MULT_HI = 0.4, 3.0

    def __init__(self, env_config: Dict[str, Any] | None = None):
        super().__init__()
        cfg = env_config or {}

        self.capacity = cfg.get("capacity", 100)
        self.horizon = cfg.get("horizon", 60)
        self.min_price = cfg.get("min_price", 100.0)   # NYC snapshot p5 ~ $140
        self.max_price = cfg.get("max_price", 900.0)   # NYC snapshot p95 ~ $865
        self.context_drift = cfg.get("context_drift", 0.0)
        # Reward given to the AGENT is revenue * reward_scale (PPO value
        # functions are unstable on raw dollar magnitudes). info["revenue"]
        # always stays in dollars — evaluation must sum info, not rewards.
        self.reward_scale = cfg.get("reward_scale", 1.0)

        # Episode demand-index composition
        self.idio_range = cfg.get("idio_range", (0.8, 1.2))
        self.event_prob = cfg.get("event_prob", 0.10)
        self.event_uplift = cfg.get("event_uplift", 1.5)

        self.demand = CalibratedDemand(
            capacity=self.capacity,
            horizon=self.horizon,
            elasticity=cfg.get("elasticity", -0.4),
            ref_price=cfg.get("ref_price", 333.71),
            target_occupancy=cfg.get("target_occupancy", 0.841),
            cancellations=cfg.get("cancellations", True),
        )

        self.action_type = cfg.get("action_type", "continuous")
        if self.action_type == "discrete":
            self.num_prices = cfg.get("num_prices", 11)
            self.price_grid = np.linspace(self.min_price, self.max_price, self.num_prices)
            self.action_space = spaces.Discrete(self.num_prices)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # obs = [capacity fraction, time fraction, normalized demand index]
        self.observation_space = spaces.Box(
            low=np.zeros(3, dtype=np.float32),
            high=np.ones(3, dtype=np.float32),
            dtype=np.float32,
        )

        self.current_capacity = self.capacity
        self.current_time = self.horizon
        self.episode_multiplier = 1.0
        self.stay_dow = "Friday"

    # ------------------------------------------------------------------ #

    def _get_price_from_action(self, action) -> float:
        if self.action_type == "discrete":
            return float(self.price_grid[int(action)])
        a = float(np.clip(np.asarray(action).flat[0], -1.0, 1.0))
        return self.min_price + 0.5 * (a + 1.0) * (self.max_price - self.min_price)

    def _obs(self) -> np.ndarray:
        norm_mult = (self.episode_multiplier - self.MULT_LO) / (self.MULT_HI - self.MULT_LO)
        return np.array(
            [
                self.current_capacity / float(self.capacity),
                self.current_time / float(self.horizon),
                float(np.clip(norm_mult, 0.0, 1.0)),
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ #

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        options = options or {}

        self.current_capacity = self.capacity
        self.current_time = self.horizon

        self.stay_dow = options.get(
            "dow", DOW_NAMES[int(self.np_random.integers(0, 7))]
        )
        idio = float(self.np_random.uniform(*self.idio_range))
        is_event = bool(options.get(
            "event", self.np_random.random() < self.event_prob
        ))
        event_mult = self.event_uplift if is_event else 1.0
        self.episode_multiplier = float(options.get(
            "multiplier", DOW_DEMAND_MULT[self.stay_dow] * idio * event_mult
        ))

        info = {
            "stay_dow": self.stay_dow,
            "is_event": is_event,
            "episode_multiplier": self.episode_multiplier,
            "capacity": self.current_capacity,
            "time_to_stay": self.current_time,
        }
        return self._obs(), info

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        price = self._get_price_from_action(action)
        lead = self.current_time  # days before stay

        lam = self.demand.expected_gross(price, lead, self.episode_multiplier)
        gross = int(self.np_random.poisson(max(lam, 1e-9)))
        survival = self.demand.survival(lead)
        net = int(self.np_random.binomial(gross, survival)) if gross else 0

        sales = min(net, self.current_capacity)
        self.current_capacity -= sales
        self.current_time -= 1

        if self.context_drift > 0.0:
            drift = float(self.np_random.normal(0.0, self.context_drift))
            self.episode_multiplier = float(
                np.clip(self.episode_multiplier + drift, self.MULT_LO, self.MULT_HI)
            )

        revenue = price * sales
        terminated = bool(self.current_time <= 0 or self.current_capacity <= 0)

        info = {
            "price_set": price,
            "gross_demand": gross,
            "net_demand": net,
            "sales": sales,
            "revenue": revenue,
            "remaining_capacity": self.current_capacity,
            "time_to_stay": self.current_time,
            "occupancy": (self.capacity - self.current_capacity) / self.capacity,
        }
        return self._obs(), revenue * self.reward_scale, terminated, False, info
