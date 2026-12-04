"""Environment wrappers for algorithms that need a different action space.

DiscretePriceEnv: the learner picks one of K prices on a grid (e.g. $10 steps from 50 to
500) instead of a continuous action, which is what value-based methods such as DQN need and
how hotels actually post prices. The underlying market is unchanged.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DiscretePriceEnv(gym.Wrapper):
    def __init__(self, env, step: float = 10.0):
        super().__init__(env)
        m = env.mkt
        self.prices = np.arange(m.price_min, m.price_max + 1e-9, step)
        self.action_space = spaces.Discrete(len(self.prices))
        self._lo, self._hi = m.price_min, m.price_max

    def price(self, action: int) -> float:
        return float(self.prices[int(action)])

    def step(self, action):
        p = self.price(action)
        a = np.array([2.0 * (p - self._lo) / (self._hi - self._lo) - 1.0], dtype=np.float32)
        return self.env.step(a)
