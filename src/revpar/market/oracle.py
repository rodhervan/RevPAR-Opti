"""Oracle benchmarks for the competitive market (docs/rl_market_model.md §8).

Both oracles are INFORMED: they know the hidden episode demand level m, the
competitor rules and distributions, and (rollout) the full simulator state.
They upper-bound what any realizable policy can achieve and are reported as
ceilings, never as attainable policies.

InformedDPOracle      exact finite-horizon DP on (t, C_L) for rosters whose
                      competitors are MEMORYLESS (prices independent of the
                      price tape: fixed, cost_plus, zi_random). Competitor
                      inventories enter through a certainty-equivalent (CE)
                      availability schedule; the overflow frequency that this
                      approximation ignores is measured and reported.
InformedRolloutOracle general roster (matcher/undercutter/pace): at each
                      step, evaluates each grid price by Monte-Carlo rollouts
                      from a deep copy of the true env state under a base
                      policy, then acts greedily. Policy improvement over the
                      base; near-optimal, not provably optimal.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np

from .behaviors import CostPlus, FixedPrice, ZIRandom
from .config import ExperimentConfig
from .demand import allocate_period
from .env import CompetitiveHotelMarketEnv

MEMORYLESS = (FixedPrice, CostPlus, ZIRandom)


def _learner_index(cfg: ExperimentConfig) -> int:
    idx = next((i for i, h in enumerate(cfg.hotels) if h.behavior == "learner"), None)
    if idx is None:
        raise ValueError("oracle needs a learner slot in the config")
    return idx


def is_memoryless_roster(env: CompetitiveHotelMarketEnv) -> bool:
    return all(isinstance(b, MEMORYLESS) for b in env.behaviors.values())


def _price_to_action(env, price: float) -> np.ndarray:
    a = 2.0 * (price - env.mkt.price_min) / (env.mkt.price_max - env.mkt.price_min) - 1.0
    return np.array([np.clip(a, -1.0, 1.0)], dtype=np.float32)


# --------------------------------------------------------------------------- #
#  Exact informed DP (memoryless rosters)
# --------------------------------------------------------------------------- #

@dataclass
class DPSolution:
    m: float
    price_grid: np.ndarray
    policy: np.ndarray        # [t, C_L] -> price index   (t = periods remaining)
    value: np.ndarray         # [t, C_L] -> expected remaining profit
    overflow_rate: float      # fraction of (episode, period) with a sold-out competitor
    ce_available: np.ndarray  # [t, j] certainty-equivalent competitor availability
    static_value: np.ndarray  # [g] in-model value of "always price g" from full capacity


class InformedDPOracle:
    def __init__(self, cfg: ExperimentConfig, price_grid: np.ndarray | None = None,
                 mc_samples: int = 300, ce_episodes: int = 40, seed: int = 777,
                 m_resolution: float = 0.1):
        """m_resolution: the informed oracle conditions on the demand level
        quantized to this grid (one DP solve per bucket, cached)."""
        self.cfg = cfg
        self.m_resolution = m_resolution
        self.li = _learner_index(cfg)
        self.env = CompetitiveHotelMarketEnv(cfg)
        self.env.reset(seed=seed)
        if not is_memoryless_roster(self.env):
            raise ValueError("InformedDPOracle requires memoryless competitors "
                             "(fixed / cost_plus / zi_random); use InformedRolloutOracle")
        mk = cfg.market
        self.grid = (np.asarray(price_grid, dtype=float) if price_grid is not None
                     else np.linspace(mk.price_min, mk.price_max, 21))
        self.mc = mc_samples
        self.ce_episodes = ce_episodes
        self.rng = np.random.default_rng(seed)
        self._cache: dict[float, DPSolution] = {}
        self.sol: DPSolution | None = None

    def _competitor_prices(self) -> list[float]:
        """Competitor prices are tape-independent for memoryless rules."""
        prices = [0.0] * self.env.n
        own = {"name": "", "capacity": 0, "initial_capacity": 0, "t": 0,
               "horizon": 0, "last_price": 0.0, "cum_sales": 0}
        mk = self.cfg.market
        for j, beh in self.env.behaviors.items():
            raw = beh.price(own, {"prices": {}})
            prices[j] = float(min(max(raw, mk.price_min), mk.price_max))
        return prices

    def _ce_availability(self, m: float) -> tuple[np.ndarray, float]:
        """Certainty-equivalent competitor availability per period, from
        simulating the market under a nominal mid-price learner at demand
        level m; also the overflow (any competitor sold out) frequency."""
        T, n = self.cfg.market.horizon, self.env.n
        hotels = [
            replace(h, behavior="fixed",
                    behavior_params={"price": float(np.median(self.grid))})
            if i == self.li else h
            for i, h in enumerate(self.cfg.hotels)
        ]
        cfg_ce = ExperimentConfig(
            hotels=hotels,
            demand=replace(self.cfg.demand, episode_multiplier=("constant", m)),
            market=self.cfg.market,
        )
        env = CompetitiveHotelMarketEnv(cfg_ce)
        remaining = np.zeros((self.ce_episodes, T + 1, n))
        for e in range(self.ce_episodes):
            env.reset(seed=10_000 + e)
            t = T
            remaining[e, t] = env.capacities
            done = False
            while not done:
                _, _, done, _, _ = env.step(np.zeros(1, dtype=np.float32))
                t -= 1
                remaining[e, t] = env.capacities
        comp = [j for j in range(n) if j != self.li]
        sold_out_any = (remaining[:, 1:, comp] <= 0).any(axis=2)   # periods 1..T
        overflow_rate = float(sold_out_any.mean())
        available = remaining.mean(axis=0) > 0.5                   # [t, n]
        return available, overflow_rate

    def solve(self, m: float) -> DPSolution:
        key = round(round(m / self.m_resolution) * self.m_resolution, 6)
        m = key
        if key in self._cache:
            return self._cache[key]
        T = self.cfg.market.horizon
        learner = self.cfg.hotels[self.li]
        cap, cost = learner.capacity, learner.unit_cost
        available, overflow = self._ce_availability(m)
        G = len(self.grid)
        big = 10 ** 6

        # Empirical learner-demand samples per (periods remaining t, price g)
        demand = np.zeros((T + 1, G, self.mc), dtype=np.int32)
        for t in range(1, T + 1):
            base_caps = [big if (j != self.li and available[t, j]) else 0
                         for j in range(self.env.n)]
            base_caps[self.li] = big
            for g, p in enumerate(self.grid):
                for s in range(self.mc):
                    prices = self._competitor_prices()
                    prices[self.li] = float(p)
                    sales, _, _ = allocate_period(self.cfg.demand, prices, base_caps,
                                                  self.env.tiers, self.rng, multiplier=m)
                    demand[t, g, s] = sales[self.li]

        V = np.zeros((T + 1, cap + 1))
        pol = np.zeros((T + 1, cap + 1), dtype=np.int32)
        c_idx = np.arange(cap + 1)
        # in-model value of each static "always price g" policy (feasible
        # policies, so the optimal V must dominate them — used as a test)
        Vs = np.zeros((G, T + 1, cap + 1))
        for t in range(1, T + 1):
            best = np.full(cap + 1, -np.inf)
            for g, p in enumerate(self.grid):
                sold = np.minimum(demand[t, g][None, :], c_idx[:, None])       # [cap+1, mc]
                cont_idx = c_idx[:, None] - sold
                val = ((p - cost) * sold + V[t - 1][cont_idx]).mean(axis=1)
                Vs[g, t] = ((p - cost) * sold + Vs[g, t - 1][cont_idx]).mean(axis=1)
                better = val > best
                best[better] = val[better]
                pol[t, better] = g
            V[t] = best
        sol = DPSolution(m=m, price_grid=self.grid, policy=pol, value=V,
                         overflow_rate=overflow, ce_available=available,
                         static_value=Vs[:, T, cap])
        self._cache[key] = sol
        return sol

    # -- reset/act policy interface for the evaluation harness
    def reset(self, obs, info):
        self.sol = self.solve(float(info["episode_multiplier"]))

    def act(self, env, obs, info) -> float:
        g = self.sol.policy[env.t, env.capacities[self.li]]
        return float(self.sol.price_grid[g])


# --------------------------------------------------------------------------- #
#  Informed rollout oracle (any roster)
# --------------------------------------------------------------------------- #

class InformedRolloutOracle:
    """Greedy one-step lookahead with Monte-Carlo rollouts from the TRUE env
    state (deep copy), continuing under a static base price. Knows everything.

    NOT a proven upper bound: rollout policy improvement guarantees only
    "at least as good as the base policy". It is a strong informed BENCHMARK
    for reactive rosters (where the exact DP is intractable), and must be
    reported as such (docs/rl_market_model.md §8, tier 3). The base price is
    chosen by an in-env grid search over static prices unless given.
    """

    def __init__(self, cfg: ExperimentConfig, price_grid: np.ndarray | None = None,
                 rollouts: int = 12, base_price: float | None = None, seed: int = 4242,
                 base_search_seeds: int = 40):
        self.cfg = cfg
        self.li = _learner_index(cfg)
        mk = cfg.market
        self.grid = (np.asarray(price_grid, dtype=float) if price_grid is not None
                     else np.linspace(mk.price_min, mk.price_max, 9))
        self.rollouts = rollouts
        self.rng = np.random.default_rng(seed)
        if base_price is None:
            seeds = [seed + i for i in range(base_search_seeds)]
            scores = {float(p): evaluate(cfg, FixedPricePolicy(float(p)), seeds)["profit_mean"]
                      for p in self.grid}
            base_price = max(scores, key=scores.get)
        self.base_price = float(base_price)

    def reset(self, obs, info):
        pass

    def _rollout_value(self, env, first_price: float) -> float:
        total = 0.0
        for _ in range(self.rollouts):
            sim = copy.deepcopy(env)
            sim.np_random = np.random.default_rng(int(self.rng.integers(0, 2**31)))
            _, _, done, _, info = sim.step(_price_to_action(sim, first_price))
            val = info["learner_profit"]
            while not done:
                _, _, done, _, info = sim.step(_price_to_action(sim, self.base_price))
                val += info["learner_profit"]
            total += val
        return total / self.rollouts

    def act(self, env, obs, info) -> float:
        values = [self._rollout_value(env, p) for p in self.grid]
        return float(self.grid[int(np.argmax(values))])


# --------------------------------------------------------------------------- #
#  Evaluate any reset/act policy on common seeds
# --------------------------------------------------------------------------- #

class FixedPricePolicy:
    def __init__(self, price: float):
        self.price = price

    @classmethod
    def best_of_grid(cls, cfg: ExperimentConfig, seeds: list[int], grid=None) -> "FixedPricePolicy":
        """Best static price on the given seeds (use seeds disjoint from evaluation)."""
        mk = cfg.market
        grid = grid if grid is not None else np.linspace(mk.price_min, mk.price_max, 19)
        scores = {float(p): evaluate(cfg, cls(float(p)), seeds)["profit_mean"] for p in grid}
        return cls(max(scores, key=scores.get))

    def reset(self, obs, info):
        pass

    def act(self, env, obs, info) -> float:
        return self.price


def evaluate(cfg: ExperimentConfig, policy, seeds: list[int],
             collect: list | None = None) -> dict:
    """Mean learner profit on common seeds. If `collect` is a list, the
    per-episode profits are appended to it (same order as `seeds`) so callers
    needing paired statistics do not have to re-run the episodes."""
    env = CompetitiveHotelMarketEnv(cfg)
    li = _learner_index(cfg)
    profits, revs, occs = [], [], []
    for s in seeds:
        obs, info = env.reset(seed=s)
        policy.reset(obs, info)
        done, profit = False, 0.0
        while not done:
            price = policy.act(env, obs, info)
            obs, _, done, _, info = env.step(_price_to_action(env, price))
            profit += info["learner_profit"]
        k = info["episode"]["hotels"][cfg.hotels[li].name]
        profits.append(profit)
        revs.append(k["revenue"])
        occs.append(k["occupancy"])
    if collect is not None:
        collect.extend(profits)
    p = np.asarray(profits)
    return {
        "profit_mean": float(p.mean()),
        "profit_se": float(p.std(ddof=1) / np.sqrt(len(p))) if len(p) > 1 else 0.0,
        "revenue_mean": float(np.mean(revs)),
        "occupancy": float(np.mean(occs)),
        "n": len(seeds),
    }
