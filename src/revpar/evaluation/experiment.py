"""Step C experiment runner: WS / RP / EEV / Paced / (RL) on the calibrated env.

Common random numbers: every policy sees the same episode seeds, so each
policy faces the same episode multipliers (drawn at reset from the seed).
Poisson/binomial draws still diverge once prices differ — CRN reduces
between-policy variance from the multiplier draw only (documented caveat).

VSS metrics (maximization convention, see wiki/synthesis/model_comparison.md):
    VSS      = RP − EEV      (value of modeling uncertainty)
    EVPI_lb  = WS − RP       (lower bound on the value of perfect information;
                              WS here knows the multiplier, not the Poisson draws)
"""

from __future__ import annotations

import numpy as np

from revpar.demand.curves import CalibratedDemand
from revpar.evaluation.policies import (
    PacedPolicy,
    StaticPricePolicy,
    best_static_price,
)
from revpar.rl.env import CalibratedHotelPricingEnv


def _price_to_action(env: CalibratedHotelPricingEnv, price: float) -> np.ndarray:
    a = 2.0 * (price - env.min_price) / (env.max_price - env.min_price) - 1.0
    return np.array([np.clip(a, -1.0, 1.0)], dtype=np.float32)


def sample_multipliers(env_cfg: dict, n: int, seed: int = 12345) -> np.ndarray:
    """Sample episode multipliers from the env's own generative process."""
    env = CalibratedHotelPricingEnv(env_cfg)
    ms = []
    for i in range(n):
        _, info = env.reset(seed=seed + i)
        ms.append(info["episode_multiplier"])
    return np.asarray(ms)


def evaluate_policy(env_cfg: dict, policy, seeds: list[int], per_episode: bool = False) -> dict:
    """Roll a policy over the given episode seeds; return summary metrics (and, with per_episode, the list of
    episode revenues in seed order, for paired comparisons; pre-registration §27)."""
    env = CalibratedHotelPricingEnv(env_cfg)
    revs, occs, prices = [], [], []
    for s in seeds:
        obs, info = env.reset(seed=s)
        policy.reset(obs, info)
        done, total = False, 0.0
        ep_prices = []
        while not done:
            price = policy.act(env, obs, info)
            obs, _, done, _, info = env.step(_price_to_action(env, price))
            total += info["revenue"]  # dollars, independent of reward_scale
            ep_prices.append(info["price_set"])
        revs.append(total)
        occs.append(info["occupancy"])
        prices.append(float(np.mean(ep_prices)))
    revs = np.asarray(revs)
    return {
        "revenue_mean": float(revs.mean()),
        "revenue_se": float(revs.std(ddof=1) / np.sqrt(len(revs))),
        "revpar": float(revs.mean() / env.capacity),
        "occupancy": float(np.mean(occs)),
        "avg_price": float(np.mean(prices)),
        "n_episodes": len(seeds),
        **({"revenues": revs.tolist()} if per_episode else {}),
    }


class _WSPolicy:
    """Wait-and-see: re-optimizes the static price per episode multiplier."""

    def __init__(self, demand: CalibratedDemand, grid: np.ndarray):
        self.demand, self.grid = demand, grid
        self.price = float(grid[len(grid) // 2])

    def reset(self, obs, info):
        self.price = best_static_price(self.demand, self.grid, info["episode_multiplier"])

    def act(self, env, obs, info):  # noqa: ARG002
        return self.price


def step_c_sweep(
    elasticities: tuple[float, ...] = (-0.4, -0.8, -1.2, -1.6, -2.0),
    n_episodes: int = 300,
    n_scenarios: int = 200,
    grid_points: int = 21,
    base_cfg: dict | None = None,
    rl_policies: dict | None = None,
    per_episode: bool = False,
) -> list[dict]:
    """Run the full baseline comparison across the elasticity sweep.

    rl_policies: optional {label: policy} mapping (policy has reset/act),
    e.g. an RLlib checkpoint adapter — evaluated on the same seeds.
    """
    rows = []
    for eps in elasticities:
        cfg = dict(base_cfg or {})
        cfg["elasticity"] = eps
        env = CalibratedHotelPricingEnv(cfg)
        demand = env.demand
        grid = np.linspace(env.min_price, env.max_price, grid_points)
        seeds = [20_000 + i for i in range(n_episodes)]

        scen = sample_multipliers(cfg, n_scenarios)
        policies = {
            "WS": _WSPolicy(demand, grid),
            "RP": StaticPricePolicy(best_static_price(demand, grid, scen)),
            "EEV": StaticPricePolicy(best_static_price(demand, grid, float(scen.mean()))),
            "FixedRef": StaticPricePolicy(demand.ref_price),
            "Paced": PacedPolicy(demand, grid),
        }
        policies.update(rl_policies or {})

        results = {name: evaluate_policy(cfg, pol, seeds, per_episode) for name, pol in policies.items()}
        ws, rp, eev = (results[k]["revenue_mean"] for k in ("WS", "RP", "EEV"))
        for name, res in results.items():
            rows.append({"elasticity": eps, "policy": name, **res})
        rows.append({
            "elasticity": eps, "policy": "_metrics",
            "revenue_mean": None, "revenue_se": None,
            "revpar": None, "occupancy": None, "avg_price": None,
            "n_episodes": n_episodes,
            "VSS": rp - eev, "EVPI_lb": ws - rp,
            "RP_price": policies["RP"].price, "EEV_price": policies["EEV"].price,
        })
    return rows
