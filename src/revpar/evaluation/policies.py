"""Pricing policies for the Step C comparison.

Stochastic-programming baselines follow the VSS framework (see
wiki/synthesis/model_comparison.md), instantiated on the calibrated demand
model where uncertainty = the episode demand multiplier m:

- WS  (wait-and-see):   knows m, picks the best static price for that m.
- RP  (recourse):       one static price maximizing expected revenue over
                        the multiplier distribution.
- EEV (expected value): best static price for the MEAN multiplier,
                        evaluated under uncertainty.

Static prices are chosen by maximizing a deterministic FLUID approximation
of episode revenue (expected demand flows until capacity is exhausted) over
a price grid; all policies are then evaluated on the real stochastic env.

A capacity-aware dynamic heuristic (PacedPolicy) provides a non-RL dynamic
benchmark; the RL agent is the learned dynamic policy.

Structural note: with multiplicative demand (base x lead-weight x price
factor) a single static price is optimal within the fluid model, because
the price factor multiplies every period equally. Dynamic policies can only
add value through stochastic capacity/truncation effects — which is exactly
the margin RL must exploit to beat RP.
"""

from __future__ import annotations

import numpy as np

from revpar.demand.curves import CalibratedDemand


def fluid_revenue(demand: CalibratedDemand, price: float, multiplier: float) -> float:
    """Deterministic (fluid) episode revenue at a static price.

    Expected net demand flows period by period until capacity is exhausted;
    revenue = price x rooms sold. Fast surrogate used only for policy
    SELECTION; evaluation always runs on the stochastic env.
    """
    remaining = float(demand.capacity)
    revenue = 0.0
    for lead in range(demand.horizon, 0, -1):
        if remaining <= 0:
            break
        q = min(demand.expected_net(price, lead, multiplier), remaining)
        revenue += price * q
        remaining -= q
    return revenue


def best_static_price(
    demand: CalibratedDemand,
    price_grid: np.ndarray,
    multipliers: float | np.ndarray,
) -> float:
    """Grid-argmax of (mean) fluid revenue over one or many multipliers."""
    ms = np.atleast_1d(np.asarray(multipliers, dtype=float))
    scores = [
        float(np.mean([fluid_revenue(demand, p, m) for m in ms]))
        for p in price_grid
    ]
    return float(price_grid[int(np.argmax(scores))])


class StaticPricePolicy:
    """Charges one fixed price all episode."""

    def __init__(self, price: float):
        self.price = price

    def reset(self, obs, info):  # noqa: ARG002 - uniform policy interface
        pass

    def act(self, env, obs, info) -> float:  # noqa: ARG002
        return self.price


class PacedPolicy:
    """Capacity-pacing heuristic (dynamic, non-RL benchmark).

    Each period, pick the highest grid price whose expected remaining net
    demand still fills the remaining capacity; if even the lowest price
    cannot fill it, use the revenue-maximizing fluid price instead. This
    mimics revenue-management pace targeting: sell out, but never cheaper
    than needed.
    """

    def __init__(self, demand: CalibratedDemand, price_grid: np.ndarray):
        self.demand = demand
        self.grid = np.sort(np.asarray(price_grid, dtype=float))
        self.multiplier = 1.0

    def reset(self, obs, info):
        self.multiplier = float(info.get("episode_multiplier", 1.0))

    def _expected_remaining(self, price: float, lead: int) -> float:
        return sum(
            self.demand.expected_net(price, t, self.multiplier)
            for t in range(lead, 0, -1)
        )

    def act(self, env, obs, info) -> float:  # noqa: ARG002
        lead = env.current_time
        remaining = env.current_capacity
        for price in self.grid[::-1]:  # highest first
            if self._expected_remaining(price, lead) >= remaining:
                return float(price)
        return best_static_price(self.demand, self.grid, self.multiplier)
