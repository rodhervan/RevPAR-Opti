"""Tests for the informed oracle benchmarks (small configs, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from revpar.market.config import DemandConfig, ExperimentConfig, HotelConfig, MarketConfig
from revpar.market.oracle import (
    FixedPricePolicy,
    InformedDPOracle,
    InformedRolloutOracle,
    evaluate,
)


def monopolist_cfg(capacity=30, horizon=8, wtp=300.0):
    return ExperimentConfig(
        hotels=[HotelConfig("learner", capacity=capacity, behavior="learner")],
        demand=DemandConfig(arrivals=("constant", 3), wtp=("constant", wtp)),
        market=MarketConfig(horizon=horizon, price_min=50.0, price_max=500.0),
    )


def memoryless_cfg():
    return ExperimentConfig(
        hotels=[
            HotelConfig("learner", capacity=40, behavior="learner"),
            HotelConfig("fixed", capacity=40, behavior="fixed", behavior_params={"price": 220.0}),
            HotelConfig("zi", capacity=40, behavior="zi_random"),
        ],
        demand=DemandConfig(arrivals=("uniform", 4, 8), wtp=("uniform", 100.0, 400.0),
                            episode_multiplier=("uniform", 0.8, 1.2)),
        market=MarketConfig(horizon=10),
    )


def test_dp_monopolist_prices_at_wtp_with_slack_capacity():
    # Constant WTP 300, ample capacity (30 rooms vs 24 arrivals): optimum is the
    # highest grid price <= 300 (grid step 22.5 -> 297.5), every period.
    oracle = InformedDPOracle(monopolist_cfg(), mc_samples=40, ce_episodes=3)
    sol = oracle.solve(1.0)
    top = sol.policy[sol.policy.shape[0] - 1, 30]
    assert sol.price_grid[top] == pytest.approx(297.5)
    assert sol.overflow_rate == 0.0        # no competitors to sell out
    assert sol.value[-1, 30] == pytest.approx(297.5 * 24, rel=0.02)


def test_dp_scarcity_raises_price():
    # Capacity 5 for 24 identical customers at WTP 300: still 297.5 (WTP binds),
    # but with WTP uniform(100,500) and scarce capacity the DP should price above
    # the ample-capacity choice.
    def top_price(capacity):
        cfg = ExperimentConfig(
            hotels=[HotelConfig("learner", capacity=capacity, behavior="learner")],
            demand=DemandConfig(arrivals=("constant", 4), wtp=("uniform", 100.0, 500.0)),
            market=MarketConfig(horizon=8),
        )
        sol = InformedDPOracle(cfg, mc_samples=120, ce_episodes=3).solve(1.0)
        return sol.price_grid[sol.policy[8, capacity]]
    assert top_price(4) > top_price(200)


def test_dp_rejects_reactive_rosters_and_rollout_accepts_them():
    cfg = ExperimentConfig(
        hotels=[HotelConfig("learner", behavior="learner"),
                HotelConfig("m", behavior="matcher")],
        market=MarketConfig(horizon=4),
    )
    with pytest.raises(ValueError):
        InformedDPOracle(cfg, mc_samples=5, ce_episodes=2)
    res = evaluate(cfg, InformedRolloutOracle(cfg, rollouts=2), seeds=[1, 2])
    assert res["n"] == 2 and res["profit_mean"] >= 0


def test_dp_is_optimal_in_model_and_competitive_realized():
    cfg = memoryless_cfg()
    oracle = InformedDPOracle(cfg, mc_samples=150, ce_episodes=5)
    sol = oracle.solve(1.0)
    cap = cfg.hotels[0].capacity
    # (a) noise-free: optimal value dominates every static grid price in-model
    assert sol.value[cfg.market.horizon, cap] >= sol.static_value.max() - 1e-6
    assert 0.0 <= sol.overflow_rate <= 1.0
    assert sol.ce_available.shape == (cfg.market.horizon + 1, 3)
    # (b) realized on 60 common seeds: within noise of the best static grid price
    seeds = list(range(500, 560))
    ceiling = evaluate(cfg, oracle, seeds)["profit_mean"]
    best_fixed = max(evaluate(cfg, FixedPricePolicy(float(p)), seeds)["profit_mean"]
                     for p in sol.price_grid[3:8])       # 117.5 .. 207.5
    assert ceiling >= best_fixed * 0.95


def test_dp_solution_is_cached_per_m_bucket():
    oracle = InformedDPOracle(memoryless_cfg(), mc_samples=20, ce_episodes=2, m_resolution=0.1)
    a = oracle.solve(1.02)
    b = oracle.solve(0.98)
    assert a is b                     # both round to the 1.0 bucket
    assert oracle.solve(1.21) is not a
