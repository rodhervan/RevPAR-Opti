"""Tests for the Step C evaluation stack (deterministic parts + small MC)."""

from __future__ import annotations

import numpy as np
import pytest

from revpar.demand.curves import CalibratedDemand
from revpar.evaluation.experiment import evaluate_policy, sample_multipliers
from revpar.evaluation.policies import (
    PacedPolicy,
    StaticPricePolicy,
    best_static_price,
    fluid_revenue,
)


@pytest.fixture(scope="module")
def demand():
    return CalibratedDemand(capacity=100, horizon=30, elasticity=-1.5)


def test_fluid_revenue_respects_capacity(demand):
    # at a very low price demand far exceeds capacity: revenue == p * C
    assert fluid_revenue(demand, 100.0, 2.0) == pytest.approx(100.0 * demand.capacity)


def test_fluid_revenue_scales_with_multiplier_when_uncapped(demand):
    r1 = fluid_revenue(demand, 800.0, 0.5)
    r2 = fluid_revenue(demand, 800.0, 1.0)
    assert r2 == pytest.approx(2 * r1, rel=1e-6)


def test_best_static_price_market_clears_under_elastic_demand(demand):
    grid = np.linspace(100, 900, 33)
    p_low = best_static_price(demand, grid, 0.6)
    p_high = best_static_price(demand, grid, 2.0)
    # stronger demand -> higher clearing price
    assert p_high > p_low
    # interior solution, not a corner, for |elasticity| > 1
    assert grid[0] < p_low and p_high < grid[-1]


def test_inelastic_demand_hits_price_cap():
    d = CalibratedDemand(capacity=100, horizon=30, elasticity=-0.5)
    grid = np.linspace(100, 900, 33)
    assert best_static_price(d, grid, 1.0) == pytest.approx(900.0)


def test_sample_multipliers_reproducible():
    cfg = {"horizon": 10}
    m1 = sample_multipliers(cfg, 20, seed=7)
    m2 = sample_multipliers(cfg, 20, seed=7)
    assert np.array_equal(m1, m2)
    assert (m1 > 0).all()


def test_evaluate_policy_returns_metrics_and_is_seed_stable():
    cfg = {"horizon": 15, "elasticity": -1.2}
    pol = StaticPricePolicy(334.0)
    r1 = evaluate_policy(cfg, pol, seeds=list(range(30)))
    r2 = evaluate_policy(cfg, pol, seeds=list(range(30)))
    assert r1 == r2
    assert 0 <= r1["occupancy"] <= 1
    assert r1["revpar"] == pytest.approx(r1["revenue_mean"] / 100)
    assert r1["avg_price"] == pytest.approx(334.0, rel=1e-3)


def test_paced_policy_returns_grid_prices(demand):
    from revpar.rl.env import CalibratedHotelPricingEnv

    grid = np.linspace(100, 900, 9)
    pol = PacedPolicy(demand, grid)
    env = CalibratedHotelPricingEnv({"horizon": 30, "elasticity": -1.5})
    obs, info = env.reset(seed=3)
    pol.reset(obs, info)
    price = pol.act(env, obs, info)
    assert 100.0 <= price <= 900.0
