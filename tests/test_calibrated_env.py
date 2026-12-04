"""Tests for the calibrated demand curve and pricing environment."""

from __future__ import annotations

import numpy as np
import pytest

from revpar.demand.curves import (
    LEAD_BUCKETS,
    CalibratedDemand,
    dow_multiplier,
)
from revpar.rl.env import CalibratedHotelPricingEnv


# ---------------------------- CalibratedDemand ---------------------------- #

def test_pinning_hits_target_occupancy_analytically():
    d = CalibratedDemand(capacity=100, horizon=60)
    expected_net = sum(
        d.expected_net(d.ref_price, t) for t in range(1, d.horizon + 1)
    )
    assert expected_net == pytest.approx(d.target_occupancy * d.capacity, rel=1e-9)


def test_price_factor_elasticity_sign_and_ref_point():
    d = CalibratedDemand()
    assert d.price_factor(d.ref_price) == pytest.approx(1.0)
    assert d.price_factor(d.ref_price * 2) < 1.0 < d.price_factor(d.ref_price / 2)


def test_positive_elasticity_rejected():
    with pytest.raises(ValueError):
        CalibratedDemand(elasticity=0.4)


def test_daily_weights_integrate_to_bucket_shares():
    d = CalibratedDemand(horizon=60)
    for lo, hi, share, _ in LEAD_BUCKETS[:6]:  # buckets fully inside horizon
        total = sum(d.daily_weight(t) for t in range(lo, hi + 1))
        assert total == pytest.approx(share, rel=1e-9)


def test_hazard_monotone_in_lead():
    d = CalibratedDemand()
    probs = [d.cancel_prob(t) for t in (1, 3, 7, 14, 30, 60, 90, 120)]
    assert probs == sorted(probs)
    d0 = CalibratedDemand(cancellations=False)
    assert d0.cancel_prob(90) == 0.0


def test_net_demand_matrix_shape_and_scaling():
    d = CalibratedDemand(horizon=10)
    grid = np.array([200.0, 333.71, 600.0])
    m = d.net_demand_matrix(grid)
    assert m.shape == (10, 3)
    assert (m[:, 0] > m[:, 1]).all() and (m[:, 1] > m[:, 2]).all()
    assert np.allclose(d.net_demand_matrix(grid, multiplier=2.0), 2.0 * m)


def test_dow_multipliers_mean_one():
    vals = [dow_multiplier(d) for d in
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]]
    assert np.mean(vals) == pytest.approx(1.0, abs=0.01)


# ------------------------ CalibratedHotelPricingEnv ------------------------ #

def test_env_reset_reproducible_and_obs_in_space():
    env = CalibratedHotelPricingEnv({})
    obs1, info1 = env.reset(seed=123)
    obs2, info2 = env.reset(seed=123)
    assert np.array_equal(obs1, obs2)
    assert info1["episode_multiplier"] == info2["episode_multiplier"]
    assert env.observation_space.contains(obs1)


def test_env_episode_runs_and_terminates():
    env = CalibratedHotelPricingEnv({"horizon": 30})
    env.reset(seed=1)
    steps, done = 0, False
    while not done:
        _, r, done, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        assert r >= 0 and not trunc
        steps += 1
    assert steps <= 30
    assert info["remaining_capacity"] >= 0


def test_env_context_frozen_by_default():
    env = CalibratedHotelPricingEnv({})
    _, info = env.reset(seed=5)
    m0 = info["episode_multiplier"]
    for _ in range(10):
        env.step(np.array([0.5], dtype=np.float32))
    assert env.episode_multiplier == m0  # no drift unless configured

    env_d = CalibratedHotelPricingEnv({"context_drift": 0.05})
    env_d.reset(seed=5)
    m0 = env_d.episode_multiplier
    for _ in range(10):
        env_d.step(np.array([0.5], dtype=np.float32))
    assert env_d.episode_multiplier != m0


def test_env_reset_options_override():
    env = CalibratedHotelPricingEnv({})
    _, info = env.reset(seed=9, options={"dow": "Tuesday", "event": True, "multiplier": 1.7})
    assert info["stay_dow"] == "Tuesday"
    assert info["is_event"] is True
    assert info["episode_multiplier"] == 1.7


def test_env_discrete_action_space():
    env = CalibratedHotelPricingEnv({"action_type": "discrete", "num_prices": 5})
    env.reset(seed=2)
    _, _, _, _, info = env.step(0)
    assert info["price_set"] == pytest.approx(env.min_price)
    _, _, _, _, info = env.step(4)
    assert info["price_set"] == pytest.approx(env.max_price)


def test_env_occupancy_near_anchor_at_ref_price():
    env = CalibratedHotelPricingEnv({})
    a = 2.0 * (333.71 - env.min_price) / (env.max_price - env.min_price) - 1.0
    action = np.array([a], dtype=np.float32)
    occs = []
    for ep in range(150):
        env.reset(seed=1000 + ep, options={"multiplier": 1.0})
        done = False
        while not done:
            _, _, done, _, info = env.step(action)
        occs.append(info["occupancy"])
    assert abs(float(np.mean(occs)) - 0.841) < 0.04
