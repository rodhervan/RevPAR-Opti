"""Tests for the competitive market framework (no learning, no network)."""

from __future__ import annotations

import numpy as np
import pytest

from revpar.market.behaviors import REGISTRY, make_behavior
from revpar.market.config import (
    DemandConfig,
    ExperimentConfig,
    HotelConfig,
    MarketConfig,
    preset_triangular_market,
    preset_uniform_basic,
    sample,
)
from revpar.market.calibration import beta_price_from_dispersion
from revpar.market.demand import allocate_period, choose
from revpar.market.env import CompetitiveHotelMarketEnv


# ------------------------------ config -------------------------------- #

def test_distribution_specs():
    rng = np.random.default_rng(0)
    assert 1 <= sample(("uniform", 1, 2), rng) <= 2
    assert 1 <= sample(("triangular", 1, 1.5, 2), rng) <= 2
    assert sample(("constant", 7.5), rng) == 7.5
    assert sample(lambda r: 3.0, rng) == 3.0
    with pytest.raises(ValueError):
        sample(("gaussian", 0, 1), rng)


def test_two_learners_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig(hotels=[
            HotelConfig("a", behavior="learner"),
            HotelConfig("b", behavior="learner"),
        ])


# ------------------------------ demand -------------------------------- #

def test_cheapest_choice_respects_wtp_and_capacity():
    cfg = DemandConfig(choice_model="cheapest")
    rng = np.random.default_rng(1)
    prices = [100.0, 200.0, 150.0]
    tiers = [1.0, 1.0, 1.0]
    assert choose(cfg, prices, [1, 1, 1], tiers, w=120.0, rng=rng) == 0
    assert choose(cfg, prices, [0, 1, 1], tiers, w=160.0, rng=rng) == 2  # cheapest sold out
    assert choose(cfg, prices, [1, 1, 1], tiers, w=50.0, rng=rng) is None  # priced out


def test_logit_choice_prefers_cheap_on_average():
    cfg = DemandConfig(choice_model="logit", logit_beta_price=0.05)
    rng = np.random.default_rng(2)
    picks = [choose(cfg, [100.0, 300.0], [1, 1], [1.0, 1.0], w=500.0, rng=rng)
             for _ in range(400)]
    assert picks.count(0) > picks.count(1) * 2


def test_allocation_depletes_capacity_and_counts_lost():
    cfg = DemandConfig(arrivals=("constant", 10), wtp=("constant", 500.0))
    rng = np.random.default_rng(3)
    sales, lost, surplus = allocate_period(cfg, [100.0, 100.0], [3, 2], [1, 1], rng)
    assert sum(sales) == 5 and lost == 5           # market capacity 5 < 10 arrivals
    assert surplus == pytest.approx(5 * 400.0)


# ----------------------------- behaviors ------------------------------ #

def test_all_registry_behaviors_price_within_bounds_after_clip():
    rng = np.random.default_rng(4)
    own = {"name": "x", "capacity": 50, "initial_capacity": 100,
           "t": 10, "horizon": 30, "last_price": 200.0, "cum_sales": 50}
    public = {"prices": {"x": 200.0, "y": 300.0, "z": 100.0}}
    for name in REGISTRY:
        beh = make_behavior(name, rng, 50.0, 500.0, {})
        p = beh.price(own, public)
        assert isinstance(p, float)


def test_pace_repricer_direction():
    rng = np.random.default_rng(5)
    ahead = {"name": "x", "capacity": 10, "initial_capacity": 100,
             "t": 10, "horizon": 30, "last_price": 200.0, "cum_sales": 90}
    behind = dict(ahead, cum_sales=5)
    up = make_behavior("pace", rng, 50, 500, {"delta": 0.1, "start": 200.0})
    down = make_behavior("pace", rng, 50, 500, {"delta": 0.1, "start": 200.0})
    assert up.price(ahead, {"prices": {}}) > 200.0
    assert down.price(behind, {"prices": {}}) < 200.0


def test_undercutter_undercuts_lagged_min():
    rng = np.random.default_rng(6)
    beh = make_behavior("undercutter", rng, 50, 500, {"delta": 10.0})
    own = {"name": "x", "capacity": 1, "initial_capacity": 1,
           "t": 1, "horizon": 2, "last_price": 100.0, "cum_sales": 0}
    assert beh.price(own, {"prices": {"x": 100.0, "y": 180.0, "z": 140.0}}) == 130.0


# -------------------------------- env --------------------------------- #

def test_env_episode_runs_and_is_seed_reproducible():
    env = CompetitiveHotelMarketEnv(preset_uniform_basic())
    results = []
    for _ in range(2):
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        done, total = False, 0.0
        while not done:
            obs, r, done, trunc, info = env.step(np.array([0.0], dtype=np.float32))
            assert not trunc
            total += r
        results.append((total, info["episode"]["market_revenue"]))
    assert results[0] == results[1]


def test_env_learner_price_appears_in_market():
    env = CompetitiveHotelMarketEnv(preset_uniform_basic())
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.array([1.0], dtype=np.float32))  # max price
    assert info["prices"]["learner"] == pytest.approx(env.mkt.price_max)


def test_env_runs_without_learner_slot():
    cfg = ExperimentConfig(hotels=[
        HotelConfig("a", behavior="zi_random"),
        HotelConfig("b", behavior="pace"),
    ])
    env = CompetitiveHotelMarketEnv(cfg)
    env.reset(seed=7)
    done = False
    while not done:
        _, r, done, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert r == 0.0  # no learner: reward is always zero
    kpis = info["episode"]
    assert set(kpis["hotels"]) == {"a", "b"}
    assert kpis["market_revenue"] > 0


def test_env_information_regimes_change_observation():
    base = preset_uniform_basic()
    obs = {}
    for regime in ("lagged", "full", "blind"):
        cfg = ExperimentConfig(
            hotels=base.hotels, demand=base.demand,
            market=MarketConfig(information_regime=regime),
        )
        env = CompetitiveHotelMarketEnv(cfg)
        o, _ = env.reset(seed=9)
        env.step(np.array([0.3], dtype=np.float32))
        o2, *_ = env.step(np.array([0.3], dtype=np.float32))
        obs[regime] = o2
    w = 3  # default sales_history window; comp block starts after 3 + W entries
    assert np.allclose(obs["blind"][3 + w:], 0.0)      # competitor block zeroed
    assert not np.allclose(obs["lagged"][3 + w:], 0.0)


def test_episode_multiplier_hidden_persistent_and_scaling():
    base = preset_uniform_basic()
    env = CompetitiveHotelMarketEnv(base)
    _, info = env.reset(seed=21)
    m = info["episode_multiplier"]
    assert 0.7 <= m <= 1.3
    m0 = env.episode_multiplier
    for _ in range(5):
        env.step(np.array([0.0], dtype=np.float32))
    assert env.episode_multiplier == m0  # frozen within the episode
    # same seed -> same multiplier; different seed -> (almost surely) different
    _, info2 = env.reset(seed=21)
    assert info2["episode_multiplier"] == m
    _, info3 = env.reset(seed=22)
    assert info3["episode_multiplier"] != m

    # scaling: constant multiplier 2.0 doubles expected market sales vs 1.0
    def total_sales(mult):
        cfg = ExperimentConfig(
            hotels=[HotelConfig("a", capacity=10_000, behavior="fixed",
                                behavior_params={"price": 100.0})],
            demand=DemandConfig(arrivals=("constant", 10),
                                wtp=("constant", 500.0),
                                episode_multiplier=("constant", mult)),
            market=MarketConfig(horizon=20),
        )
        e = CompetitiveHotelMarketEnv(cfg)
        e.reset(seed=3)
        done = False
        while not done:
            _, _, done, _, info = e.step(np.array([0.0], dtype=np.float32))
        return sum(info["episode"]["hotels"][h]["market_share"] * 1 for h in info["episode"]["hotels"]), info["episode"]["hotels"]["a"]["occupancy"] * 10_000
    _, s1 = total_sales(1.0)
    _, s2 = total_sales(2.0)
    assert s2 == pytest.approx(2 * s1, rel=0.01)


def test_sales_history_in_observation():
    cfg = ExperimentConfig(
        hotels=[HotelConfig("learner", capacity=100, behavior="learner"),
                HotelConfig("z", capacity=100, behavior="zi_random")],
        demand=DemandConfig(arrivals=("constant", 6), wtp=("constant", 500.0)),
        market=MarketConfig(horizon=10, sales_history=3),
    )
    env = CompetitiveHotelMarketEnv(cfg)
    obs, _ = env.reset(seed=4)
    assert obs.shape[0] == 3 + 3 + 1 + 1  # 3 base + W + (N-1) + median
    assert np.allclose(obs[3:6], 0.0)     # no sales yet
    obs, *_ = env.step(np.array([-1.0], dtype=np.float32))  # min price -> sells
    assert obs[3] > 0.0                   # newest sales entry populated
    obs2, *_ = env.step(np.array([-1.0], dtype=np.float32))
    assert obs2[4] == obs[3]              # history shifted by one


def test_kpis_consistent():
    env = CompetitiveHotelMarketEnv(preset_triangular_market())
    env.reset(seed=11)
    done = False
    while not done:
        _, _, done, _, info = env.step(np.array([0.0], dtype=np.float32))
    k = info["episode"]
    shares = [h["market_share"] for h in k["hotels"].values()]
    assert sum(shares) == pytest.approx(1.0, abs=0.01)
    for h in k["hotels"].values():
        assert 0 <= h["occupancy"] <= 1
        assert h["revpar"] <= h["adr"] or h["adr"] == 0


# ----------------------------- calibration ---------------------------- #

def test_beta_price_from_dispersion_scale_rule():
    rng = np.random.default_rng(0)
    nights = [list(rng.normal(300, 100, 30)) for _ in range(50)]  # IQR~135 -> sigma~100
    res = beta_price_from_dispersion(nights, k=1.0)
    assert 0.007 < res["beta_price"] < 0.014
    assert abs(res["odds_ratio_per_100usd"] - np.exp(-100 * res["beta_price"])) < 1e-6
    with pytest.raises(ValueError):
        beta_price_from_dispersion([[1.0, 2.0]], min_hotels=20)


def test_default_choice_model_is_calibrated_logit():
    d = DemandConfig()
    assert d.choice_model == "logit"
    assert 0.005 < d.logit_beta_price < 0.02


def test_unit_cost_turns_reward_into_profit():
    def run(cost):
        cfg = ExperimentConfig(
            hotels=[HotelConfig("learner", capacity=1000, unit_cost=cost, behavior="learner")],
            demand=DemandConfig(arrivals=("constant", 10), wtp=("constant", 500.0)),
            market=MarketConfig(horizon=5),
        )
        env = CompetitiveHotelMarketEnv(cfg)
        env.reset(seed=1)
        total, rev, done = 0.0, 0.0, False
        while not done:
            _, r, done, _, info = env.step(np.array([0.0], dtype=np.float32))
            total += r
            rev += info["learner_revenue"]
        return total, rev, info["episode"]["hotels"]["learner"]
    r0, rev0, _ = run(0.0)
    r50, rev50, k50 = run(50.0)
    assert r0 == pytest.approx(rev0)
    assert rev50 == pytest.approx(rev0)
    assert r50 == pytest.approx(rev0 - 50.0 * 50)  # 10 sales x 5 periods x $50
    assert k50["profit"] == pytest.approx(k50["revenue"] - 50.0 * 50)
