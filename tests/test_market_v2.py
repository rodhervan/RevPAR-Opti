"""Demand v2 unit tests: lead-shaped arrivals, WTP by lead, AR(1) level,
consideration set, informed/shocked rivals, and v1 backward compatibility."""

import numpy as np
import pytest

from revpar.market.behaviors import make_behavior
from revpar.market.config import DemandConfig, get_preset, sample
from revpar.market.demand import (LEAD_BUCKET_LABELS, choose, draw_arrivals, draw_wtp,
                                  lead_label, lead_weights)
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import FixedPricePolicy, evaluate


def test_lead_labels_cover_horizon():
    labels = {lead_label(d) for d in range(1, 31)}
    assert labels == {"0-1", "2-3", "4-7", "8-14", "15-30"}
    assert lead_label(120) == "90+"


def test_lead_weights_normalize_and_truncate():
    profile = {b: 1.0 / len(LEAD_BUCKET_LABELS) for b in LEAD_BUCKET_LABELS}
    w = lead_weights(profile, 30)
    assert set(w) == set(range(1, 31))
    assert abs(sum(w.values()) - 1.0) < 1e-9
    # a 2-day bucket spreads its share over 2 days -> per-day weight 2x a 4-day bucket's
    assert w[1] == pytest.approx(2 * w[4])


def test_profile_preserves_expected_total_arrivals():
    rng = np.random.default_rng(0)
    cfg = DemandConfig(arrivals=("constant", 10),
                       arrival_profile={b: 1.0 / len(LEAD_BUCKET_LABELS) for b in LEAD_BUCKET_LABELS})
    total = sum(draw_arrivals(cfg, rng, 1.0, lead=d, horizon=30) for d in range(1, 31))
    assert abs(total - 300) <= 15          # rounding per period only


def test_lognormal_spec_and_wtp_by_lead():
    rng = np.random.default_rng(1)
    xs = np.array([sample(("lognormal", 300.0, 0.35), rng) for _ in range(20000)])
    assert abs(np.median(xs) - 300.0) / 300.0 < 0.03
    cfg = DemandConfig(wtp=("constant", 1.0),
                       wtp_by_lead={"0-1": ("constant", 5.0)})
    assert draw_wtp(cfg, rng, lead=1) == 5.0
    assert draw_wtp(cfg, rng, lead=20) == 1.0      # falls back to wtp


def test_consideration_set_limits_choice_to_cheapest():
    rng = np.random.default_rng(2)
    cfg = DemandConfig(choice_model="logit", logit_beta_price=0.0, consideration_k=2)
    prices = [100.0, 200.0, 300.0, 400.0]
    picks = {choose(cfg, prices, [10] * 4, [0.0] * 4, 1000.0, rng) for _ in range(300)}
    assert picks == {0, 1}


def test_ar1_level_evolves_and_is_exposed():
    cfg = get_preset("v2_medium_R1", "full")
    env = CompetitiveHotelMarketEnv(cfg)
    env.reset(seed=3)
    levels = []
    done = False
    while not done:
        _, _, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        levels.append(info["demand_level"]); done = term or trunc
    assert len(set(round(x, 6) for x in levels)) > 5
    assert all(x > 0 for x in levels)
    # sigma=0 preset reproduces a constant level
    env0 = CompetitiveHotelMarketEnv(get_preset("v2_medium_R1_sigma0", "full"))
    env0.reset(seed=3)
    _, _, _, _, info = env0.step(np.array([0.0], dtype=np.float32))
    assert info["demand_level"] == pytest.approx(env0.episode_multiplier)


def test_shocked_rival_closes_and_promotes():
    rng = np.random.default_rng(4)
    b = make_behavior("shocked", rng, 50.0, 500.0,
                      {"base": "fixed", "base_params": {"price": 200.0},
                       "promo_prob": 0.3, "promo_depth": 0.5, "close_prob": 0.3})
    own = {"capacity": 50, "initial_capacity": 100, "t": 10, "horizon": 30,
           "last_price": 200.0, "cum_sales": 50}
    ps = [b.price(own, {"prices": {}, "median": 200.0, "min": 200.0}) for _ in range(500)]
    assert 500.0 in ps and 100.0 in ps and 200.0 in ps


def test_informed_rms_tracks_level():
    rng = np.random.default_rng(5)
    b = make_behavior("informed_rms", rng, 50.0, 500.0, {"anchor": 300.0, "noise_sd": 0.0})
    own = {"demand_level": 1.2}
    assert b.price(own, {}) == pytest.approx(360.0)


def test_v1_presets_unchanged():
    seeds = [70_000 + i for i in range(30)]
    r = evaluate(get_preset("memoryless", "lagged"), FixedPricePolicy(200.0), seeds)
    # value established before Demand v2 (stage2_results.csv, Fixed $200 on 100 seeds = 12316.0)
    assert 11000 < r["profit_mean"] < 13500
    cfg = get_preset("reactive", "lagged")
    assert cfg.demand.arrival_profile is None and cfg.demand.level_ar1 is None
    assert cfg.demand.wtp_by_lead is None and cfg.demand.consideration_k is None
