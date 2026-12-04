"""Fixed-customer evaluation mode (MarketConfig.crn, pre-registration §15)."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action


def crn(preset="v2_medium_R1_kall", regime="blind"):
    cfg = get_preset(preset, information_regime=regime)
    return replace(cfg, market=replace(cfg.market, crn=True))


def trace(cfg, prices, seed=70007):
    env = CompetitiveHotelMarketEnv(cfg)
    env.reset(seed=seed)
    out, done, t = [], False, 0
    while not done:
        _, _, term, trunc, info = env.step(_price_to_action(env, prices[t]))
        out.append((sum(info["sales"].values()) + info["lost_customers"], round(info["demand_level"], 12)))
        done, t = term or trunc, t + 1
    return out


@pytest.mark.parametrize("preset", ["v2_medium_R1_kall", "v2_tight_R0_kall", "v2_medium_R1"])
def test_customers_do_not_depend_on_prices(preset):
    cheap, dear = trace(crn(preset), [120.0] * 30), trace(crn(preset), [480.0] * 30)
    n = min(len(cheap), len(dear))           # a cheap learner may sell out earlier
    assert n >= 5
    assert cheap[:n] == dear[:n]             # same arrivals and same demand level every period


def test_default_mode_customers_do_depend_on_prices():
    cfg = get_preset("v2_medium_R1_kall", information_regime="blind")
    a, b = trace(cfg, [120.0] * 30), trace(cfg, [480.0] * 30)
    n = min(len(a), len(b))
    assert a[:n] != b[:n]


def test_copy_replays_exactly():
    env = CompetitiveHotelMarketEnv(crn())
    env.reset(seed=70011)
    for p in (300.0, 280.0, 310.0):
        env.step(_price_to_action(env, p))
    e1, e2 = copy.deepcopy(env), copy.deepcopy(env)
    r1 = [e1.step(_price_to_action(e1, 290.0))[1] for _ in range(10)]
    r2 = [e2.step(_price_to_action(e2, 290.0))[1] for _ in range(10)]
    assert r1 == r2


def test_crn_mode_has_same_distribution_as_default():
    from revpar.market.oracle import FixedPricePolicy, evaluate
    nights = list(range(9000, 9300))
    d = evaluate(get_preset("v2_medium_R1_kall"), FixedPricePolicy(275.0), nights)["profit_mean"]
    c = evaluate(crn(), FixedPricePolicy(275.0), nights)["profit_mean"]
    assert abs(c / d - 1) < 0.03            # different draws, same model
