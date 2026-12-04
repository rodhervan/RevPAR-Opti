"""Planning policies (§17): simulated futures are fresh and repeatable; the level filter learns."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action
from revpar.market.planning import POLICIES, branch


def _cfg(crn: bool):
    cfg = get_preset("v2_medium_R1_kall", information_regime="lagged")
    return replace(cfg, market=replace(cfg.market, crn=crn))


def _finish(env, price=450.0) -> float:
    total, done = 0.0, False
    while not done:
        _, _, done, _, info = env.step(_price_to_action(env, price))
        total += info["learner_profit"]
    return total


@pytest.mark.parametrize("crn", [True, False])
def test_branch_is_fresh_and_repeatable(crn):
    env = CompetitiveHotelMarketEnv(_cfg(crn))
    env.reset(seed=70000)
    for _ in range(5):
        env.step(_price_to_action(env, 250.0))
    futures = [_finish(branch(env, s)) for s in range(6)]
    assert _finish(branch(env, 3)) == futures[3]                     # repeatable
    assert len(set(futures)) > 1                                     # futures differ
    real = _finish(copy.deepcopy(env))
    assert sum(f == real for f in futures) <= 1                      # not the real night


def test_branch_does_not_touch_the_real_env():
    env = CompetitiveHotelMarketEnv(_cfg(True))
    env.reset(seed=70001)
    ref = copy.deepcopy(env)
    for s in range(3):
        _finish(branch(env, s))
    assert _finish(env) == _finish(ref)


def test_realistic_filter_tracks_the_level():
    cfg = _cfg(True)
    errs = []
    for night in (70000, 70001, 70003):
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=night)
        pol = POLICIES["myopic"](cfg, "realistic", scenarios=10)
        pol.night = night
        pol.reset(obs, info)
        done = False
        while not done:
            obs, _, done, _, info = env.step(_price_to_action(env, pol.act(env, obs, info)))
        errs.append(abs(pol.filter.mean_level() - env.current_level))
    prior_sd = 0.6 / np.sqrt(12)                                     # uniform(0.7, 1.3)
    assert np.mean(errs) < prior_sd
