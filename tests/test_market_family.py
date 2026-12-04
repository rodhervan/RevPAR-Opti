"""X5 market family (pre-registration §13): fixed parameters must rebuild the existing
presets exactly, so the general agent and the specialists face identical markets."""

import numpy as np
import pytest

from revpar.market.config import X2_ARRIVAL_SCALE, X2_WTP_SIGMA_MULT, get_preset
from revpar.market.family import (CAP_RANGE, FamilyMarketEnv, FamilyParams, build_config,
                                  sample_params)

CELLS = {  # preset -> FamilyParams that should rebuild it
    "v2_medium_R1_kall": FamilyParams("R1", (100,) * 4, 1.0),
    "v2_medium_R0_kall": FamilyParams("R0", (100,) * 4, 1.0),
    "v2_loose_R1_kall": FamilyParams("R1", (150,) * 4, 400 / 600),
    "v2_loose_R0_kall": FamilyParams("R0", (150,) * 4, 400 / 600),
    "v2_tight_R1_kall": FamilyParams("R1", (60,) * 4, 400 / 240),
    "v2_tight_R0_kall": FamilyParams("R0", (60,) * 4, 400 / 240),
    "v2_medium_R1_x2": FamilyParams("R1", (100,) * 4, X2_ARRIVAL_SCALE, 1.0, X2_WTP_SIGMA_MULT),
    "v2_loose_R1_x2": FamilyParams("R1", (150,) * 4, X2_ARRIVAL_SCALE * 400 / 600, 1.0, X2_WTP_SIGMA_MULT),
    "v2_medium_R1_resort": FamilyParams("R1", (100,) * 4, 1.0, curve="resort"),
    "v2_loose_R0_resort": FamilyParams("R0", (150,) * 4, 400 / 600, curve="resort"),
}


@pytest.mark.parametrize("preset", sorted(CELLS))
def test_fixed_params_rebuild_presets(preset):
    a = get_preset(preset, information_regime="lagged")
    b = build_config(CELLS[preset], "lagged")
    assert a.hotels == b.hotels and a.market == b.market
    da, db = a.demand, b.demand
    assert da.arrivals[0] == db.arrivals[0]
    assert da.arrivals[1:] == pytest.approx(db.arrivals[1:], rel=1e-12)
    assert da.wtp_by_lead == db.wtp_by_lead and da.arrival_profile == db.arrival_profile
    assert da.consideration_k == db.consideration_k and da.logit_beta_price == db.logit_beta_price


def test_price_level_scales_everything_together():
    b = build_config(FamilyParams(lam=0.7), "lagged")
    base = build_config(FamilyParams(), "lagged")
    assert b.market.price_max == pytest.approx(0.7 * base.market.price_max)
    assert b.hotels[0].unit_cost == pytest.approx(0.7 * base.hotels[0].unit_cost)
    rms = next(h for h in b.hotels if h.name == "rms")
    assert rms.behavior_params["anchor"] == pytest.approx(0.7 * 300.0)
    for k, s in b.demand.wtp_by_lead.items():
        assert s[1] == pytest.approx(0.7 * base.demand.wtp_by_lead[k][1])


def test_family_env_draws_markets_and_adds_two_features():
    env = FamilyMarketEnv("lagged", seed=1)
    obs, info = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    seen = set()
    for i in range(30):
        obs, info = env.reset()
        p = info["family_params"]
        assert CAP_RANGE[0] <= min(p.caps) and max(p.caps) <= CAP_RANGE[1]
        assert obs[-2] == pytest.approx(p.caps[0] / 250) and obs[-1] == pytest.approx(p.tau / 2)
        seen.add(p.roster)
        done = False
        while not done:
            obs, r, t, tr, _ = env.step(env.action_space.sample())
            assert np.all((obs >= 0) & (obs <= 1))
            done = t or tr
    assert seen == {"R0", "R1"}


def test_sample_params_ranges():
    rng = np.random.default_rng(0)
    ps = [sample_params(rng) for _ in range(500)]
    assert 0.6 <= min(p.tau for p in ps) and max(p.tau for p in ps) <= 1.7
    assert 0.6 <= min(p.lam for p in ps) and max(p.lam for p in ps) <= 1.4
    assert all(p.curve == "city" for p in ps)
