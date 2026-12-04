"""Exploratory (post-grid) options, pre-registration §12: they must leave the
pre-registered markets untouched and do exactly what the specification says."""

import numpy as np
import pytest

from revpar.market.config import CALIBRATED_BETA_PRICE, PRESETS, REGIMES, get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.grid import PREREG_RUNS, RUN_RE
from revpar.market.oracle import FixedPricePolicy, _price_to_action, evaluate

N_COMP = 3          # rivals in every v2 preset
W = 3               # sales window


def _rollout(cfg, seed=70000, price=275.0):
    env = CompetitiveHotelMarketEnv(cfg)
    obs, _ = env.reset(seed=seed)
    trace, done = [obs], False
    while not done:
        obs, r, term, trunc, info = env.step(_price_to_action(env, price))
        trace.append(obs)
        done = term or trunc
    return env, trace


@pytest.mark.parametrize("preset,regime,price,stored", [
    ("v2_medium_R1", "full", 275.0, 19958.55),     # stage2_results.csv, "Fixed best ($275)"
    ("v2_tight_R0", "blind", 260.0, 13200.0),      # "Fixed $260"
])
def test_default_options_reproduce_preregistered_results(preset, regime, price, stored):
    """The frozen grid's stored numbers must still come out to the cent."""
    cfg = get_preset(preset, information_regime=regime)
    assert cfg.market.observe_rivals is None and not cfg.market.observe_level
    assert cfg.market.end_on_learner_sellout and cfg.demand.consideration_k == 3
    r = evaluate(cfg, FixedPricePolicy(price), [70000 + i for i in range(200)])
    assert r["profit_mean"] == pytest.approx(stored, abs=0.01)


def test_kall_presets_only_drop_the_cutoff():
    for t in ("loose", "medium", "tight"):
        for r in ("R0", "R1"):
            base, kall = PRESETS[f"v2_{t}_{r}"](), PRESETS[f"v2_{t}_{r}_kall"]()
            assert kall.demand.consideration_k is None
            assert base.demand.consideration_k == 3
            assert kall.hotels == base.hotels
            assert kall.demand.wtp_by_lead == base.demand.wtp_by_lead


def test_sensitivity_presets():
    beta = PRESETS["v2_medium_R1_beta05"]()
    assert beta.demand.logit_beta_price == pytest.approx(0.5 * CALIBRATED_BETA_PRICE)
    base, late = PRESETS["v2_medium_R1"](), PRESETS["v2_medium_R1_wtplate"]()
    for b, spec in late.demand.wtp_by_lead.items():
        mult = 1.15 if b in ("0-1", "2-3", "4-7") else 1.0
        assert spec[1] == pytest.approx(base.demand.wtp_by_lead[b][1] * mult)
        assert spec[2] == base.demand.wtp_by_lead[b][2]
    h1 = PRESETS["v2_medium_R0_sigma0"]()
    assert h1.demand.level_ar1 is None and {h.name for h in h1.hotels} >= {"pace", "random"}


def _comp_slots(obs):
    return obs[3 + W: 3 + W + N_COMP], obs[3 + W + N_COMP]


def test_rms_only_and_no_rms_masks():
    full = CompetitiveHotelMarketEnv(get_preset("v2_medium_R1", information_regime="full"))
    rms = CompetitiveHotelMarketEnv(get_preset("v2_medium_R1", information_regime="rms_only"))
    nor = CompetitiveHotelMarketEnv(get_preset("v2_medium_R1", information_regime="no_rms"))
    of, _ = full.reset(seed=5)
    orr, _ = rms.reset(seed=5)
    on, _ = nor.reset(seed=5)
    names = [n for n in full.names if n != "learner"]          # rms, shocked_pace, matcher
    cf, _ = _comp_slots(of)
    cr, mr = _comp_slots(orr)
    cn, mn = _comp_slots(on)
    assert of.shape == orr.shape == on.shape
    i_rms = names.index("rms")
    assert cr[i_rms] == pytest.approx(cf[i_rms]) and mr == pytest.approx(cf[i_rms])
    assert all(cr[j] == 0.0 for j in range(N_COMP) if j != i_rms)
    assert cn[i_rms] == 0.0
    others = [cf[j] for j in range(N_COMP) if j != i_rms]
    assert mn == pytest.approx(np.median(others))


def test_oracle_sees_true_level_and_no_prices():
    env = CompetitiveHotelMarketEnv(get_preset("v2_medium_R1", information_regime="oracle"))
    obs, _ = env.reset(seed=3)
    for _ in range(5):
        comp, med = _comp_slots(obs)
        assert np.all(comp == 0.0)
        assert med == pytest.approx(env.current_level / 2.0, rel=1e-6)
        obs, *_ = env.step(_price_to_action(env, 250.0))


def test_untruncated_episode_runs_to_arrival_and_learner_stops_selling():
    from dataclasses import replace
    cfg = get_preset("v2_tight_R1", information_regime="blind")
    cut = replace(cfg, market=replace(cfg.market, end_on_learner_sellout=False))
    seed = next(s for s in range(70000, 70200)
                if _rollout(cfg, s, price=60.0)[0].t > 0)        # a night where a cheap learner sells out
    env_t, _ = _rollout(cfg, seed, price=60.0)
    env_u, _ = _rollout(cut, seed, price=60.0)
    assert env_t.t > 0 and env_u.t == 0
    li = env_u.learner_idx
    assert env_u.capacities[li] == 0 and env_u.cum_sales[li] == env_t.cum_sales[li]
    # rivals keep selling after the learner is gone
    assert sum(env_u.cum_sales) > sum(env_t.cum_sales)


def test_grid_names():
    assert len(PREREG_RUNS) == 37
    assert "v2_medium_R1_lagged_s2" in PREREG_RUNS and "v2_medium_R0_full_s2" not in PREREG_RUNS
    m = RUN_RE.match("v2_medium_R1_no_rms_s1")
    assert m.groups() == ("v2_medium_R1", "no_rms", "1")
    m = RUN_RE.match("v2_loose_R0_kall_blind")
    assert m.groups() == ("v2_loose_R0_kall", "blind", None)
    assert set(REGIMES) >= {"rms_only", "no_rms", "oracle"}


def test_exact_elasticities_and_x2_market():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_elasticity import analytic
    own, mkt = analytic(get_preset("v2_medium_R1"))
    assert own == -np.inf and mkt == pytest.approx(-1.77, abs=0.01)    # k = 3 cliff
    own, mkt = analytic(get_preset("v2_medium_R1_kall"))
    assert own == pytest.approx(-3.89, abs=0.02) and mkt == pytest.approx(-1.77, abs=0.01)
    x2 = get_preset("v2_medium_R1_x2")
    assert x2.demand.consideration_k is None
    assert analytic(x2)[1] == pytest.approx(-0.70, abs=0.01)
    base = get_preset("v2_medium_R1_kall")
    for b, s in x2.demand.wtp_by_lead.items():
        assert s[1] == base.demand.wtp_by_lead[b][1]                     # medians unchanged
        assert s[2] == pytest.approx(2.97 * base.demand.wtp_by_lead[b][2])
