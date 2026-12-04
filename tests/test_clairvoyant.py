"""Clairvoyant planner (pre-registration §15)."""

from revpar.market.clairvoyant import Night, plan
from revpar.market.config import get_preset


def test_planner_beats_its_seed_and_every_fixed_price():
    cfg = get_preset("v2_tight_R1_kall")
    night = Night(cfg, 70005)
    fixed = [night.run([float(p)] * 30) for p in range(100, 501, 25)]
    seed_path = [300.0] * 15 + [350.0] * 15
    r = plan(cfg, 70005, beams=(2,), max_sweeps=2, init_paths=[seed_path])
    assert r.profit >= night.run(seed_path) - 1e-6
    assert r.profit >= max(fixed) - 1e-6
    assert abs(night.run(r.path) - r.profit) < 1e-6      # the reported value is the path's replayed profit


def test_night_is_independent_of_the_regime():
    a = Night(get_preset("v2_medium_R1_kall", information_regime="full"), 70001).run([280.0] * 30)
    b = Night(get_preset("v2_medium_R1_kall", information_regime="blind"), 70001).run([280.0] * 30)
    assert a == b
