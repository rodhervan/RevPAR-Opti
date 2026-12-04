"""X2 market construction (pre-registration §13), as specified:
1. c = multiplier on every lead bucket's WTP log-sigma such that the market elasticity
   (all hotels at 275, capacity unconstrained) equals -0.7. Computed exactly with
   scripts/measure_elasticity.analytic: the simulated estimate is too noisy with wide WTP
   dispersion (about +-0.2). WTP medians unchanged.
2. arrival scale re-solved so the all-rules validation market (k = all, X2 WTP) keeps
   occupancy 0.841.
Moments are then reported against NYC (no tuning on them).

Output: data/calibration/x2_params.json
Usage : python scripts/calibrate_x2.py
        python scripts/calibrate_x2.py --target -0.383 --out data/calibration/e38_params.json   (§26)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_market as vm  # noqa: E402
from measure_elasticity import analytic  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from revpar.market.config import preset_v2  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "x2_params.json"
TARGET = -0.7
P = 275.0


def market_elasticity(c: float) -> float:
    return analytic(preset_v2("medium", "R1", consideration_k=None, wtp_sigma_mult=c), P)[1]


def validation_cfg(c: float, scale: float):
    params = {"promo_prob": vm.V2_SHOCKS["promo_prob"], "close_prob": vm.V2_SHOCKS["close_prob"],
              "stickiness": vm.V2_SHOCKS["stickiness"], "delta": vm.V2_PACE_DELTA,
              "sigma": vm.V2_AR1[1], "arrivals_scale": scale}
    cfg = vm.validation_config(**params)
    wtp = {b: (s[0], s[1], s[2] * c) for b, s in cfg.demand.wtp_by_lead.items()}
    return replace(cfg, demand=replace(cfg.demand, consideration_k=None, wtp_by_lead=wtp))


def main() -> int:
    global TARGET, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=TARGET)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--section", default="§13, X2")
    a = ap.parse_args()
    TARGET, OUT = a.target, a.out
    c = round(brentq(lambda x: market_elasticity(x) - TARGET, 1.0, 12.0), 2)
    e_final = market_elasticity(c)

    slo, shi = 0.3, 4.0
    for _ in range(10):
        mid = (slo + shi) / 2
        _, occ = vm.simulate_tape(validation_cfg(c, mid), 60)
        slo, shi = (mid, shi) if occ < vm.OCC_TARGET else (slo, mid)
    scale = round((slo + shi) / 2, 3)
    tape, occ = vm.simulate_tape(validation_cfg(c, scale), 150)

    etape = vm.empirical_tape()
    emp = vm.moments_from_tape(etape, min_hotels_disp=15)
    emp["dispersion_by_bucket"] = vm.matched_dispersion(etape)
    sim = vm.moments_from_tape(tape, min_hotels_disp=4)
    out = {"wtp_sigma_mult": c, "arrival_scale": scale, "target_market_elasticity": TARGET,
           "achieved_market_elasticity": e_final, "occupancy_all_rules": occ,
           "occupancy_target": vm.OCC_TARGET, "calibration_distance": vm.calib_distance(sim, emp),
           "calibration_moments": {k: {"empirical": emp["changes"][k], "simulated": sim["changes"][k]}
                                   for k in vm.CALIB_KEYS},
           "holdout": vm.holdout_table(sim, emp),
           "note": f"reported only; nothing tuned on the moments (pre-registration {a.section})"}
    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("wtp_sigma_mult", "arrival_scale", "achieved_market_elasticity",
                                          "occupancy_all_rules", "calibration_distance")}, indent=1))
    for r in out["holdout"]:
        print(f"  {'pass' if r['pass'] else 'FAIL'}  {r['moment'][:55]:55s} emp {r['empirical']:.3f} sim {r['simulated']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
