"""Price-level factor markets (pre-registration §29, advisor item O2.3).

The factor 3 (V2_WTP_SCALE) sets the willingness-to-pay medians (100 x factor x relative median by lead) and the
informed rival's anchor price (100 x factor). For each factor the arrival scale is re-solved by bisection so the
all-rules validation market (k = all) keeps occupancy 0.841, as for X2 and e38; nothing else changes (unit cost,
price band, beta, the pace rule's start). The base factor 3 is solved too, as a reference for the procedure.
Moments against NYC are reported, not tuned on.

Output: data/calibration/wtp_scale_params.json
Usage : python scripts/calibrate_wtp_scale.py [--factors 2.5 3.0 3.5]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_market as vm  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "wtp_scale_params.json"


def validation_cfg(factor: float, scale: float):
    params = {"promo_prob": vm.V2_SHOCKS["promo_prob"], "close_prob": vm.V2_SHOCKS["close_prob"],
              "stickiness": vm.V2_SHOCKS["stickiness"], "delta": vm.V2_PACE_DELTA,
              "sigma": vm.V2_AR1[1], "arrivals_scale": scale}
    cfg = vm.validation_config(**params, wtp_scale=factor)
    return replace(cfg, demand=replace(cfg.demand, consideration_k=None))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=float, nargs="+", default=[2.5, 3.0, 3.5])
    a = ap.parse_args()
    etape = vm.empirical_tape()
    emp = vm.moments_from_tape(etape, min_hotels_disp=15)
    emp["dispersion_by_bucket"] = vm.matched_dispersion(etape)
    out = {}
    for f in a.factors:
        _, occ1 = vm.simulate_tape(validation_cfg(f, 1.0), 150)
        lo, hi = 0.3, 4.0
        for _ in range(10):
            mid = (lo + hi) / 2
            _, occ = vm.simulate_tape(validation_cfg(f, mid), 60)
            lo, hi = (mid, hi) if occ < vm.OCC_TARGET else (lo, mid)
        scale = round((lo + hi) / 2, 3)
        tape, occ = vm.simulate_tape(validation_cfg(f, scale), 150)
        sim = vm.moments_from_tape(tape, min_hotels_disp=4)
        out[str(f)] = {"factor": f, "arrival_scale": scale, "occupancy_all_rules": occ,
                       "occupancy_at_scale_1": occ1, "occupancy_target": vm.OCC_TARGET,
                       "calibration_distance": vm.calib_distance(sim, emp),
                       "holdout": vm.holdout_table(sim, emp)}
        print(f"factor {f}: occupancy {occ1:.3f} at scale 1 -> arrival scale {scale} gives {occ:.3f}; "
              f"calibration distance {out[str(f)]['calibration_distance']:.1f}", flush=True)
    out["note"] = "reported only; nothing tuned on the moments (pre-registration §29, advisor item O2.3)"
    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("saved", OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
