"""E1 caveat (pre-registration §12): moments of the all-rules validation market with
and without the 3-cheapest consideration cutoff, at the frozen parameters, next to
the empirical NYC moments. Reported only; nothing is retuned.

Output: data/results/kall_moments.json, data/results/kall_moments.md
Usage : python scripts/kall_moments.py [--episodes 150]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_market as vm  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "data" / "results"


def market_moments(k, episodes: int) -> dict:
    params = {"promo_prob": vm.V2_SHOCKS["promo_prob"], "close_prob": vm.V2_SHOCKS["close_prob"],
              "stickiness": vm.V2_SHOCKS["stickiness"], "delta": vm.V2_PACE_DELTA,
              "sigma": vm.V2_AR1[1], "arrivals_scale": 1.0}
    cfg = vm.validation_config(**params)
    cfg = replace(cfg, demand=replace(cfg.demand, consideration_k=k))
    tape, occ = vm.simulate_tape(cfg, episodes)
    sim = vm.moments_from_tape(tape, min_hotels_disp=4)
    by_tight = {}
    for tight, cap in vm.V2_TIGHTNESS.items():
        c = replace(cfg, hotels=[replace(h, capacity=cap) for h in cfg.hotels])
        tp, oc = vm.simulate_tape(c, 120)
        by_tight[tight] = {"occupancy": oc, "sellout_share": vm.moments_from_tape(tp, 4)["sellout_share"]}
    return {"occupancy": occ, "sim": sim, "by_tightness": by_tight}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150)
    args = ap.parse_args()
    etape = vm.empirical_tape()
    emp = vm.moments_from_tape(etape, min_hotels_disp=15)
    emp["dispersion_by_bucket"] = vm.matched_dispersion(etape)
    res = {"k3": market_moments(3, args.episodes), "kall": market_moments(None, args.episodes)}
    out = {"episodes": args.episodes, "empirical": {"changes": emp["changes"], "sellout_share": emp["sellout_share"]}}
    md = ["# Validation market with and without the consideration cutoff (frozen parameters, no retuning)", "",
          "| moment | empirical | k = 3 | k = all |", "|---|---|---|---|"]
    for key in vm.CALIB_KEYS:
        md.append(f"| {key} | {emp['changes'][key]:.3f} | {res['k3']['sim']['changes'][key]:.3f} | "
                  f"{res['kall']['sim']['changes'][key]:.3f} |")
    md.append(f"| calibration distance | 0 | {vm.calib_distance(res['k3']['sim'], emp):.1f} | "
              f"{vm.calib_distance(res['kall']['sim'], emp):.1f} |")
    md.append(f"| occupancy, all rules (target {vm.OCC_TARGET}) | | {res['k3']['occupancy']:.3f} | "
              f"{res['kall']['occupancy']:.3f} |")
    for tight in vm.V2_TIGHTNESS:
        md.append(f"| sell-out share, {tight} | {emp['sellout_share']:.3f} | "
                  f"{res['k3']['by_tightness'][tight]['sellout_share']:.3f} | "
                  f"{res['kall']['by_tightness'][tight]['sellout_share']:.3f} |")
    md += ["", "Hold-out rows (§7 tolerances):", "", "| moment | empirical | k = 3 | k = all |", "|---|---|---|---|"]
    h3, ha = vm.holdout_table(res["k3"]["sim"], emp), vm.holdout_table(res["kall"]["sim"], emp)
    for a, b in zip(h3, ha):
        md.append(f"| {a['moment']} | {a['empirical']:.3f} | {a['simulated']:.3f} ({'pass' if a['pass'] else 'FAIL'}) | "
                  f"{b['simulated']:.3f} ({'pass' if b['pass'] else 'FAIL'}) |")
    for k, v in res.items():
        out[k] = {"occupancy": v["occupancy"], "changes": v["sim"]["changes"],
                  "calibration_distance": vm.calib_distance(v["sim"], emp),
                  "by_tightness": v["by_tightness"],
                  "holdout": vm.holdout_table(v["sim"], emp)}
    (RES / "kall_moments.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    (RES / "kall_moments.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
