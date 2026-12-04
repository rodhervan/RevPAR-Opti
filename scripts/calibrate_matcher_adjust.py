"""Low-reaction informed market (pre-registration §29, advisor item O1.1).

The matcher of the informed roster (R1) matches the lagged median of the other hotels in full each day, and the
one-day comp-set pass-through of the R1 markets is 0.30-0.33 against 0.047 in NYC (HPC/results/validation/). Here
the matcher moves only a share `adjust` of the way to that median each day. For each capacity (100 and 150 rooms)
`adjust` is solved by bisection so that the pass-through on the simulated daily tape, with the learner slot priced by
the pace rule (as the "pace" slot of scripts/validate_trained_markets.py, nights 90000-90149), equals the NYC
estimate. Nothing else changes (arrivals, WTP, the other rivals); occupancy is reported.

Output: data/calibration/matcher_adjust_params.json
Usage : python scripts/calibrate_matcher_adjust.py [--grid] [--episodes 150]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_trained_markets as VT  # noqa: E402

OUT = REPO / "data" / "calibration" / "matcher_adjust_params.json"
TARGET = 0.047          # NYC one-day comp-set pass-through (data/results/nyc_competitor_response_2026-10-27.json)


RMS = None              # --inv: the informed rival also manages its inventory (X4 `inv`), §29 combined market


def tape(tight: str, adjust: float, episodes: int, seed0: int = 90_000) -> tuple[pd.DataFrame, float]:
    from revpar.market.benchmark import bracket_policies
    from revpar.market.config import preset_v2
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    cfg = preset_v2(tight, "R1", consideration_k=None, matcher_adjust=adjust, rms_params=RMS)
    from dataclasses import replace
    cfg = replace(cfg, market=replace(cfg.market, information_regime="lagged"))
    env = CompetitiveHotelMarketEnv(cfg)
    pol = bracket_policies(replace(cfg, market=replace(cfg.market, information_regime="blind")))[0]["Pace rule"]
    rows, occ = [], []
    for e in range(episodes):
        obs, info = env.reset(seed=seed0 + e)
        pol.reset(obs, info)
        done = False
        while not done:
            lead = env.t
            p = pol.act(env, obs, info)
            obs, _, term, trunc, info = env.step(_price_to_action(env, p))
            done = term or trunc
            for i, name in enumerate(env.names):
                q = info["prices"][name]
                open_ = env.capacities[i] + info["sales"][name] > 0
                rows.append({"hotel": name, "night": f"e{e}", "lead": lead, "price": q,
                             "available": bool(open_ if i == env.learner_idx
                                               else open_ and q < env.mkt.price_max - 1e-6)})
        occ.append(float(np.mean([h["occupancy"] for h in env.episode_kpis()["hotels"].values()])))
    return pd.DataFrame(rows), float(np.mean(occ))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true", help="only print the pass-through on a grid of adjust values")
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--tights", nargs="+", default=["medium", "loose"])
    ap.add_argument("--inv", action="store_true", help="combined market: inventory-managing informed rival; "
                    "writes matcher_adjust_inv_params.json")
    a = ap.parse_args()
    global RMS, OUT
    if a.inv:
        from revpar.market.config import V2_ARRIVAL_PROFILE, V2_OCC_TARGET
        RMS = {"curve_profile": V2_ARRIVAL_PROFILE, "target_occ": V2_OCC_TARGET}
        OUT = OUT.with_name("matcher_adjust_inv_params.json")
    if a.grid:
        for t in a.tights:
            for adj in (1.0, 0.5, 0.2, 0.1, 0.05, 0.0):
                d, occ = tape(t, adj, a.episodes)
                pt = VT.passthrough(d)
                print(f"{t} adjust {adj}: pass-through {pt['b']:+.3f} (se {pt['se']:.3f}), occupancy {occ:.3f}",
                      flush=True)
        return 0
    out = {}
    for t in a.tights:
        lo, hi = 0.0, 1.0
        b_lo = VT.passthrough(tape(t, lo, a.episodes)[0])["b"]
        if b_lo > TARGET:
            print(f"{t}: pass-through {b_lo:+.3f} even with a frozen matcher; target unreachable", flush=True)
            out[t] = {"adjust": 0.0, "reachable": False, "passthrough_at_0": b_lo}
            continue
        for _ in range(8):
            mid = (lo + hi) / 2
            b = VT.passthrough(tape(t, mid, a.episodes)[0])["b"]
            lo, hi = (mid, hi) if b < TARGET else (lo, mid)
        adj = round((lo + hi) / 2, 3)
        d, occ = tape(t, adj, a.episodes)
        pt = VT.passthrough(d)
        out[t] = {"adjust": adj, "reachable": True, "passthrough": pt, "occupancy": occ, "target": TARGET}
        print(f"{t}: adjust {adj} -> pass-through {pt['b']:+.3f} (se {pt['se']:.3f}), occupancy {occ:.3f}",
              flush=True)
    out["note"] = "pre-registration §29, advisor item O1.1; learner slot = pace rule; nights 90000-90149"
    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("saved", OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
