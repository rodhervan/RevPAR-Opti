"""Zero-intelligence validation of the competitive market env (Phase 2 preview).

All-random markets, matched-pair ablations. If the environment alone (no
learning) produces theoretically expected economics, it is credible for
learning research — the MARLEM validation methodology.

Checks:
  A. Baseline all-ZI market: occupancy, RevPAR, lost customers.
  B. Scarcity ablation: halve total capacity -> occupancy and spill rise.
  C. Demand ablation: double arrivals -> revenue and spill rise.
  D. Behavioral ablation: replace one ZI with an Undercutter -> it gains
     market share; with a FixedPrice at the cap -> it loses share.

Usage: python scripts/market_zi_validation.py [--episodes 200]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from revpar.market.config import DemandConfig, ExperimentConfig, HotelConfig, MarketConfig
from revpar.market.env import CompetitiveHotelMarketEnv


def run(cfg: ExperimentConfig, episodes: int, seed0: int = 50_000) -> dict:
    env = CompetitiveHotelMarketEnv(cfg)
    agg = {name: {"revpar": [], "occ": [], "share": []} for name in env.names}
    market_rev, lost, surplus = [], [], []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        done = False
        while not done:
            _, _, done, _, info = env.step(np.array([0.0], dtype=np.float32))
        k = info["episode"]
        for name, h in k["hotels"].items():
            agg[name]["revpar"].append(h["revpar"])
            agg[name]["occ"].append(h["occupancy"])
            agg[name]["share"].append(h["market_share"])
        market_rev.append(k["market_revenue"])
        lost.append(k["lost_customers"])
        surplus.append(k["consumer_surplus"])
    return {
        "hotels": {
            n: {kk: float(np.mean(v)) for kk, v in d.items()} for n, d in agg.items()
        },
        "market_revenue": float(np.mean(market_rev)),
        "lost": float(np.mean(lost)),
        "surplus": float(np.mean(surplus)),
    }


def zi_market(n=4, capacity=100, arrivals=("uniform", 5, 15)) -> ExperimentConfig:
    return ExperimentConfig(
        hotels=[HotelConfig(f"zi{i}", capacity=capacity, behavior="zi_random")
                for i in range(n)],
        demand=DemandConfig(arrivals=arrivals),
        market=MarketConfig(horizon=30),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()
    failures = 0

    base = run(zi_market(), args.episodes)
    occ = np.mean([h["occ"] for h in base["hotels"].values()])
    print(f"A. baseline all-ZI: mean occ {occ:.3f}, market rev ${base['market_revenue']:,.0f}, "
          f"lost/ep {base['lost']:.1f}, surplus ${base['surplus']:,.0f}")

    scarce = run(zi_market(capacity=50), args.episodes)
    occ_s = np.mean([h["occ"] for h in scarce["hotels"].values()])
    print(f"B. half capacity:  mean occ {occ_s:.3f} (was {occ:.3f}), "
          f"lost/ep {scarce['lost']:.1f} (was {base['lost']:.1f})")
    if not (occ_s > occ and scarce["lost"] > base["lost"]):
        print("   FAIL: scarcity should raise occupancy and spill"); failures += 1

    hot = run(zi_market(arrivals=("uniform", 10, 30)), args.episodes)
    print(f"C. double demand:  market rev ${hot['market_revenue']:,.0f} "
          f"(was ${base['market_revenue']:,.0f}), lost/ep {hot['lost']:.1f}")
    if not (hot["market_revenue"] > base["market_revenue"] and hot["lost"] > base["lost"]):
        print("   FAIL: more demand should raise revenue and spill"); failures += 1

    mix = ExperimentConfig(
        hotels=[
            HotelConfig("undercut", behavior="undercutter", behavior_params={"delta": 5.0}),
            HotelConfig("zi1", behavior="zi_random"),
            HotelConfig("zi2", behavior="zi_random"),
            HotelConfig("cap_fixed", behavior="fixed", behavior_params={"price": 500.0}),
        ],
        demand=DemandConfig(),
        market=MarketConfig(horizon=30),
    )
    d = run(mix, args.episodes)
    sh = {n: h["share"] for n, h in d["hotels"].items()}
    print(f"D. behavior mix shares: " +
          ", ".join(f"{n} {s:.2f}" for n, s in sh.items()))
    if not (sh["undercut"] > max(sh["zi1"], sh["zi2"]) > sh["cap_fixed"]):
        print("   FAIL: undercutter should lead share; cap-priced fixed should trail")
        failures += 1

    print("\n" + ("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
