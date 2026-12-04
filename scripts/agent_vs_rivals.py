"""Agent vs competitors: price paths and final outcomes per hotel.

Replays the trained PPO agent (best checkpoint) and the three rule-based rivals
on common evaluation nights, and records for every hotel:
  * the posted price at each lead time (days before arrival);
  * the final outcomes of the night: occupancy, ADR, profit.

Runs in WSL (needs ray for the checkpoint). Output CSVs:
  data/results/agent_vs_rivals_paths_<preset>.csv    preset, regime, seed_ckpt, night, lead, hotel, price, sold
  data/results/agent_vs_rivals_final_<preset>.csv    preset, regime, seed_ckpt, night, hotel, occupancy, adr, profit

Usage: python scripts/agent_vs_rivals.py [--preset v2_medium_R1] [--nights 200] [--no-truncate]

--no-truncate keeps simulating the rivals after the agent sells out (the agent
then posts its last price and sells nothing), so rival outcomes and market
totals are not cut short; outputs get the suffix _untrunc. Only pre-registered
runs (revpar.market.grid.PREREG_RUNS) are replayed, unless --explore (pre-registration
§12-13 runs, seeds 0-3).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from revpar.market.benchmark import MarketRLPolicy
from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.grid import PREREG_RUNS, run_name
from revpar.market.oracle import _price_to_action

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints_market"
OUT = REPO / "data" / "results"


def run(preset: str, regime: str, ckpt_dir: Path, nights: list[int], seed_ckpt: int,
        truncate: bool = True):
    cfg = get_preset(preset, information_regime=regime)
    if not truncate:
        cfg = replace(cfg, market=replace(cfg.market, end_on_learner_sellout=False))
    policy = MarketRLPolicy(str(ckpt_dir / "best"))
    paths, finals = [], []
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=n)
        policy.reset(obs, info)
        done = False
        while not done:
            lead = env.t
            price = policy.act(env, obs, info)
            obs, _, term, trunc, info = env.step(_price_to_action(env, price))
            done = term or trunc
            for h, p in info["prices"].items():
                paths.append({"preset": preset, "regime": regime, "seed_ckpt": seed_ckpt,
                              "night": n, "lead": lead, "hotel": h, "price": p,
                              "sold": info["sales"][h]})
        for h, k in env.episode_kpis()["hotels"].items():
            finals.append({"preset": preset, "regime": regime, "seed_ckpt": seed_ckpt,
                           "night": n, "hotel": h, "occupancy": k["occupancy"],
                           "adr": k["adr"], "profit": k["profit"]})
    return paths, finals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="v2_medium_R1")
    ap.add_argument("--nights", type=int, default=200)
    ap.add_argument("--no-truncate", action="store_true")
    ap.add_argument("--explore", action="store_true", help="replay exploratory runs (seeds 0-3)")
    args = ap.parse_args()
    suffix = "_untrunc" if args.no_truncate else ""
    nights = [70_000 + i for i in range(args.nights)]   # same evaluation nights as the grid
    all_paths, all_finals = [], []
    for regime in ("blind", "lagged", "full"):
        for s in (0, 1, 2, 3) if args.explore else (0, 1, 2):
            d = CKPT / run_name(args.preset, regime, s)
            if (d.name in PREREG_RUNS) == args.explore or not (d / "final").exists():  # finished runs only
                continue
            print(f"{d.name} ...", flush=True)
            p, f = run(args.preset, regime, d, nights, s, truncate=not args.no_truncate)
            all_paths += p
            all_finals += f
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_paths).to_csv(OUT / f"agent_vs_rivals_paths_{args.preset}{suffix}.csv", index=False)
    pd.DataFrame(all_finals).to_csv(OUT / f"agent_vs_rivals_final_{args.preset}{suffix}.csv", index=False)
    print("saved", args.preset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
