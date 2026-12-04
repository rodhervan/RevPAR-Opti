"""E1 diagnostic (pre-registration §12): how often the agent is strictly the most
expensive of four hotels that all have rooms (the state the 3-cheapest cutoff makes
invisible), and what it sells there. Replays best checkpoints on the evaluation
nights; with k = all the state is no longer invisible, which is the comparison.

Output: data/results/cliff_diagnostic.csv, data/results/cliff_diagnostic.md
Usage (WSL, needs ray): python scripts/cliff_diagnostic.py [--nights 200]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from revpar.market.benchmark import MarketRLPolicy
from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.grid import run_name
from revpar.market.oracle import _price_to_action

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints_market"
RES = REPO / "data" / "results"
CELLS = {  # preset -> seeds
    "v2_medium_R1": (0, 1, 2), "v2_medium_R1_kall": (0, 1, 2, 3),
    "v2_loose_R1": (0, 1), "v2_loose_R1_kall": (0, 1, 2, 3),
    "v2_loose_R0": (0, 1), "v2_loose_R0_kall": (0, 1, 2, 3),
}


def replay(preset: str, regime: str, seed: int, nights: list[int]) -> dict:
    cfg = get_preset(preset, information_regime=regime)
    pol = MarketRLPolicy(str(CKPT / run_name(preset, regime, seed) / "best"))
    top, top_sales, other_sales, periods, early_top, early = 0, 0.0, 0.0, 0, 0, 0
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=n)
        done = False
        while not done:
            lead, caps = env.t, list(env.capacities)
            obs, _, term, trunc, info = env.step(_price_to_action(env, pol.act(env, obs, info)))
            done = term or trunc
            prices = [info["prices"][h] for h in env.names]
            li = env.learner_idx
            all_open = all(c > 0 for c in caps)
            is_top = all_open and prices[li] > max(p for i, p in enumerate(prices) if i != li)
            periods += 1
            sold = info["sales"][env.names[li]]
            if is_top:
                top += 1; top_sales += sold
            else:
                other_sales += sold
            if lead >= 20:
                early += 1; early_top += int(is_top)
    return {"preset": preset, "regime": regime, "seed": seed,
            "share_top_of_four": top / periods, "share_top_early": early_top / max(1, early),
            "sales_per_period_top": top_sales / max(1, top),
            "sales_per_period_other": other_sales / max(1, periods - top)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=200)
    args = ap.parse_args()
    nights = [70_000 + i for i in range(args.nights)]
    rows = []
    for preset, seeds in CELLS.items():
        for regime in ("blind", "full"):
            for s in seeds:
                if (CKPT / run_name(preset, regime, s) / "best").exists():
                    rows.append(replay(preset, regime, s, nights))
                    print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "cliff_diagnostic.csv", index=False)
    g = df.groupby(["preset", "regime"]).mean(numeric_only=True).drop(columns="seed")
    md = ["# Agent strictly most expensive of four open hotels (best checkpoints, 200 nights)", "",
          "| cell | regime | share of periods | share at leads >= 20 | sales/period there | sales/period otherwise |",
          "|---|---|---|---|---|---|"]
    for (p, r), v in g.iterrows():
        md.append(f"| {p} | {r} | {v.share_top_of_four:.3f} | {v.share_top_early:.3f} | "
                  f"{v.sales_per_period_top:.2f} | {v.sales_per_period_other:.2f} |")
    (RES / "cliff_diagnostic.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
