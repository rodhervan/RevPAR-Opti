"""Compute the benchmark bracket (ZI floor, rule baselines, ceiling/benchmark)
for a preset — the frame every learned policy is reported inside
(docs/rl_market_model.md §8). Thin wrapper over revpar.market.benchmark.

Usage:
    python scripts/run_oracle_bracket.py [--episodes 100] [--preset memoryless|reactive|triangular]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from revpar.market.benchmark import bracket_policies
from revpar.market.config import get_preset
from revpar.market.oracle import evaluate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "results" / "stage2_bracket.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--preset", default="memoryless")
    ap.add_argument("--regime", default="lagged")
    args = ap.parse_args()
    cfg = get_preset(args.preset, information_regime=args.regime)
    seeds = [70_000 + i for i in range(args.episodes)]

    policies, label, proven = bracket_policies(cfg)
    rows = []
    for name, pol in policies.items():
        r = evaluate(cfg, pol, seeds)
        rows.append({"roster": args.preset, "regime": args.regime, "policy": name, **r})
        print(f"{name:28s} profit ${r['profit_mean']:9,.0f} ± {r['profit_se']:,.0f}   occ {r['occupancy']:.2f}")
    ref = rows[-1]["profit_mean"]
    if not proven:
        print("\nNOTE: rollout benchmark is NOT a proven upper bound; % of best-known policy.")
        ref = max(r["profit_mean"] for r in rows)
    print("\n% of ceiling / best-known:")
    for r in rows:
        r["pct_of_ceiling"] = r["profit_mean"] / ref if ref else float("nan")
        print(f"  {r['policy']:28s} {100 * r['pct_of_ceiling']:6.1f}%")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    header = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if header:
            w.writeheader()
        w.writerows(rows)
    print(f"\nappended -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
