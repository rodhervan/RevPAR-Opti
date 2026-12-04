"""Evaluate a trained market checkpoint inside its benchmark bracket, with
behavioral probes (docs/rl_market_model.md §8).

Usage (WSL, ray available):
    python scripts/run_stage2.py --preset memoryless --regime lagged \
        --checkpoint checkpoints_market/memoryless_lagged/best --episodes 100

Without --checkpoint: bracket + probes for the rule policies only (no ray).
Appends rows to data/results/stage2_results.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from revpar.market.benchmark import bracket_policies, probe_policy
from revpar.market.config import get_preset
from revpar.market.oracle import evaluate

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "results" / "stage2_results.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="memoryless")
    ap.add_argument("--regime", default="lagged", choices=["lagged", "full", "blind"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--label", default="PPO")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--probe-episodes", type=int, default=40)
    args = ap.parse_args()

    cfg = get_preset(args.preset, information_regime=args.regime)  # reward_scale 1 for eval
    seeds = [70_000 + i for i in range(args.episodes)]
    probe_seeds = [80_000 + i for i in range(args.probe_episodes)]

    policies, ceiling_label, proven = bracket_policies(cfg)
    if args.checkpoint:
        from revpar.market.benchmark import MarketRLPolicy  # lazy: needs ray
        policies[args.label] = MarketRLPolicy(args.checkpoint)

    rows = []
    for name, pol in policies.items():
        r = evaluate(cfg, pol, seeds)
        probes = probe_policy(cfg, pol, probe_seeds) if name != ceiling_label else {}
        rows.append({"preset": args.preset, "regime": args.regime, "policy": name,
                     **r, **probes})
        print(f"{name:28s} profit ${r['profit_mean']:9,.0f} ± {r['profit_se']:,.0f}  "
              f"occ {r['occupancy']:.2f}"
              + (f"  | scarcity {probes['scarcity_slope']:+.0f}  resp {probes['responsiveness']:+.2f}"
                 f"  demand-sens {probes['demand_sensitivity']:+.2f}" if probes else ""))

    ref = next(r for r in rows if r["policy"] == ceiling_label)["profit_mean"]
    if not proven:
        print("\nNOTE: rollout benchmark is not a proven ceiling; % of best-known policy.")
        ref = max(r["profit_mean"] for r in rows)
    print(f"\n% of {'ceiling' if proven else 'best-known'}:")
    for r in rows:
        r["pct_of_reference"] = r["profit_mean"] / ref if ref else float("nan")
        print(f"  {r['policy']:28s} {100 * r['pct_of_reference']:6.1f}%")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    write_header = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"\nappended -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
