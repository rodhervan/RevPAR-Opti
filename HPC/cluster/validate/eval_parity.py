"""Evaluate one checkpoint on fixed nights and dump per-night profits as JSON.

Run the same command locally (WSL) and on Hypatia, then compare the two JSON files
with compare_parity.py: identical numbers mean checkpoints, simulator and package
versions behave the same on both machines.
Usage: python HPC/cluster/validate/eval_parity.py <checkpoint_dir> <preset> <regime> <out.json> [--nights 20]
"""
from __future__ import annotations

import argparse
import json
import platform

from revpar.market.benchmark import MarketRLPolicy
from revpar.market.config import get_preset
from revpar.market.oracle import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("preset")
ap.add_argument("regime")
ap.add_argument("out")
ap.add_argument("--nights", type=int, default=20)
args = ap.parse_args()

nights = [70_000 + i for i in range(args.nights)]       # same evaluation nights as cross_eval.py
per: list[float] = []
evaluate(get_preset(args.preset, information_regime=args.regime), MarketRLPolicy(args.checkpoint), nights, collect=per)
json.dump({"host": platform.node(), "nights": nights, "profit": per}, open(args.out, "w"), indent=1)
print(f"{platform.node()}: mean profit over {len(per)} nights = {sum(per) / len(per):,.2f} -> {args.out}")
