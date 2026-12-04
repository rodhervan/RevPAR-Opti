"""Evaluate every finished Demand v2 training run that is not yet in the results
file (pre-registration §6/§8). Idempotent and pausable: re-run any time.

For each checkpoints_market/<preset>_<regime>[_s<seed>]/final that exists and
has no row "PPO s<seed> (best)" in data/results/stage2_results.csv for that
preset/regime, run the bracket (rules, fixed best, empirical replay, informed
benchmark) plus the PPO best checkpoint on 200 common seeds, and store the
per-episode learner profits needed for the paired bootstrap in
data/results/v2_episodes/<preset>_<regime>_s<seed>.csv.

Usage (WSL, ray available): python scripts/eval_grid.py [--episodes 200] [--only v2_medium_R1]

Only the 37 pre-registered runs (revpar.market.grid.PREREG_RUNS) go to the
files above. Exploratory runs (pre-registration §12) need a flag:
  --explore           every other v2 run; bracket without the (slow) rollout
                      benchmark -> stage2_results_explore.csv, v2_episodes_explore/
  --checkpoint final  the `final` checkpoint of the pre-registered runs, PPO only
                      -> stage2_results_final.csv, v2_episodes_final/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from revpar.market.benchmark import bracket_policies, probe_policy
from revpar.market.config import PRESETS, get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.grid import PREREG_RUNS, RUN_RE
from revpar.market.oracle import evaluate

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints_market"
OUT = REPO / "data" / "results" / "stage2_results.csv"
EPI = REPO / "data" / "results" / "v2_episodes"


def per_episode_profit(cfg, policy, seeds: list[int]) -> list[float]:
    out = []
    for s in seeds:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=s)
        policy.reset(obs, info)
        total, done = 0.0, False
        while not done:
            price = policy.act(env, obs, info)
            from revpar.market.oracle import _price_to_action  # noqa: PLC0415
            obs, _, term, trunc, info = env.step(_price_to_action(env, price))
            total += info["learner_profit"]; done = term or trunc
        out.append(total)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--probe-episodes", type=int, default=40)
    ap.add_argument("--only", default=None, help="substring filter on run directory name")
    ap.add_argument("--explore", action="store_true", help="exploratory (non pre-registered) runs")
    ap.add_argument("--checkpoint", default="best", choices=["best", "final"])
    args = ap.parse_args()
    global OUT, EPI
    if args.explore and args.checkpoint == "final":
        ap.error("--checkpoint final applies to the pre-registered runs only")
    if args.explore:
        OUT, EPI = OUT.with_name("stage2_results_explore.csv"), EPI.with_name("v2_episodes_explore")
    elif args.checkpoint == "final":
        OUT, EPI = OUT.with_name("stage2_results_final.csv"), EPI.with_name("v2_episodes_final")

    done_rows = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["preset", "regime", "policy"])
    seeds = [70_000 + i for i in range(args.episodes)]
    probe_seeds = [80_000 + i for i in range(args.probe_episodes)]
    EPI.mkdir(parents=True, exist_ok=True)

    runs = []
    for d in sorted(CKPT.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "final").exists():
            continue
        if args.only and args.only not in d.name:
            continue
        if (d.name in PREREG_RUNS) == args.explore:
            continue
        preset, regime, seed = m.group(1), m.group(2), int(m.group(3) or 0)
        if preset not in PRESETS:      # e.g. v2_family (X5), evaluated by scripts/x5_eval.py
            continue
        label = f"PPO s{seed} ({args.checkpoint})"
        already = ((done_rows["preset"] == preset) & (done_rows["regime"] == regime)
                   & (done_rows["policy"] == label)).any()
        if not already:
            runs.append((d, preset, regime, seed, label))
    print(f"{len(runs)} run(s) to evaluate")

    from revpar.market.benchmark import MarketRLPolicy  # lazy: needs ray
    bracket_cache: dict[tuple, tuple] = {}
    for d, preset, regime, seed, label in runs:
        print(f"\n=== {d.name} ===")
        cfg = get_preset(preset, information_regime=regime)
        key = (preset, regime)
        need_bracket = (args.checkpoint == "best" and not (
            (done_rows["preset"] == preset) & (done_rows["regime"] == regime)).any())
        if need_bracket and key not in bracket_cache:
            bracket_cache[key] = bracket_policies(cfg)
            if args.explore:   # drop the rollout benchmark (hours per cell); not used in §12
                pols, lab, _ = bracket_cache[key]
                bracket_cache[key] = ({k: v for k, v in pols.items() if k != lab}, "", False)
        policies, ceiling_label, proven = bracket_cache.get(key, ({}, "", False))
        todo = dict(policies) if need_bracket else {}
        todo[label] = MarketRLPolicy(str(d / args.checkpoint))
        rows, episodes = [], {}
        for name, pol in todo.items():
            per_ep: list[float] = []
            r = evaluate(cfg, pol, seeds, collect=per_ep)     # one pass: aggregates + per-episode
            probes = probe_policy(cfg, pol, probe_seeds) if name != ceiling_label else {}
            rows.append({"preset": preset, "regime": regime, "policy": name, "seed": seed if name == label else "",
                         "ceiling_label": ceiling_label, "ceiling_proven": proven, **r, **probes})
            episodes[name] = per_ep
            print(f"  {name:28s} profit ${r['profit_mean']:9,.0f} ± {r['profit_se']:,.0f}  occ {r['occupancy']:.2f}")
        ep_file = EPI / f"{d.name}.csv"
        if ep_file.exists():   # bracket already stored for this run: keep it, add the PPO column
            old = pd.read_csv(ep_file)
            for k, v in episodes.items():
                old[k] = v
            old.to_csv(ep_file, index=False)
        else:
            pd.DataFrame(episodes).assign(seed_id=seeds).to_csv(ep_file, index=False)
        fields = sorted({k for k in done_rows.columns} | {k for r in rows for k in r})
        existing = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
        pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).reindex(columns=fields).to_csv(OUT, index=False)
        done_rows = pd.read_csv(OUT)
        print(f"  appended {len(rows)} row(s) -> {OUT.name}; episodes -> {EPI.name}/{d.name}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
