"""Fixed-customer evaluation with the clairvoyant reference (pre-registration §15).

For one market (preset), on the evaluation nights 70000-70199 in fixed-customer mode:
  1. the rule baselines (bracket without the rollout benchmark) and every trained agent of
     the 30-seed campaign (best checkpoints, all regimes found) are evaluated, recording
     each night's profit and price path;
  2. the clairvoyant planner (revpar.market.clairvoyant.plan) is run on every night,
     seeded with all those price paths, so it is never below any evaluated policy.

Outputs under --out/<preset>/:
  policies.csv  policy, regime, seed, seed_id, profit
  oracle.csv    seed_id, profit, beam_best, seed_best, starts (json), path (json)
Idempotent: finished parts are skipped. Planner nights run in parallel (--workers).

Usage (cluster or WSL; agents need ray/torch):
  python scripts/crn_eval.py --preset v2_medium_R1_kall --ckpt-root checkpoints_hpc30 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

from revpar.market.benchmark import bracket_policies
from revpar.market.clairvoyant import plan
from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action

REPO = Path(__file__).resolve().parents[1]
NIGHTS = [70_000 + i for i in range(200)]
REGIMES = ("blind", "lagged", "full", "rms_only", "no_rms", "oracle")


def crn(cfg):
    return replace(cfg, market=replace(cfg.market, crn=True))


def run_policy(cfg, pol, nights):
    """Per-night (profit, price path) of a policy in fixed-customer mode."""
    out = []
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=n)
        if hasattr(pol, "reset"):
            pol.reset(obs, info)
        total, path, done = 0.0, [], False
        while not done:
            p = float(pol.act(env, obs, info))
            obs, _, term, trunc, info = env.step(_price_to_action(env, p))
            total += info["learner_profit"]
            path.append(round(min(max(p, env.mkt.price_min), env.mkt.price_max), 4))
            done = term or trunc
        out.append((total, path))
    return out


def agent_runs(root: Path, preset: str, finished_only: bool = False) -> list[tuple[str, int, Path]]:
    pat = re.compile(rf"^{re.escape(preset)}_({'|'.join(REGIMES)})(?:_s(\d+))?$")
    runs = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        m = pat.match(d.name)
        if m and (d / "best").exists() and (not finished_only or (d / "final").exists()):
            runs.append((m.group(1), int(m.group(2) or 0), d))
    return runs


def _plan_night(args):
    preset, night, paths = args
    r = plan(get_preset(preset), night, init_paths=paths)
    return {"seed_id": night, "profit": r.profit, "beam_best": r.beam_profit, "seed_best": r.seed_profit,
            "starts": json.dumps(r.starts), "path": json.dumps(r.path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--ckpt-root", default="checkpoints_hpc30")
    ap.add_argument("--out", default=str(REPO / "HPC" / "results" / "crn"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--nights", type=int, default=200)
    ap.add_argument("--label", default="PPO", help="policy name recorded for the agents (§16: algorithm)")
    ap.add_argument("--finished-only", action="store_true",
                    help="only runs whose training finished (final/ exists): partial evaluations while a campaign runs")
    ap.add_argument("--agents-only", action="store_true",
                    help="evaluate the agents only (no rules, no planner); §16 scores new algorithms "
                         "against the §15 planner, taking the per-night max of planner and agent")
    ap.add_argument("--no-planner", action="store_true",
                    help="rules and agents but no clairvoyant planner (§29 sensitivity markets)")
    args = ap.parse_args()
    nights = NIGHTS[: args.nights]
    out = Path(args.out) / args.preset
    out.mkdir(parents=True, exist_ok=True)
    pf, of = out / "policies.csv", out / "oracle.csv"
    done = pd.read_csv(pf) if pf.exists() else pd.DataFrame(columns=["policy", "regime", "seed"])
    have = set(zip(done["policy"], done["regime"], done["seed"].astype(int)))
    paths: dict[int, list] = {n: [] for n in nights}
    rows = []

    def record(name, regime, seed, res):
        for n, (profit, path) in zip(nights, res):
            rows.append({"policy": name, "regime": regime, "seed": seed, "seed_id": n,
                         "profit": profit, "path": json.dumps(path)})

    # 1a. rule baselines
    base_cfg = crn(get_preset(args.preset, information_regime="blind"))
    policies, label, _ = bracket_policies(get_preset(args.preset, information_regime="blind"))
    for name, pol in ({} if args.agents_only else policies).items():
        if name == label or (name, "rule", 0) in have:
            continue
        record(name, "rule", 0, run_policy(base_cfg, pol, nights))
        print(f"  rule {name:24s} {sum(r['profit'] for r in rows[-len(nights):]) / len(nights):9,.0f}", flush=True)
    # 1b. trained agents
    from revpar.market.benchmark import MarketRLPolicy  # noqa: PLC0415  (needs torch/ray)
    for regime, seed, d in agent_runs(Path(args.ckpt_root), args.preset, args.finished_only):
        if (args.label, regime, seed) in have:
            continue
        cfg = crn(get_preset(args.preset, information_regime=regime))
        record(args.label, regime, seed, run_policy(cfg, MarketRLPolicy(str(d / "best")), nights))
        print(f"  {args.label} {regime:8s} seed {seed:2d} {sum(r['profit'] for r in rows[-len(nights):]) / len(nights):9,.0f}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(pf, mode="a", header=not pf.exists(), index=False)
    if args.agents_only or args.no_planner:
        return 0
    allp = pd.read_csv(pf)
    for n, g in allp.groupby("seed_id"):
        if n in paths:
            paths[n] = [json.loads(p) for p in g["path"]]

    # 2. clairvoyant planner, seeded with every policy's path on the same night
    todo = [n for n in nights if not (of.exists() and n in set(pd.read_csv(of)["seed_id"]))]
    print(f"  planner: {len(todo)} night(s) with {args.workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, res in enumerate(ex.map(_plan_night, [(args.preset, n, paths[n]) for n in todo]), 1):
            pd.DataFrame([res]).to_csv(of, mode="a", header=not of.exists(), index=False)
            if k % 20 == 0:
                print(f"    {k}/{len(todo)} nights planned", flush=True)
    o = pd.read_csv(of)
    best_pol = allp.groupby(["policy", "regime"])["profit"].mean().max()
    print(f"=== {args.preset}: clairvoyant {o['profit'].mean():,.0f} per night; best evaluated policy {best_pol:,.0f} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
