"""Evaluate one configuration of a multi-seed campaign (pre-registration §14).

For <preset> <regime>, every finished seed under --root (run dirs
<preset>_<regime>[_s<seed>] with final/) is evaluated with its best and final
checkpoints on the evaluation nights 70000-70199. The rule-based baselines of the
preset (bracket without the rollout benchmark) are evaluated once per preset.
`v2_family` agents are evaluated in the X5 test markets instead.

Idempotent and incremental: (seed, checkpoint) pairs already stored are skipped, so
it can run after each array and again after resubmissions.

Outputs under --out (default HPC/results/hpc30):
  episodes/<preset>_<regime>.csv   seed, checkpoint, seed_id, profit (per night)
  summary/<preset>_<regime>.csv    seed, checkpoint + evaluate() aggregates (+ probes for best)
  bracket/<preset>.csv             policy, seed_id, profit (baselines, per night)
  family/<regime>.csv              seed, checkpoint, test, seed_id, profit (v2_family only)

Usage: python scripts/campaign_eval.py --root checkpoints_hpc30 --preset P --regime R
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd

from revpar.market.benchmark import MarketRLPolicy, bracket_policies, probe_policy
from revpar.market.config import get_preset
from revpar.market.oracle import evaluate

REPO = Path(__file__).resolve().parents[1]
NIGHTS = [70_000 + i for i in range(200)]
PROBE_NIGHTS = [80_000 + i for i in range(40)]


def seeds_in(root: Path, preset: str, regime: str) -> dict[int, Path]:
    pat = re.compile(rf"^{re.escape(preset)}_{re.escape(regime)}(?:_s(\d+))?$")
    out = {}
    for d in root.iterdir() if root.exists() else []:
        m = pat.match(d.name)
        if m and (d / "final").exists():
            out[int(m.group(1) or 0)] = d
    return dict(sorted(out.items()))


def append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path: Path, cols: list[str]) -> set:
    if not path.exists():
        return set()
    d = pd.read_csv(path, usecols=cols)
    return set(map(tuple, d.drop_duplicates().to_numpy().tolist()))


def eval_bracket(preset: str, out: Path) -> None:
    f = out / "bracket" / f"{preset}.csv"
    if f.exists():
        return
    cfg = get_preset(preset, information_regime="blind")
    policies, label, _ = bracket_policies(cfg)
    rows = []
    for name, pol in policies.items():
        if name == label:          # rollout benchmark: hours per preset, not used
            continue
        per: list[float] = []
        evaluate(cfg, pol, NIGHTS, collect=per)
        rows += [{"policy": name, "seed_id": n, "profit": p} for n, p in zip(NIGHTS, per)]
        print(f"  bracket {name:24s} {sum(per) / len(per):9,.0f}", flush=True)
    # atomic: two regimes of the same preset may evaluate at the same time
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, f)


def eval_agents(root: Path, preset: str, regime: str, out: Path) -> None:
    ep = out / "episodes" / f"{preset}_{regime}.csv"
    sm = out / "summary" / f"{preset}_{regime}.csv"
    have = done_keys(ep, ["seed", "checkpoint"])
    cfg = get_preset(preset, information_regime=regime)
    for seed, d in seeds_in(root, preset, regime).items():
        for ck in ("best", "final"):
            if (seed, ck) in have or not (d / ck).exists():
                continue
            pol = MarketRLPolicy(str(d / ck))
            per: list[float] = []
            agg = evaluate(cfg, pol, NIGHTS, collect=per)
            probes = probe_policy(cfg, pol, PROBE_NIGHTS) if ck == "best" else {}
            append(ep, [{"seed": seed, "checkpoint": ck, "seed_id": n, "profit": p} for n, p in zip(NIGHTS, per)])
            append(sm, [{"seed": seed, "checkpoint": ck, **agg, **probes}])
            print(f"  seed {seed:2d} {ck:5s} profit {agg['profit_mean']:9,.0f}", flush=True)


def eval_family(root: Path, regime: str, out: Path) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from x5_eval import TESTS, run_family_agent  # noqa: PLC0415
    f = out / "family" / f"{regime}.csv"
    have = done_keys(f, ["seed", "checkpoint"])
    for seed, d in seeds_in(root, "v2_family", regime).items():
        for ck in ("best", "final"):
            if (seed, ck) in have or not (d / ck).exists():
                continue
            pol = MarketRLPolicy(str(d / ck))
            rows = []
            for test, (params, _) in TESTS.items():
                per = run_family_agent(pol, params, regime, NIGHTS)
                rows += [{"seed": seed, "checkpoint": ck, "test": test, "seed_id": n, "profit": p}
                         for n, p in zip(NIGHTS, per)]
            append(f, rows)
            print(f"  family seed {seed:2d} {ck:5s} done", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--out", default=str(REPO / "HPC" / "results" / "hpc30"))
    args = ap.parse_args()
    root, out = Path(args.root).expanduser(), Path(args.out)
    print(f"=== evaluate {args.preset} / {args.regime}: {len(seeds_in(root, args.preset, args.regime))} finished seeds ===")
    if args.preset == "v2_family":
        eval_family(root, args.regime, out)
    else:
        eval_bracket(args.preset, out)
        eval_agents(root, args.preset, args.regime, out)
    print("=== done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
