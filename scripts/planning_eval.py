"""Evaluate the §17 planning policies on the fixed-customer nights (pre-registration §17).

Every (market, policy, information version, night) is one task; tasks run in parallel and
each result is appended as soon as it finishes, so the run can be stopped and restarted
(finished nights are skipped). Cheap policies run first.

Output: HPC/results/crn_planning/<preset>/policies.csv
        (policy, regime="planner", seed=0, seed_id, profit, path: same columns as crn_eval)
Usage : python scripts/planning_eval.py [--presets P ...] [--policies myopic dlp saa]
                                        [--infos informed realistic] [--nights 200] [--workers N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("REVPAR_PLANNING_OUT", REPO / "HPC" / "results" / "crn_planning"))
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
NIGHTS = [70_000 + i for i in range(200)]


def run_night(preset: str, policy: str, info: str, night: int) -> dict:
    from revpar.market.config import get_preset
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    from revpar.market.planning import POLICIES

    cfg = get_preset(preset, information_regime="lagged")
    cfg = replace(cfg, market=replace(cfg.market, crn=True))
    env = CompetitiveHotelMarketEnv(cfg)
    obs, inf = env.reset(seed=night)
    pol = POLICIES[policy](cfg, info)
    pol.night = night
    pol.reset(obs, inf)
    t0, total, path, done = time.perf_counter(), 0.0, [], False
    while not done:
        p = pol.act(env, obs, inf)
        path.append(round(p, 4))
        obs, _, done, _, inf = env.step(_price_to_action(env, p))
        total += inf["learner_profit"]
    row = {"preset": preset, "policy": pol.label, "regime": "planner", "seed": 0, "seed_id": night,
           "profit": total, "path": json.dumps(path), "seconds": round(time.perf_counter() - t0, 1)}
    if getattr(pol, "diag", None):                     # DLP: first-period price mix per day (§29, O4)
        row["diag"] = json.dumps(pol.diag)
    return row


def label(policy: str, info: str) -> str:
    from revpar.market.planning import POLICIES
    return f"{POLICIES[policy].name} ({POLICIES[policy].INFO_ES[info]})"


def merge(presets) -> int:
    for p in presets:
        parts = sorted((OUT / p / "parts").glob("*.csv"))
        if not parts:
            continue
        f = OUT / p / "policies.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.concat([old] + [pd.read_csv(x) for x in parts]).drop_duplicates(["policy", "seed_id"], keep="first")
        new.to_csv(f, index=False)
        print(f"{p}: {len(new) - len(old)} rows merged from {len(parts)} part file(s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="+", default=CELLS)
    ap.add_argument("--policies", nargs="+", default=["myopic", "dlp", "saa"])
    ap.add_argument("--infos", nargs="+", default=["informed", "realistic"])
    ap.add_argument("--nights", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk", type=int, help="cluster task: run only block CHUNK of --chunks blocks of nights, "
                    "writing <preset>/parts/<policy>_<info>_c<CHUNK>.csv")
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="append every parts/*.csv into policies.csv (deduplicated)")
    args = ap.parse_args()
    if args.merge:
        return merge(args.presets)
    nights = NIGHTS[: args.nights]
    if args.chunk is not None:
        nights = nights[args.chunk::args.chunks]

    done = set()
    for p in args.presets:
        for f in [OUT / p / "policies.csv", *sorted((OUT / p / "parts").glob("*.csv"))]:
            if f.exists():
                d = pd.read_csv(f, usecols=["policy", "seed_id"])
                done |= {(p, a, int(b)) for a, b in zip(d.policy, d.seed_id)}
    tasks = [(p, pol, inf, n) for pol in args.policies for inf in args.infos for p in args.presets for n in nights
             if (p, label(pol, inf), n) not in done]
    print(f"{len(tasks)} night(s) to run with {args.workers} workers ({len(done)} done before)", flush=True)
    t0, k = time.time(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_night, *t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            f = OUT / r.pop("preset") / "policies.csv"
            if args.chunk is not None:
                pol_key = [k for k in args.policies if label(k, args.infos[0]) == r["policy"]][0]
                f = f.parent / "parts" / f"{pol_key}_{args.infos[0]}_c{args.chunk}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([r]).to_csv(f, mode="a", header=not f.exists(), index=False)
            k += 1
            if k % 50 == 0 or k == len(tasks):
                el = time.time() - t0
                print(f"  {k}/{len(tasks)} nights, {el / 60:.0f} min elapsed, ~{el / k * (len(tasks) - k) / 60:.0f} min left",
                      flush=True)
    print("=== done ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
