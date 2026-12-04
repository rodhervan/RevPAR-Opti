"""Logged pricing history for offline learning (pre-registration §16.7).

A hotel's own history: on past nights (seeds 60000+, disjoint from every other set) the hotel
priced with the fair DLP planner of §17.1 plus a manager's deviation N(0, NOISE) USD, clipped to
the price range. Every period is recorded as the agent would see it (lagged observation), with
the action in the agent's units, the scaled reward and the next observation. Training mode
(not fixed-customer), as for every RL run.

Output: data/offline/<preset>/part_<start>.parquet   (RLlib column format: obs, actions, rewards,
        new_obs, terminateds, truncateds, eps_id, t) + part_<start>.json (prices and profits)
        --test: the same pricing (the behaviour policy) on the fixed-customer test nights, written as
        HPC/results/crn_planning/<preset>/parts/historial_c<start>.csv (merge: planning_eval.py --merge)
Usage : python scripts/offline_data.py --preset v2_medium_R1_kall --start 60000 --count 100 [--workers 8]
        python scripts/offline_data.py --preset v2_medium_R1_kall --test --start 70000 --count 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("REVPAR_OFFLINE_DATA", REPO / "data" / "offline"))
NOISE = float(os.environ.get("REVPAR_OFFLINE_NOISE", 20.0))   # sd of the manager's deviation from the planner's price, USD
TAG = "" if NOISE == 20.0 else f"_sd{NOISE:.0f}"               # §29 addition of 2026-11-29: wider logs (50, 80 USD)
REWARD_SCALE = 1e-3   # as in every training run
LABEL = "DLP con desvíos (historial)" if not TAG else f"DLP con desvíos sd{NOISE:.0f} (historial)"


def night_rows(args) -> tuple[list[dict], dict]:
    preset, night, crn = args
    from dataclasses import replace
    from revpar.market.config import get_preset
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    from revpar.market.planning import POLICIES

    cfg = get_preset(preset, information_regime="lagged", reward_scale=REWARD_SCALE)
    if crn:
        cfg = replace(cfg, market=replace(cfg.market, crn=True))
    env = CompetitiveHotelMarketEnv(cfg)
    obs, inf = env.reset(seed=night)
    pol = POLICIES["dlp"](cfg, "fair")
    pol.night = night
    pol.reset(obs, inf)
    rng = np.random.default_rng([16_7, night])
    rows, prices, profit, done, t = [], [], 0.0, False, 0
    while not done:
        p = float(np.clip(pol.act(env, obs, inf) + rng.normal(0.0, NOISE), env.mkt.price_min, env.mkt.price_max))
        a = _price_to_action(env, p)
        nobs, r, term, trunc, inf = env.step(a)
        done = term or trunc
        rows.append({"obs": np.asarray(obs, np.float32).tolist(), "actions": a.tolist(), "rewards": float(r),
                     "new_obs": np.asarray(nobs, np.float32).tolist(), "terminateds": bool(term),
                     "truncateds": bool(trunc), "eps_id": f"{preset}_{night}", "t": t})
        prices.append(round(p, 2))
        profit += inf["learner_profit"]
        obs, t = nobs, t + 1
    return rows, {"seed_id": night, "profit": profit, "path": prices}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True)
    ap.add_argument("--start", type=int, default=60_000)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--test", action="store_true", help="behaviour policy on the fixed-customer test nights")
    a = ap.parse_args()
    import pandas as pd  # noqa: PLC0415
    tasks = [(a.preset, n, a.test) for n in range(a.start, a.start + a.count)]
    if a.test:
        part = REPO / "HPC" / "results" / "crn_planning" / a.preset / "parts" / f"historial{TAG}_c{a.start}.csv"
        if part.exists():
            print(f"exists: {part}")
            return 0
        part.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(night_rows, tasks))
        pd.DataFrame([{"policy": LABEL, "regime": "planner", "seed": 0, "seed_id": s["seed_id"],
                       "profit": s["profit"], "path": json.dumps(s["path"]), "seconds": ""}
                      for _, s in res]).to_csv(part, index=False)
        print(f"{a.preset} test nights {a.start}-{a.start + a.count - 1}: "
              f"profit per night {np.mean([s['profit'] for _, s in res]):,.0f}")
        return 0
    out = OUT / a.preset
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"part_{a.start}.parquet"
    if part.exists():
        print(f"exists: {part}")
        return 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(night_rows, tasks))
    rows = [r for night, _ in res for r in night]
    tmp = part.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    (out / f"part_{a.start}.json").write_text(json.dumps([s for _, s in res]))
    tmp.rename(part)
    prof = [s["profit"] for _, s in res]
    print(f"{a.preset} nights {a.start}-{a.start + a.count - 1}: {len(rows)} transitions, "
          f"profit per night {np.mean(prof):,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
