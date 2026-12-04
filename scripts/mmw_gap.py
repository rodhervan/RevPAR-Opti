"""Mak-Morton-Wood optimality gap of the SAA50-3p planner on sampled decision days (pre-registration §29, advisor
item O3.3).

On each sampled (night, day) the true market is replayed to that day along the price path the equally informed
SAA50-3p planner posted in the fixed-customer evaluation (HPC/results/crn_planning/<preset>/, merged or parts), with
the planner's demand filter updated and sampled exactly as in that run, so the state and the filter are the planner's
own. On that day, within the planner's model (estimated rivals, filter levels) and plan class (three prices, 25 USD
grid, today's price refined by 5-15 USD):
  - candidate plan = the planner's own solve with its 50 futures (today's price is checked against the logged one);
  - upper estimate = mean optimal value of M = 10 independent solves with 50 fresh futures each (Mak, Morton and
    Wood 1999); the solve is a coordinate search, not an exact maximisation, so this estimate is biased low;
  - lower estimate = value of the candidate plan on N' = 500 fresh futures;
  - gap = upper - lower, as a share of lower, with a normal 95% interval from the two standard errors;
  - stability: today's price with 20, 50 and 100 futures (nested samples).
Output: HPC/results/mmw/<preset>/parts/c<CHUNK>.csv (one row per sampled day); analysis with --report.
Usage : python scripts/mmw_gap.py --preset v2_medium_R1_kall --chunk 0 --chunks 6
        python scripts/mmw_gap.py --report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
PLAN = REPO / "HPC" / "results" / "crn_planning"
OUT = REPO / "HPC" / "results" / "mmw"
CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
NIGHTS = [70_000 + i for i in range(200)]
SAMPLES, M, N, N_EVAL = 30, 10, 50, 500
LABEL = "SAA50-3p (justo)"


def sampled_days(preset: str) -> list[tuple[int, int]]:
    """30 (night, days-to-arrival) pairs per market, fixed before any run: nights without replacement among the 200
    evaluation nights, days uniform on 3..30 (the three-price plan is used from day 3 on)."""
    import zlib
    rng = np.random.default_rng([2911, zlib.crc32(preset.encode())])
    nights = rng.choice(NIGHTS, SAMPLES, replace=False)
    days = rng.integers(3, 31, SAMPLES)
    return [(int(n), int(d)) for n, d in zip(nights, days)]


def logged_paths(preset: str) -> dict[int, list[float]]:
    files = [PLAN / preset / "policies.csv", *sorted((PLAN / preset / "parts").glob("saa50_3p_fair_c*.csv"))]
    out = {}
    for f in files:
        if f.exists():
            d = pd.read_csv(f, usecols=["policy", "seed_id", "path"])
            for n, p in zip(d.seed_id[d.policy == LABEL], d.path[d.policy == LABEL]):
                out.setdefault(int(n), json.loads(p))
    return out


def solve3(pol, env, seeds, levels):
    """SAA3.decide (plan3 branch) on given futures, returning the plan and its in-sample value."""
    from revpar.market.planning import branch_fair
    lo, hi = env.mkt.price_min, env.mkt.price_max
    grid = np.arange(lo, hi + 1e-9, pol.step)
    bases = [branch_fair(env, sd, lv, pol.model, pol.prev_prices) for sd, lv in zip(seeds, levels)]
    two = {(p1, p2): pol._score(bases, p1, p2) for p1 in grid for p2 in grid}
    (p1, p2), _ = max(two.items(), key=lambda kv: kv[1])
    cache = {(p1, p2, p2): two[(p1, p2)]}

    def score(plan):
        if plan not in cache:
            cache[plan] = pol._score3(bases, plan)
        return cache[plan]

    plan = (p1, p2, p2)
    for _ in range(3):
        before = plan
        for pos in (2, 1, 0):
            cands = [plan[:pos] + (float(q),) + plan[pos + 1:] for q in grid]
            plan = max(cands + [plan], key=score)
        if plan == before:
            break
    for d in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0):
        q = (float(np.clip(plan[0] + d, lo, hi)),) + plan[1:]
        plan = max([plan, q], key=score)
    return plan, score(plan)


def run_day(preset: str, night: int, day: int, path: list[float]) -> dict:
    from revpar.market.config import get_preset
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    from revpar.market.planning import SAA3p, branch_fair

    t0 = time.perf_counter()
    cfg = get_preset(preset, information_regime="lagged")
    cfg = replace(cfg, market=replace(cfg.market, crn=True))
    env = CompetitiveHotelMarketEnv(cfg)
    obs, inf = env.reset(seed=night)
    pol = SAA3p(cfg, "fair")
    pol.night = night
    pol.reset(obs, inf)
    k = 0
    while True:                                   # the planner's act(), without its search, along the logged path
        pol._observe(env)
        pol.prev = env.t
        pol.prev_prices = pol.seen if pol.seen is not None else list(env.last_prices)
        pol.seen = list(env.last_prices)
        if env.t == day:
            break
        pol.levels(env, pol.S)                    # the draw its decide() made that day (same filter stream)
        obs, _, _, _, inf = env.step(_price_to_action(env, path[k]))
        k += 1
    base = night * 1000 + env.t * 37
    lv50 = pol.levels(env, N)
    plan, val = solve3(pol, env, [base + s for s in range(N)], lv50)
    plan20, _ = solve3(pol, env, [base + s for s in range(20)], lv50[:20])
    lv100 = lv50 + pol.levels(env, 50)
    plan100, _ = solve3(pol, env, [base + s for s in range(100)], lv100)
    reps = []
    for r in range(M):
        seeds = [base + 100_000 * (r + 1) + s for s in range(N)]
        reps.append(solve3(pol, env, seeds, pol.levels(env, N))[1])
    seeds = [base + 5_000_000 + s for s in range(N_EVAL)]
    evals = [pol._score3([branch_fair(env, sd, lv, pol.model, pol.prev_prices)], plan)
             for sd, lv in zip(seeds, pol.levels(env, N_EVAL))]
    ub, ub_se = float(np.mean(reps)), float(np.std(reps, ddof=1) / np.sqrt(M))
    lb, lb_se = float(np.mean(evals)), float(np.std(evals, ddof=1) / np.sqrt(N_EVAL))
    return {"preset": preset, "night": night, "day": day, "logged_price": path[k], "p1_20": plan20[0],
            "p1_50": plan[0], "p1_100": plan100[0], "plan": json.dumps(plan), "val50": val, "ub": ub, "ub_se": ub_se,
            "lb": lb, "lb_se": lb_se, "reps": json.dumps([round(x, 2) for x in reps]),
            "seconds": round(time.perf_counter() - t0, 1)}


def report() -> int:
    parts = sorted(OUT.glob("*/parts/*.csv"))
    if not parts:
        print("no results")
        return 1
    d = pd.concat(pd.read_csv(f) for f in parts).drop_duplicates(["preset", "night", "day"])
    d["gap"] = (d.ub - d.lb) / d.lb
    d["gap_lo"] = (d.ub - d.lb - 1.96 * np.hypot(d.ub_se, d.lb_se)) / d.lb
    d["gap_hi"] = (d.ub - d.lb + 1.96 * np.hypot(d.ub_se, d.lb_se)) / d.lb
    rows = []
    for p, g in d.groupby("preset"):
        rows.append({"preset": p, "days": len(g), "replay_matches": float((g.p1_50 == g.logged_price).mean()),
                     "gap_mean": g.gap.mean(), "gap_median": g.gap.median(), "gap_p90": g.gap.quantile(0.9),
                     "gap_hi_mean": g.gap_hi.mean(), "share_gap_hi_below_1pct": float((g.gap_hi < 0.01).mean()),
                     "p1_changes_20_50": float((g.p1_20 != g.p1_50).mean()),
                     "p1_changes_50_100": float((g.p1_100 != g.p1_50).mean()),
                     "abs_change_50_100": float((g.p1_100 - g.p1_50).abs().mean())})
    r = pd.DataFrame(rows)
    d.to_csv(OUT / "days.csv", index=False)
    r.to_csv(OUT / "summary.csv", index=False)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    paths = logged_paths(a.preset)
    days = sampled_days(a.preset)[a.chunk::a.chunks]
    f = OUT / a.preset / "parts" / f"c{a.chunk}.csv"
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        done = set(zip(old.night, old.day))
    f.parent.mkdir(parents=True, exist_ok=True)
    for night, day in days:
        if (night, day) in done:
            continue
        if night not in paths:
            print(f"night {night}: no SAA50-3p path yet, skipped", flush=True)
            continue
        r = run_day(a.preset, night, day, paths[night])
        pd.DataFrame([r]).to_csv(f, mode="a", header=not f.exists(), index=False)
        print(f"{a.preset} night {night} day {day}: logged {r['logged_price']} replay {r['p1_50']}; "
              f"gap {(r['ub'] - r['lb']) / r['lb']:+.2%}; {r['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
