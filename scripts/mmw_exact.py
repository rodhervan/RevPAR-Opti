"""Exact upper estimate for the Mak-Morton-Wood gap of SAA50-3p (pre-registration §29, addition of 2026-11-29).

scripts/mmw_gap.py solves each replication by the planner's own coordinate search, so its upper estimate can fall
short of the sampled optimum. Here the same replications (same days, same futures, same filter draws) are solved by
enumeration of the whole plan class: today's price on the 5 USD grid (the 25 USD grid with the planner's refinement
of 5-15 USD reaches exactly those prices), the two later prices on the 25 USD grid, 91 x 19 x 19 = 32,851 plans.
The mean of the ten exact optima is then a statistical upper bound on the optimal value within the planner's model
and plan class, and the gap against the candidate plan's value on 500 fresh futures (already in
HPC/results/mmw/<preset>/parts) a valid estimate of its optimality gap.

Days: the first DAYS = 10 of the 30 fixed decision days of each market (sampled_days of mmw_gap.py, whose order is
random). One task = one day, its ten replications in parallel.
Output: HPC/results/mmw_exact/<preset>/d<k>.csv ; analysis with --report (HPC/results/mmw_exact/summary.csv).
Usage : python scripts/mmw_exact.py --preset v2_medium_R1_kall --index 0 [--workers 10]
        python scripts/mmw_exact.py --report
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mmw_gap import CELLS, M, N, logged_paths, sampled_days  # noqa: E402
from mmw_gap import OUT as MMW  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "HPC" / "results" / "mmw_exact"
DAYS = 10


def _step(e, price: float) -> tuple[float, bool]:
    a = np.array([2.0 * (price - e.mkt.price_min) / (e.mkt.price_max - e.mkt.price_min) - 1.0], dtype=np.float32)
    _, _, done, _, info = e.step(a)
    return info["learner_profit"], done


def exact_table(bases, g1: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Mean profit of every plan (p1 in g1, p2 and p3 in g) over the futures, as SAA3._score3 computes it, sharing
    the simulated prefix between plans."""
    tot = np.zeros((len(g1), len(g), len(g)))
    for b in bases:
        split = 1 + (b.t - 1 + 1) // 2
        for i, p1 in enumerate(g1):
            e1 = copy.deepcopy(b)
            r1, done = _step(e1, float(p1))
            if done:
                tot[i] += r1
                continue
            for j, p2 in enumerate(g):
                e2, r2, k, done = copy.deepcopy(e1), 0.0, 1, False
                while not done and k < split:
                    r, done = _step(e2, float(p2))
                    r2 += r
                    k += 1
                if done:
                    tot[i, j] += r1 + r2
                    continue
                for m, p3 in enumerate(g):
                    e3, r3, done = copy.deepcopy(e2), 0.0, False
                    while not done:
                        r, done = _step(e3, float(p3))
                        r3 += r
                    tot[i, j, m] += r1 + r2 + r3
    return tot / len(bases)


def state(preset: str, night: int, day: int, path: list[float]):
    """The planner and the market on the decision day, as scripts/mmw_gap.run_day builds them."""
    from revpar.market.config import get_preset
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    from revpar.market.planning import SAA3p

    cfg = get_preset(preset, information_regime="lagged")
    cfg = replace(cfg, market=replace(cfg.market, crn=True))
    env = CompetitiveHotelMarketEnv(cfg)
    obs, inf = env.reset(seed=night)
    pol = SAA3p(cfg, "fair")
    pol.night = night
    pol.reset(obs, inf)
    k = 0
    while True:
        pol._observe(env)
        pol.prev = env.t
        pol.prev_prices = pol.seen if pol.seen is not None else list(env.last_prices)
        pol.seen = list(env.last_prices)
        if env.t == day:
            break
        pol.levels(env, pol.S)
        obs, _, _, _, inf = env.step(_price_to_action(env, path[k]))
        k += 1
    return pol, env


def one_rep(args) -> dict:
    preset, night, day, path, rep, n = args
    from revpar.market.planning import branch_fair
    t0 = time.perf_counter()
    pol, env = state(preset, night, day, path)
    base = night * 1000 + env.t * 37
    pol.levels(env, N)                              # the draws mmw_gap made before its replications
    pol.levels(env, 50)
    for _ in range(rep + 1):
        lv = pol.levels(env, N)
    seeds = [base + 100_000 * (rep + 1) + s for s in range(N)]
    bases = [branch_fair(env, sd, v, pol.model, pol.prev_prices) for sd, v in zip(seeds[:n], lv[:n])]
    lo, hi = env.mkt.price_min, env.mkt.price_max
    assert pol.step == 25.0
    g1, g = np.arange(lo, hi + 1e-9, 5.0), np.arange(lo, hi + 1e-9, pol.step)
    tab = exact_table(bases, g1, g)
    i, j, m = np.unravel_index(int(tab.argmax()), tab.shape)
    return {"rep": rep, "exact": float(tab.max()), "plan": [float(g1[i]), float(g[j]), float(g[m])],
            "seconds": round(time.perf_counter() - t0, 1)}


def report() -> int:
    rows = []
    for c in CELLS:
        old = pd.concat([pd.read_csv(f) for f in sorted((MMW / c / "parts").glob("c*.csv"))]).set_index(["night", "day"])
        for f in sorted((OUT / c).glob("d*.csv")):
            e = pd.read_csv(f).iloc[0]
            o = old.loc[(e.night, e.day)]
            ex, cd = np.array(json.loads(e.reps_exact)), np.array(json.loads(o.reps))
            assert (ex >= cd - 0.02).all(), (c, f.name, ex - cd)          # an exact optimum is never below the search's
            ub, se = ex.mean(), ex.std(ddof=1) / np.sqrt(len(ex))
            rows.append({"preset": c, "night": e.night, "day": e.day, "ub_exact": ub, "ub_search": cd.mean(),
                         "lb": o.lb, "gap_exact": (ub - o.lb) / o.lb, "gap_search": (cd.mean() - o.lb) / o.lb,
                         "gap_exact_hi": (ub - o.lb + 1.645 * np.hypot(se, o.lb_se)) / o.lb,
                         "shortfall": (ub - cd.mean()) / o.lb, "search_optimal": float(np.mean(ex - cd < 0.02))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "days.csv", index=False)
    s = df.groupby("preset").agg(days=("day", "size"), gap_exact=("gap_exact", "mean"), gap_search=("gap_search", "mean"),
                                 gap_exact_p90=("gap_exact", lambda x: x.quantile(0.9)),
                                 gap_exact_hi=("gap_exact_hi", "mean"), shortfall=("shortfall", "mean"),
                                 search_optimal=("search_optimal", "mean")).reindex(CELLS)
    s.to_csv(OUT / "summary.csv")
    print((100 * s.drop(columns="days")).round(2).assign(days=s.days).to_string())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset")
    ap.add_argument("--index", type=int, default=0, help="position among the first DAYS sampled days")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--reps", type=int, default=M)
    ap.add_argument("--futures", type=int, default=N, help="fewer only for a timing test")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report()
    assert 0 <= a.index < DAYS
    night, day = sampled_days(a.preset)[a.index]
    out = OUT / a.preset / f"d{a.index}.csv"
    if out.exists() and a.futures == N and a.reps == M:
        print("exists", out)
        return 0
    path = logged_paths(a.preset)[night]
    tasks = [(a.preset, night, day, path, r, a.futures) for r in range(a.reps)]
    with ProcessPoolExecutor(min(a.workers, len(tasks))) as ex:
        res = sorted(ex.map(one_rep, tasks), key=lambda r: r["rep"])
    row = {"preset": a.preset, "night": night, "day": day, "reps_exact": json.dumps([round(r["exact"], 2) for r in res]),
           "plans": json.dumps([r["plan"] for r in res]), "seconds": max(r["seconds"] for r in res)}
    print(row)
    if a.futures == N and a.reps == M:
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
