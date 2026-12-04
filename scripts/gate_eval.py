"""Operating-envelope gate (pre-registration §24, exploratory; the advisor's comment C21).

The lagged §14 PPO agent prices the night until the hotel's bookings on hand leave the range the agent
saw in its base market on that day; from then on fair DLP (§17.1) prices the rest of the night (the
switch is final). The range per day to arrival t is the 1st-99th percentile of the agent's own bookings
on hand at t over the validation nights 90000-90199, pooled over its 30 seeds. DLP's demand filter is
updated every day from the start of the night (cheap), so it has the night's history when it takes over;
only its pricing step runs after the switch.

Evaluated in fixed-customer mode on the test nights 70000-70199, seeds 0-9, in the base market and the
level scenarios m0.35 / m0.5 / m2.0 / m2.8 / surge. The agent alone, fair DLP and the fixed-price grid on
the same nights come from the §18.2 level block and the level_ext block (robustness_eval.py).

Output: HPC/results/robustness/gate/<preset>.csv (policy, seed, scenario, seed_id, profit, switch_day)
        HPC/results/robustness/gate/<preset>_band.json (per-day range)
Usage : python scripts/gate_eval.py --preset v2_medium_R1_kall --workers 4 [--nights N] [--seeds 0-9]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robustness_eval import (DLP, EXTRA_LEVELS, LEVELS, OUT, TEST, VALID, make_policy, market,  # noqa: E402
                             play, seeds_of)

SCENARIOS = ["base", "m0.35", "m0.5", "m2.0", "m2.8", "surge"]
LV = {**LEVELS, **EXTRA_LEVELS}
Q = (1.0, 99.0)


def _sold(env) -> int:
    li = env.learner_idx
    return int(env.hotels[li].capacity - env.capacities[li])


class _Recorder:
    """Wraps the agent and records bookings on hand at each decision (for the band)."""

    def __init__(self, pol):
        self.pol, self.rows = pol, []

    def reset(self, obs, info):
        self.pol.reset(obs, info)

    def act(self, env, obs, info):
        self.rows.append((int(env.t), _sold(env)))
        return self.pol.act(env, obs, info)


def _band_task(args):
    preset, seed, nights = args
    rec = _Recorder(make_policy(preset, "PPO", seed))
    cfg = market(preset)
    for n in nights:
        play(cfg, rec, n)
    return rec.rows


def band(preset: str, workers: int, valid: list[int]) -> dict[int, tuple[float, float]]:
    f = OUT / "gate" / f"{preset}_band.json"
    if f.exists():
        return {int(k): tuple(v) for k, v in json.loads(f.read_text()).items()}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = [r for rs in ex.map(_band_task, [(preset, s, valid) for s in seeds_of("PPO", preset)]) for r in rs]
    d = pd.DataFrame(rows, columns=["t", "sold"])
    b = {int(t): (float(np.percentile(g.sold, Q[0])), float(np.percentile(g.sold, Q[1]))) for t, g in d.groupby("t")}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(b, indent=1))
    return b


class Gated:
    def __init__(self, agent, planner, rng: dict[int, tuple[float, float]]):
        self.agent, self.planner, self.rng = agent, planner, rng
        self.night = 0

    def reset(self, obs, info):
        self.agent.reset(obs, info)
        self.planner.night = self.night
        self.planner.reset(obs, info)
        self.switch = None

    def act(self, env, obs, info) -> float:
        pl = self.planner                      # keep DLP's filter and rate-shopper history current
        pl._observe(env)
        pl.prev = env.t
        pl.prev_prices = pl.seen if pl.seen is not None else list(env.last_prices)
        pl.seen = list(env.last_prices)
        if self.switch is None:
            lo, hi = self.rng.get(int(env.t), (-np.inf, np.inf))
            if not lo <= _sold(env) <= hi:
                self.switch = int(env.t)
        if self.switch is not None:
            return float(np.clip(pl.decide(env), env.mkt.price_min, env.mkt.price_max))
        return self.agent.act(env, obs, info)


def _gate_task(args):
    preset, seed, scen, nights, rng = args
    g = Gated(make_policy(preset, "PPO", seed), make_policy(preset, DLP, 0), rng)
    cfg = market(preset, None if scen in ("base", "surge") else LV[scen])
    out = []
    for n in nights:
        prof, _p = play(cfg, g, n, surge=scen == "surge")
        out.append({"policy": "PPO+gate", "seed": seed, "scenario": scen, "seed_id": n, "profit": prof,
                    "switch_day": g.switch if g.switch is not None else -1})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--nights", type=int, help="only the first N nights (tests)")
    ap.add_argument("--seeds", default="0-9")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    test = TEST[: a.nights] if a.nights else TEST
    valid = VALID[: a.nights] if a.nights else VALID
    rng = band(a.preset, a.workers, valid)
    f = OUT / "gate" / f"{a.preset}.csv"
    have = set(map(tuple, pd.read_csv(f)[["seed", "scenario"]].astype(str).values)) if f.exists() else set()
    seeds = [s for s in seeds_of("PPO", a.preset) if lo <= s <= hi]
    tasks = [(a.preset, s, sc, test, rng) for sc in SCENARIOS for s in seeds if (str(s), sc) not in have]
    print(f"gate {a.preset}: {len(tasks)} tasks", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, rows in enumerate(ex.map(_gate_task, tasks), 1):
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(f"  {k}/{len(tasks)} {rows[0]['scenario']} seed {rows[0]['seed']}: switched on "
                  f"{np.mean([r['switch_day'] >= 0 for r in rows]):.0%} of nights", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
