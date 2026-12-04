"""Evaluation for pre-registration §21 (training budget) and §22 (wider demand level), exploratory.

Fixed-customer mode throughout (as §15-§18), so every checkpoint and policy faces the same customers.

  budget  §21  every checkpoint of the 2.4M-step runs under checkpoints_budget/ (snap/it<NNN>, best_it150 =
               best training return within the first 1.2M steps, best = over the whole run), and the §14
               run of the same seed (checkpoints_hpc30 best and final), on validation nights 90000-90199
               and test nights 70000-70199, in the run's own regime (lagged or blind).
  wide    §22  the lagged agents trained in the wide market (checkpoints_wide/, best checkpoint), evaluated
               in the BASE market on the test nights: as trained-for (scenario "base", level U(0.7, 1.3)),
               in the §18.2 scenarios m0.5 / m1.6 / m2.0 / surge, and at m0.35 / m2.8 (outside the wide range;
               the other policies at those levels come from robustness_eval.py --block level_ext). Rows use the §18.2 level-block format, so
               they compare directly with HPC/results/robustness/level/<preset>.csv.

Output: HPC/results/budget/<preset>.csv  (regime, seed, ckpt, set, seed_id, profit)
        HPC/results/robustness/level_wide/<preset>.csv  (policy, seed, scenario, seed_id, profit, path)
Idempotent: finished (run, checkpoint, night set) groups are skipped.
Usage : python scripts/budget_wide_eval.py --block budget --preset v2_medium_R1_kall --workers 4
        python scripts/budget_wide_eval.py --block wide --preset v2_medium_R1_kall --workers 4 [--nights N]
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crn_eval import agent_runs  # noqa: E402
from robustness_eval import EXTRA_LEVELS, LEVELS, OUT, REPO, TEST, VALID, market, play  # noqa: E402

RES = REPO / "HPC" / "results"
_CK = Path(os.environ.get("REVPAR_ROBUST_CKPT", REPO))
BUDGET_ROOT = _CK / "checkpoints_budget"
WIDE_ROOT = _CK / "checkpoints_wide"
HPC30 = _CK / "checkpoints_hpc30"
BUDGET_OUT = Path(os.environ.get("REVPAR_BUDGET_OUT", RES / "budget"))


def _profits(preset: str, regime: str, ckpt: str, nights: list[int], m=None, surge=False) -> list[float]:
    from revpar.market.benchmark import MarketRLPolicy  # noqa: PLC0415
    pol, cfg = MarketRLPolicy(ckpt), market(preset, m, regime=regime)
    return [play(cfg, pol, n, surge=surge)[0] for n in nights]


def _budget_task(args):
    preset, regime, seed, name, path, nights = args
    sets = {"valid": nights[0], "test": nights[1]}
    return [{"regime": regime, "seed": seed, "ckpt": name, "set": k, "seed_id": n, "profit": p}
            for k, ns in sets.items() for n, p in zip(ns, _profits(preset, regime, str(path), ns))]


def run_budget(preset: str, workers: int, valid: list[int], test: list[int]) -> int:
    f = BUDGET_OUT / f"{preset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    have = set(map(tuple, pd.read_csv(f)[["regime", "seed", "ckpt"]].astype(str).values)) if f.exists() else set()
    old = {(r, s): d for r, s, d in agent_runs(HPC30, preset)}
    tasks = []
    for regime, seed, d in agent_runs(BUDGET_ROOT, preset, finished_only=True):
        cks = {p.name: p for p in sorted((d / "snap").glob("it*"))}
        cks.update({n: d / n for n in ("best_it150", "best", "final") if (d / n).exists()})
        if (regime, seed) in old:
            cks.update({f"hpc30_{n}": old[(regime, seed)] / n for n in ("best", "final")
                        if (old[(regime, seed)] / n).exists()})
        tasks += [(preset, regime, seed, n, p, (valid, test)) for n, p in cks.items()
                  if (regime, str(seed), n) not in have]
    print(f"budget {preset}: {len(tasks)} checkpoint evaluations", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, rows in enumerate(ex.map(_budget_task, tasks), 1):
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
            if k % 20 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    return 0


def _wide_task(args):
    preset, seed, path, scen, nights = args
    m = None if scen == "base" else {**LEVELS, **EXTRA_LEVELS}[scen]
    prof = _profits(preset, "lagged", str(path), nights, m=m, surge=(scen == "surge"))
    return [{"policy": "PPO-wide", "seed": seed, "scenario": scen, "seed_id": n, "profit": p, "path": ""}
            for n, p in zip(nights, prof)]


def run_wide(preset: str, workers: int, test: list[int]) -> int:
    f = OUT / "level_wide" / f"{preset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    have = set(map(tuple, pd.read_csv(f)[["seed", "scenario"]].astype(str).values)) if f.exists() else set()
    runs = [(s, d / "best") for r, s, d in agent_runs(WIDE_ROOT, f"{preset}_wide", finished_only=True) if r == "lagged"]
    tasks = [(preset, s, p, scen, test) for s, p in runs for scen in ["base", *LEVELS, *EXTRA_LEVELS]
             if (str(s), scen) not in have]
    print(f"wide {preset}: {len(runs)} agents, {len(tasks)} tasks", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, rows in enumerate(ex.map(_wide_task, tasks), 1):
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
            if k % 20 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", required=True, choices=["budget", "wide"])
    ap.add_argument("--preset", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--nights", type=int, help="only the first N nights of each set (tests)")
    a = ap.parse_args()
    test = TEST[: a.nights] if a.nights else TEST
    valid = VALID[: a.nights] if a.nights else VALID
    if a.block == "budget":
        return run_budget(a.preset, a.workers, valid, test)
    return run_wide(a.preset, a.workers, test)


if __name__ == "__main__":
    sys.exit(main())
