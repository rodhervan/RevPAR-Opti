"""Clairvoyant planner: the best price path for one night with perfect knowledge of it
(pre-registration §15).

The night is simulated in fixed-customer mode (MarketConfig.crn): every customer's arrival,
willingness to pay and choice noise, the demand path and the rivals' random shocks are
fixed in advance and do not depend on the prices posted. The rivals still react to the
learner through their rules (matcher, pace), which the planner simulates exactly by
copying the environment. The planner therefore knows everything a perfect forecast could
know, and searches the learner's 30 prices directly:

  1. beam searches over a $25 price grid (one per width in `beams`); each candidate is
     scored by its realised profit plus a rollout that finishes the night at its price;
  2. each beam result, and the best seed path given in `init_paths` (e.g. the price paths
     of the trained agents and rules on the same night), is improved by coordinate
     descent: each day's price is changed in turn (grid prices and moves of +-5 to 60),
     keeping a change only if the night's profit rises, until a sweep finds nothing;
  3. the best of these local optima is the planner's value. Different starts can end in
     different local optima (a wider beam is not always better), which is why several
     are run.

The result is the best path found, not a proven optimum: a lower bound on the true
clairvoyant value and, because seed paths are included, never below any policy it was
seeded with. It is the "perfect information" reference for the policies, not a policy
itself (it uses the future).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np

from .config import ExperimentConfig
from .env import CompetitiveHotelMarketEnv

COARSE_STEP = 25.0
FINE_OFFSETS = (-60.0, -40.0, -20.0, -10.0, -5.0, 5.0, 10.0, 20.0, 40.0, 60.0)


def crn_config(cfg: ExperimentConfig) -> ExperimentConfig:
    """Same market in fixed-customer mode. The regime is irrelevant: the planner sets prices directly."""
    return replace(cfg, market=replace(cfg.market, crn=True, information_regime="blind"))


def _action(env, price: float) -> np.ndarray:
    m = env.mkt
    a = 2.0 * (price - m.price_min) / (m.price_max - m.price_min) - 1.0
    return np.array([np.clip(a, -1.0, 1.0)], dtype=np.float32)


@dataclass
class PlanResult:
    profit: float
    path: list[float]
    beam_profit: float      # best beam search before descent
    seed_profit: float      # best of the seed paths before descent (nan if none)
    starts: dict            # start -> profit after descent (shows how far local optima differ)


class Night:
    """One night in fixed-customer mode, replayable from any intermediate state."""

    def __init__(self, cfg: ExperimentConfig, seed: int):
        self.env0 = CompetitiveHotelMarketEnv(crn_config(cfg))
        self.env0.reset(seed=seed)
        self.T = self.env0.mkt.horizon
        m = self.env0.mkt
        self.pmin, self.pmax = m.price_min, m.price_max

    def clip(self, p: float) -> float:
        return float(min(max(p, self.pmin), self.pmax))

    def pad(self, path: list[float]) -> list[float]:
        path = [self.clip(p) for p in path][: self.T]
        return path + [path[-1]] * (self.T - len(path)) if path else [self.pmin] * self.T

    def run_from(self, env, path: list[float], t0: int) -> float:
        """Learner profit from period t0 to the end, following `path`, on a copy of `env`."""
        e, total = copy.deepcopy(env), 0.0
        for t in range(t0, self.T):
            _, _, term, trunc, info = e.step(_action(e, path[t]))
            total += info["learner_profit"]
            if term or trunc:
                break
        return total

    def run(self, path: list[float]) -> float:
        return self.run_from(self.env0, self.pad(path), 0)

    def snapshots(self, path: list[float]):
        """States before each period along `path` and the profit accumulated before it."""
        e, acc, snaps = copy.deepcopy(self.env0), 0.0, []
        for t in range(self.T):
            snaps.append((copy.deepcopy(e), acc))
            _, _, term, trunc, info = e.step(_action(e, path[t]))
            acc += info["learner_profit"]
            if term or trunc:
                break
        return snaps


def beam_search(night: Night, beam: int, grid: np.ndarray) -> tuple[float, list[float]]:
    nodes = [(0.0, copy.deepcopy(night.env0), [], False)]
    for _t in range(night.T):
        cand = []
        for prof, env, path, done in nodes:
            if done:
                cand.append((prof, prof, env, path, True))
                continue
            for p in grid:
                e = copy.deepcopy(env)
                _, _, term, trunc, info = e.step(_action(e, float(p)))
                pr, d = prof + info["learner_profit"], term or trunc
                val = pr if d else pr + night.run_from(e, [float(p)] * night.T, night.T - e.t)
                cand.append((val, pr, e, path + [float(p)], d))
        cand.sort(key=lambda c: -c[0])
        nodes = [(pr, e, path, d) for _v, pr, e, path, d in cand[:beam]]
        if all(d for *_x, d in nodes):
            break
    prof, _e, path, _d = max(nodes, key=lambda n: n[0])
    return prof, night.pad(path)


def coordinate_descent(night: Night, path: list[float], best: float, grid: np.ndarray,
                       max_sweeps: int = 6) -> tuple[float, list[float], int]:
    path = night.pad(path)
    for sweep in range(1, max_sweeps + 1):
        improved = False
        t = 0
        snaps = night.snapshots(path)
        while t < len(snaps):
            env, acc = snaps[t]
            cands = {night.clip(path[t] + o) for o in FINE_OFFSETS} | {float(g) for g in grid}
            cands.discard(path[t])
            for q in sorted(cands):
                trial = path[:t] + [q] + path[t + 1:]
                val = acc + night.run_from(env, trial, t)
                if val > best + 1e-6:
                    best, path, improved = val, trial, True
            if improved:          # refresh the states after a change, continue from t + 1
                snaps = night.snapshots(path)
            t += 1
        if not improved:
            return best, path, sweep
    return best, path, max_sweeps


def plan(cfg: ExperimentConfig, seed: int, beams: tuple[int, ...] = (8, 16), max_sweeps: int = 10,
         init_paths: list[list[float]] | None = None) -> PlanResult:
    night = Night(cfg, seed)
    grid = np.arange(night.pmin, night.pmax + 1e-9, COARSE_STEP)
    starts: dict[str, tuple[float, list[float]]] = {}
    for b in beams:
        starts[f"beam{b}"] = beam_search(night, b, grid)
    beam_best = max(v for v, _ in starts.values())
    seed_best = float("nan")
    if init_paths:
        vals = [(night.run(p), night.pad(p)) for p in init_paths]
        seed_best, seed_path = max(vals, key=lambda x: x[0])
        starts["seed"] = (seed_best, seed_path)
    done = {k: coordinate_descent(night, path, v, grid, max_sweeps)[:2] for k, (v, path) in starts.items()}
    best_k = max(done, key=lambda k: done[k][0])
    return PlanResult(done[best_k][0], done[best_k][1], beam_best, seed_best,
                      {k: round(v, 2) for k, (v, _p) in done.items()})
