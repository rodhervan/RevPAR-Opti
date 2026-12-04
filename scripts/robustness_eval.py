"""Robustness of the existing policies, evaluation only (pre-registration §18).

No policy is trained. Every block replays existing checkpoints and planners on fixed-customer nights:
  limit   18.1  daily price-change limit (±20%, ±10% from the policy's own price the day before;
                the first day free). Agents, fair DLP and the rules closed loop (each price clipped
                before it is posted); fair SAA and the clairvoyant open loop (their recorded paths
                replayed with the clip). Paths are kept for the constrained oracle.
  oracle  18.1  constrained clairvoyant search at ±20% (nights 70000-70049), seeded with the limited
                paths of the limit block, so run it after that block.
  level   18.2  night demand level fixed at m = 0.5, 1.6, 2.0, or a late surge (base draw, level
                doubled from 10 days before arrival). "base" runs only the fixed-price grid, which
                gives the hindsight best fixed price of the base market.
  missp   18.3  agents of one market evaluated in its X2 counterpart (--source) and the X2 market's
                own agents and fixed-price grid, on the same nights.
  trees   18.4  depth-3 trees fitted on the agents' decisions on validation nights 90000-90199 and
                scored as policies on the test nights. With --depths (pre-registration §20, exploratory)
                trees of each listed depth are fitted on the same decisions and written to trees_depth/.
                With --tree-features full (§23) the trees read the whole observation vector (each rival's
                price, own sales by day, ...) instead of the four summary variables; written to trees_full/.
  level_ext §22 the level block at m = 0.35 and 2.8 (outside the §22 wide training range [0.5, 2.0]):
                agents, rules, fixed-price grid and fair DLP, as 18.2.
  mech    18.5  lagged agent with an altered observation: (a) the informed rival's slot (the same
                slot in R0) replaced by the median of the other rivals; (b) all rival prices frozen
                at their first-day values.
Policies: §14 lagged PPO (checkpoints_hpc30) and §16.1 tuned PPO (checkpoints_algos/ppo), 30 seeds,
best checkpoints; fair DLP (§17.1); the fixed-price grid (19 prices; the best is chosen with
hindsight per scenario at analysis time, which favours the rule); pace rule; NYC path. Planners get
the base market's configuration, so their demand prior and rival model stay those of training.

Output: HPC/results/robustness/<block>/<preset>.csv (policy, seed, scenario, seed_id, profit, path);
        trees also write HPC/results/robustness/trees/<preset>_trees.json.
Idempotent: finished (policy, seed, scenario, night) rows are skipped.
Usage : python scripts/robustness_eval.py --block limit --preset v2_medium_R1_kall --workers 4
        python scripts/robustness_eval.py --block missp --preset v2_medium_R1_x2 --source v2_medium_R1_kall
        [--nights N] (first N nights, for tests)
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crn_eval import agent_runs  # noqa: E402

RES = REPO / "HPC" / "results"
OUT = Path(os.environ.get("REVPAR_ROBUST_OUT", RES / "robustness"))
TEST = [70_000 + i for i in range(200)]
VALID = [90_000 + i for i in range(200)]
_CK = Path(os.environ.get("REVPAR_ROBUST_CKPT", REPO))      # tests: a folder with a few fetched runs
CKPT = {"PPO": _CK / "checkpoints_hpc30", "PPO-tuned": _CK / "checkpoints_algos" / "ppo"}
LIMITS = {"lim20": 0.20, "lim10": 0.10}
LEVELS = {"m0.5": 0.5, "m1.6": 1.6, "m2.0": 2.0, "surge": None}
EXTRA_LEVELS = {"m0.35": 0.35, "m2.8": 2.8}     # §22 amendment: outside the wide training range
SURGE_DAYS = 10
DLP = "DLP (justo)"
CHUNK = 20                      # nights per planner task


# ---------------------------------------------------------------- markets and policies

def market(preset: str, m: float | None = None, regime: str = "lagged"):
    from revpar.market.config import get_preset  # noqa: PLC0415
    cfg = get_preset(preset, information_regime=regime)
    if m is not None:
        cfg = replace(cfg, demand=replace(cfg.demand, episode_multiplier=("constant", float(m))))
    return replace(cfg, market=replace(cfg.market, crn=True))


def grid(preset: str) -> list[float]:
    mk = market(preset).market
    return [float(p) for p in np.linspace(mk.price_min, mk.price_max, 19)]


@functools.lru_cache(maxsize=None)
def rules(preset: str) -> dict:
    """Pace rule and NYC path as in the §15 bracket (parameters from search seeds, base market)."""
    from revpar.market.benchmark import bracket_policies  # noqa: PLC0415
    from revpar.market.config import get_preset  # noqa: PLC0415
    pols, _label, _ = bracket_policies(get_preset(preset, information_regime="blind"))
    return {"Pace rule": pols["Pace rule"], "Empirical replay": pols["Empirical replay"]}


PATHS = REPO / "data" / "robustness"      # recorded paths, packed by --pack-paths (synced to Hypatia)


def pack_paths() -> int:
    """Write the recorded fair-SAA and clairvoyant paths of the 6 markets to data/robustness/."""
    PATHS.mkdir(parents=True, exist_ok=True)
    for p in ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
              "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]:
        rows = [{"policy": w, "seed_id": n, "path": json.dumps(x)}
                for w in ["SAA (justo)", "Oráculo"] for n, x in sorted(recorded(p, w, packed=False).items())]
        assert len(rows) == 2 * len(TEST), (p, len(rows))
        pd.DataFrame(rows).to_csv(PATHS / f"{p}_paths.csv", index=False)
    return 0


@functools.lru_cache(maxsize=None)
def recorded(preset: str, which: str, packed: bool = True) -> dict:
    """Recorded paths per night: fair SAA (§17.1) or the clairvoyant (§15)."""
    if packed:
        d = pd.read_csv(PATHS / f"{preset}_paths.csv")
        d = d[d.policy == which]
    elif which == "SAA (justo)":
        d = pd.read_csv(RES / "crn_planning" / preset / "policies.csv", usecols=["policy", "seed_id", "path"])
        d = d[d.policy == which]
    else:
        d = pd.read_csv(RES / "crn" / preset / "oracle.csv", usecols=["seed_id", "path"])
    return {int(n): json.loads(p) for n, p in zip(d.seed_id, d.path)}


class Replay:
    """Open loop: post a recorded path (the clip, if any, is applied by `play`)."""

    def __init__(self, path):
        self.path = path

    def reset(self, obs, info):
        self.k = 0

    def act(self, env, obs, info) -> float:
        p = self.path[min(self.k, len(self.path) - 1)]
        self.k += 1
        return float(p)


def make_policy(preset: str, policy: str, seed: int, src: str | None = None):
    """A fresh policy object. src: market whose agents are used (18.3), default the preset."""
    if policy in CKPT:
        from revpar.market.benchmark import MarketRLPolicy  # noqa: PLC0415
        runs = {s: d for r, s, d in agent_runs(CKPT[policy], src or preset) if r == "lagged"}
        return MarketRLPolicy(str(runs[seed] / "best"))
    if policy == DLP:
        from revpar.market.planning import POLICIES  # noqa: PLC0415
        return POLICIES["dlp"](market(preset), "fair")    # base market: training-range prior, §17.1 rival model
    if policy.startswith("Fixed $"):
        from revpar.market.oracle import FixedPricePolicy  # noqa: PLC0415
        return FixedPricePolicy(float(policy[7:]))
    if policy in ("Pace rule", "Empirical replay"):
        return rules(preset)[policy]
    raise ValueError(policy)


def seeds_of(policy: str, preset: str) -> list[int]:
    return sorted(s for r, s, _d in agent_runs(CKPT[policy], preset) if r == "lagged")


# ---------------------------------------------------------------- one night

def play(cfg, pol, night: int, limit: float | None = None, surge: bool = False, obs_fn=None):
    """Learner profit and posted path of `pol` on one fixed-customer night."""
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from revpar.market.oracle import _price_to_action  # noqa: PLC0415
    env = CompetitiveHotelMarketEnv(cfg)
    obs, info = env.reset(seed=night)
    if hasattr(pol, "night"):
        pol.night = night                       # planners seed their simulated futures with it
    state: dict = {}
    pol.reset(obs_fn(env, obs, state) if obs_fn else obs, info)
    lo, hi = env.mkt.price_min, env.mkt.price_max
    prev, total, path, done, surged = None, 0.0, [], False, False
    while not done:
        if surge and not surged and env.t <= SURGE_DAYS:
            env.episode_multiplier *= 2.0
            env.current_level = max(0.05, env.episode_multiplier * float(np.exp(env._level_x)))
            surged = True
        p = min(max(float(pol.act(env, obs_fn(env, obs, state) if obs_fn else obs, info)), lo), hi)
        if limit is not None and prev is not None:
            p = min(max(p, prev * (1 - limit)), prev * (1 + limit))
        prev = p
        path.append(round(p, 4))
        obs, _, term, trunc, info = env.step(_price_to_action(env, p))
        total += info["learner_profit"]
        done = term or trunc
    return total, path


def informed_slot_to_median(env, obs, state):
    """18.5 (a): the first rival slot (the informed RMS in R1) shows the median of the other rivals."""
    o = np.array(obs, dtype=np.float32)
    c0 = 3 + env.window
    comp = o[c0:c0 + env.n - 1]
    comp[0] = np.median(comp[1:])
    o[-1] = np.median(comp)
    return o


def rivals_frozen(env, obs, state):
    """18.5 (b): every rival price (and their median) stays at its first-day value."""
    o = np.array(obs, dtype=np.float32)
    c0 = 3 + env.window
    if "comp" not in state:
        state["comp"] = o[c0:c0 + env.n - 1].copy(), o[-1]
    o[c0:c0 + env.n - 1], o[-1] = state["comp"]
    return o


OBS_FN = {"slot_median": informed_slot_to_median, "frozen": rivals_frozen}


# ---------------------------------------------------------------- tasks

def run_task(block: str, preset: str, policy: str, seed: int, scenario: str, nights: list[int],
             src: str | None = None) -> list[dict]:
    keep_path = block == "limit"
    if policy in ("SAA (justo)", "Oráculo"):
        paths = recorded(preset, policy)
    else:
        pol = make_policy(preset, policy, seed, src)
    m = {**LEVELS, **EXTRA_LEVELS}.get(scenario) if block in ("level", "level_ext") else None
    cfg = market(preset, m)
    rows = []
    for n in nights:
        if policy in ("SAA (justo)", "Oráculo"):
            pol = Replay(paths[n])
        prof, path = play(cfg, pol, n, limit=LIMITS.get(scenario) if block == "limit" else None,
                          surge=block == "level" and scenario == "surge",
                          obs_fn=OBS_FN.get(scenario) if block == "mech" else None)
        rows.append({"policy": policy, "seed": seed, "scenario": scenario, "seed_id": n, "profit": prof,
                     "path": json.dumps(path) if keep_path else ""})
    return rows


def tasks_for(block: str, preset: str, nights: list[int], source: str | None) -> list[tuple]:
    """(policy, seed, scenario, nights, src) units of work."""
    out = []
    agents = [(a, s) for a in CKPT for s in seeds_of(a, source if block == "missp" else preset)]
    rules_ = ["Pace rule", "Empirical replay"]
    fixed = [f"Fixed ${p:.0f}" for p in grid(preset)]
    chunks = [nights[i:i + CHUNK] for i in range(0, len(nights), CHUNK)]
    if block == "limit":
        for sc in LIMITS:
            out += [(a, s, sc, nights, None) for a, s in agents]
            out += [(r, 0, sc, nights, None) for r in rules_ + ["SAA (justo)", "Oráculo"]]
            out += [(DLP, 0, sc, c, None) for c in chunks]
    elif block == "level":
        out += [(f, 0, "base", nights, None) for f in fixed]
        for sc in LEVELS:
            out += [(a, s, sc, nights, None) for a, s in agents]
            out += [(r, 0, sc, nights, None) for r in rules_ + fixed]
            out += [(DLP, 0, sc, c, None) for c in chunks]
    elif block == "level_ext":
        for sc in EXTRA_LEVELS:
            out += [(a, s, sc, nights, None) for a, s in agents]
            out += [(r, 0, sc, nights, None) for r in rules_ + fixed]
            out += [(DLP, 0, sc, c, None) for c in chunks]
    elif block == "missp":
        out += [(a, s, "cross", nights, source) for a, s in agents if a == "PPO"]
        out += [(a, s, "own", nights, None) for a in ["PPO"] for s in seeds_of(a, preset)]
        out += [(f, 0, "own", nights, None) for f in fixed]
    elif block == "mech":
        for sc in OBS_FN:
            out += [(a, s, sc, nights, None) for a, s in agents if a == "PPO"]
    return out


def run_block(block: str, preset: str, workers: int, nights: list[int], source: str | None) -> int:
    f = OUT / block / f"{preset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if f.exists():
        d = pd.read_csv(f, usecols=["policy", "seed", "scenario", "seed_id"])
        done = set(zip(d.policy, d.seed, d.scenario, d.seed_id))
    todo = []
    for pol, seed, sc, ns, src in tasks_for(block, preset, nights, source):
        left = [n for n in ns if (pol, seed, sc, n) not in done]
        if left:
            todo.append((block, preset, pol, seed, sc, left, src))
    print(f"{block} {preset}: {len(todo)} task(s) with {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_task, *t) for t in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            rows = fut.result()
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} [{rows[0]['policy']} {rows[0]['scenario']}]", flush=True)
    return 0


# ---------------------------------------------------------------- 18.1 constrained clairvoyant

def plan_limited(preset: str, night: int, limit: float, init_paths: list[list[float]],
                 beams: tuple[int, ...] = (8, 16), max_sweeps: int = 10) -> dict:
    """Clairvoyant search (revpar.market.clairvoyant) restricted to paths whose daily change is within
    ±limit. Beam search proposes only feasible prices; seed paths are projected (clipped day by day);
    coordinate descent keeps only feasible changes."""
    import copy  # noqa: PLC0415

    from revpar.market.clairvoyant import COARSE_STEP, FINE_OFFSETS, Night, _action  # noqa: PLC0415
    nt = Night(market(preset), night)
    g = np.arange(nt.pmin, nt.pmax + 1e-9, COARSE_STEP)

    def ok(a, b):
        return b * (1 - limit) - 1e-9 <= a <= b * (1 + limit) + 1e-9

    def project(path):
        out = [nt.clip(path[0])]
        for p in path[1:]:
            out.append(min(max(nt.clip(p), out[-1] * (1 - limit)), out[-1] * (1 + limit)))
        return out

    def beam_search(beam):
        nodes = [(0.0, copy.deepcopy(nt.env0), [], False)]
        for _t in range(nt.T):
            cand = []
            for prof, env, path, done in nodes:
                if done:
                    cand.append((prof, prof, env, path, True))
                    continue
                opts = set(g.tolist()) if not path else (
                    {float(q) for q in g if ok(q, path[-1])} | {nt.clip(path[-1] * (1 - limit)), nt.clip(path[-1] * (1 + limit))})
                for p in sorted(opts):
                    e = copy.deepcopy(env)
                    _, _, term, trunc, info = e.step(_action(e, p))
                    pr, d = prof + info["learner_profit"], term or trunc
                    val = pr if d else pr + nt.run_from(e, [p] * nt.T, nt.T - e.t)
                    cand.append((val, pr, e, path + [p], d))
            cand.sort(key=lambda c: -c[0])
            nodes = [(pr, e, path, d) for _v, pr, e, path, d in cand[:beam]]
            if all(d for *_x, d in nodes):
                break
        prof, _e, path, _d = max(nodes, key=lambda n: n[0])
        return prof, project(nt.pad(path))

    def descent(path, best):
        path = project(nt.pad(path))
        for _sweep in range(max_sweeps):
            improved, t, snaps = False, 0, nt.snapshots(path)
            while t < len(snaps):
                env, acc = snaps[t]
                cands = {nt.clip(path[t] + o) for o in FINE_OFFSETS} | {float(q) for q in g}
                cands.discard(path[t])
                for q in sorted(cands):
                    if (t > 0 and not ok(q, path[t - 1])) or (t + 1 < len(path) and not ok(path[t + 1], q)):
                        continue
                    trial = path[:t] + [q] + path[t + 1:]
                    val = acc + nt.run_from(env, trial, t)
                    if val > best + 1e-6:
                        best, path, improved = val, trial, True
                if improved:
                    snaps = nt.snapshots(path)
                t += 1
            if not improved:
                break
        return best, path

    starts = {f"beam{b}": beam_search(b) for b in beams}
    if init_paths:
        vals = [(nt.run(project(nt.pad(p))), project(nt.pad(p))) for p in init_paths]
        starts["seed"] = max(vals, key=lambda x: x[0])
    done = {k: descent(p, v) for k, (v, p) in starts.items()}
    k = max(done, key=lambda k: done[k][0])
    return {"policy": "Oráculo limitado", "seed": 0, "scenario": "lim20", "seed_id": night,
            "profit": done[k][0], "path": json.dumps([round(p, 4) for p in done[k][1]]),
            "starts": json.dumps({a: round(v, 2) for a, (v, _p) in done.items()})}


def run_oracle(preset: str, workers: int, nights: list[int]) -> int:
    f = OUT / "oracle" / f"{preset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(f).seed_id) if f.exists() else set()
    lim = pd.read_csv(OUT / "limit" / f"{preset}.csv")
    lim = lim[lim.scenario == "lim20"]
    todo = [n for n in nights if n not in done]
    print(f"oracle {preset}: {len(todo)} night(s) with {workers} worker(s)", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(plan_limited, preset, n, LIMITS["lim20"],
                          [json.loads(p) for p in lim[lim.seed_id == n].path]) for n in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            pd.DataFrame([fut.result()]).to_csv(f, mode="a", header=not f.exists(), index=False)
            print(f"  {k}/{len(futs)}", flush=True)
    return 0


# ---------------------------------------------------------------- 18.4 trees out of sample

def tree_x(env, obs) -> list[float]:
    """The four variables of scripts/policy_rules.py, computed as TreePolicy does."""
    lo, hi = env.mkt.price_min, env.mkt.price_max
    o = np.asarray(obs)
    return [env.t, o[1] * 100, o[3:3 + env.window].sum() * 100, lo + o[-1] * (hi - lo)]


class ObsTreePolicy:
    """A tree that reads the raw observation vector (§23)."""

    def __init__(self, tree):
        self.tree = tree

    def reset(self, obs, info):
        pass

    def act(self, env, obs, info) -> float:
        return float(self.tree.predict(np.asarray(obs, dtype=float)[None, :])[0])


def obs_names(env) -> list[str]:
    li = env.learner_idx
    return (["dias/T", "libres", "precio_propio"] + [f"ventas_d{k + 1}" for k in range(env.window)]
            + [f"rival_{env.names[j]}" for j in range(env.n) if j != li] + ["mediana_rivales"])


def decisions(preset: str, policy: str, seed: int, nights: list[int], full: bool = False) -> list[list[float]]:
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from revpar.market.oracle import _price_to_action  # noqa: PLC0415
    pol, cfg, rows = make_policy(preset, policy, seed), market(preset), []
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=n)
        pol.reset(obs, info)
        done = False
        while not done:
            p = min(max(float(pol.act(env, obs, info)), env.mkt.price_min), env.mkt.price_max)
            rows.append((list(map(float, obs)) if full else tree_x(env, obs)) + [p])
            obs, _, term, trunc, info = env.step(_price_to_action(env, p))
            done = term or trunc
    return rows


def _tree_profit(preset: str, tree, night: int, full: bool = False) -> float:
    from policy_report import TreePolicy  # noqa: PLC0415
    return play(market(preset), ObsTreePolicy(tree) if full else TreePolicy(tree), night)[0]


def run_trees(preset: str, workers: int, valid: list[int], test: list[int], depths: list[int] | None = None,
              full: bool = False) -> int:
    """18.4 (depth 3, trees/) or, with depths, the §20 depth sweep (trees_depth/). The agent's
    validation decisions are computed once per agent and every depth is fitted on them; the
    leaf rule is the same at every depth."""
    from sklearn.tree import DecisionTreeRegressor, export_text  # noqa: PLC0415

    sub = "trees_full" if full else "trees_depth" if depths else "trees"
    depths = depths or [3]
    label = (lambda d, a: f"Árbol d{d} {a}") if sub != "trees" else (lambda d, a: f"Árbol {a}")
    if full:
        from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
        names = obs_names(CompetitiveHotelMarketEnv(market(preset)))
    else:
        names = ["dias", "libres", "ventas3", "rival"]
    f = OUT / sub / f"{preset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    have = set(pd.read_csv(f).policy) if f.exists() else set()
    info = {}
    for agent in CKPT:
        todo = [d for d in depths if label(d, agent) not in have]
        if not todo:
            continue
        with ProcessPoolExecutor(max_workers=workers) as ex:
            A = np.array([r for rows in ex.map(decisions, *zip(*[(preset, agent, s, valid, full)
                                                                  for s in seeds_of(agent, preset)]))
                          for r in rows])
        X, y = A[:, :-1], A[:, -1]
        for d in todo:
            name = label(d, agent)
            tree = DecisionTreeRegressor(max_depth=d, min_samples_leaf=max(200, len(y) // 200), random_state=0).fit(X, y)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                profits = list(ex.map(functools.partial(_tree_profit, preset, tree, full=full), test))
            rows = [{"policy": name, "seed": 0, "scenario": "test", "seed_id": n, "profit": p, "path": ""}
                    for n, p in zip(test, profits)]
            pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
            key = agent if sub == "trees" else f"d{d} {agent}"
            info[key] = {"decisions": int(len(y)), "depth": d, "leaves": int(tree.get_n_leaves()),
                         "r2_valid": float(tree.score(X, y)),
                         "rules": export_text(tree, feature_names=names, decimals=3 if full else 0),
                         "importance": dict(zip(names, map(float, tree.feature_importances_)))}
            print(f"{sub} {preset} {name}: {len(y)} decisions, {tree.get_n_leaves()} leaves, "
                  f"R2 {info[key]['r2_valid']:.2f}, test profit {np.mean(profits):,.0f}", flush=True)
    j = OUT / sub / f"{preset}_trees.json"
    old = json.loads(j.read_text(encoding="utf-8")) if j.exists() else {}
    j.write_text(json.dumps({**old, **info}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", choices=["limit", "oracle", "level", "level_ext", "missp", "trees", "mech"])
    ap.add_argument("--preset")
    ap.add_argument("--pack-paths", action="store_true", help="write data/robustness/<preset>_paths.csv (workstation)")
    ap.add_argument("--source", help="missp: the market whose agents are evaluated in --preset")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--nights", type=int, help="only the first N nights (tests)")
    ap.add_argument("--depths", help="trees: comma list of depths for the §20 sweep (writes trees_depth/)")
    ap.add_argument("--tree-features", choices=["summary", "full"], default="summary",
                    help="trees: full = the raw observation vector (§23, writes trees_full/)")
    args = ap.parse_args()
    if args.pack_paths:
        return pack_paths()
    if not (args.block and args.preset):
        ap.error("--block and --preset are required")
    test = TEST[: args.nights] if args.nights else TEST
    if args.block == "oracle":
        return run_oracle(args.preset, args.workers, test[:50])
    if args.block == "trees":
        return run_trees(args.preset, args.workers, VALID[: args.nights] if args.nights else VALID, test,
                         [int(d) for d in args.depths.split(",")] if args.depths else None,
                         full=args.tree_features == "full")
    if args.block == "missp" and not args.source:
        ap.error("--block missp needs --source")
    return run_block(args.block, args.preset, args.workers, test, args.source)


if __name__ == "__main__":
    sys.exit(main())
