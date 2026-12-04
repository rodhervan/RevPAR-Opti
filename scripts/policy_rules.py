"""Readable pricing rules for every RL agent (advisor, 2026-10-24).

For each agent and market, the recorded price paths on the 200 fixed-customer test nights are replayed
(exact), giving at every decision what the agent observed and the price it chose. A depth-3 decision
tree is fitted on four observed variables (days to arrival, rooms left, sales in the last 3 days, median
rival price yesterday) and then used as a policy on the same nights.

Output: HPC/results/policy/rules.json and rules.md (one table of situations -> price per agent and market)
Usage : python scripts/policy_rules.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_report import TreePolicy, crn_cfg  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
OUT = RES / "policy"
MARKETS = {"v2_medium_R1_kall": "100 habitaciones, rivales informados",
           "v2_loose_R0_kall": "150 habitaciones, rivales no informados"}
AGENTS = [("crn", "PPO", "PPO sin tune"), ("crn_algos/ppo", "PPO-tuned", "PPO con tune"),
          ("crn_algos/ppo_lstm", "PPO-LSTM", "PPO-LSTM"), ("crn_algos/sac_partial", "SAC", "SAC (parcial)"),
          ("crn_algos/tqc_partial", "TQC", "TQC (parcial)")]
VARS = ["dias", "libres", "ventas3", "rival"]


def decisions(args):
    preset, night, path = args
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from revpar.market.oracle import _price_to_action  # noqa: PLC0415
    env = CompetitiveHotelMarketEnv(crn_cfg(preset))
    env.reset(seed=night)
    li = env.learner_idx
    cap0 = env.hotels[li].capacity
    rows, done, k = [], False, 0
    while not done:
        p = float(path[min(k, len(path) - 1)])
        rival = float(np.median([q for j, q in enumerate(env.last_prices) if j != li]))
        rows.append((env.t, 100 * env.capacities[li] / cap0, 100 * sum(env.sales_history) / cap0, rival, p))
        _, _, done, _, _ = env.step(_price_to_action(env, p))
        k += 1
    return rows


def leaf_table(tree) -> list[dict]:
    """Each leaf as {conditions per variable: (low, high), price, share of decisions}."""
    t = tree.tree_
    out = []

    def walk(node, bounds):
        if t.children_left[node] == -1:
            out.append({"bounds": dict(bounds), "price": float(t.value[node][0][0]),
                        "share": float(t.n_node_samples[node] / t.n_node_samples[0])})
            return
        v, thr = VARS[t.feature[node]], float(t.threshold[node])
        lo, hi = bounds.get(v, (None, None))
        walk(t.children_left[node], {**bounds, v: (lo, thr if hi is None else min(hi, thr))})
        walk(t.children_right[node], {**bounds, v: (thr if lo is None else max(lo, thr), hi)})

    walk(0, {})
    return out


def main() -> int:
    from sklearn.tree import DecisionTreeRegressor  # noqa: PLC0415
    from revpar.market.oracle import evaluate  # noqa: PLC0415
    res = {}
    for preset, title in MARKETS.items():
        rules_best = pd.read_csv(OUT / "audit.csv")
        rules_best = rules_best[(rules_best.preset == preset) & rules_best.policy.isin(
            ["mejor fijo", "ritmo", "igualación", "subcotizar", "ruta real NYC"])]
        best_rule = rules_best.sort_values("mean").iloc[-1]
        for src, label, name in AGENTS:
            f = RES / src / preset / "policies.csv"
            d = pd.read_csv(f, usecols=["policy", "regime", "seed", "seed_id", "profit", "path"])
            d = d[(d.policy == label) & (d.regime == "lagged")]
            tasks = [(preset, int(n), json.loads(p)) for n, p in zip(d.seed_id, d.path)]
            with ProcessPoolExecutor(max_workers=24) as ex:
                rows = [r for night in ex.map(decisions, tasks, chunksize=100) for r in night]
            A = np.array(rows)
            X, y = A[:, :4], A[:, 4]
            tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(200, len(y) // 200), random_state=0).fit(X, y)
            per: list[float] = []
            evaluate(crn_cfg(preset), TreePolicy(tree), [70_000 + i for i in range(200)], collect=per)
            agent = d.groupby("seed")["profit"].mean().mean()
            res.setdefault(preset, {})[name] = {
                "seeds": int(d.seed.nunique()), "decisions": len(y), "r2": float(tree.score(X, y)),
                "agent_profit": float(agent), "rule_profit": float(np.mean(per)),
                "best_practice": [str(best_rule.policy), float(best_rule["mean"])], "leaves": leaf_table(tree)}
            r = res[preset][name]
            print(f"{preset} {name}: R2 {r['r2']:.2f}, rule {r['rule_profit']:,.0f} vs agent {agent:,.0f} "
                  f"({r['rule_profit'] / agent:.1%}); best practice {best_rule.policy} {best_rule['mean']:,.0f}", flush=True)
    (OUT / "rules.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
