"""X5 evaluation (pre-registration §13): the general agent in fixed test markets.

Runs every finished `v2_family_<regime>[_s<seed>]` agent (best checkpoint) on the 200
evaluation nights of each test market. The fixed family parameters rebuild the presets
exactly (tests/test_market_family.py), so the nights match the specialists' stored
episodes. For T11 (price level 0.7, no preset) the baselines are evaluated here too.

Output: data/results/x5_eval.csv (agent, regime, seed, test, seed_id, profit)
Usage (WSL, needs ray): python scripts/x5_eval.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from revpar.market.benchmark import EmpiricalReplayPolicy, MarketRLPolicy, RuleInSlotPolicy
from revpar.market.config import V2_PACE_DELTA, V2_PACE_PARAMS, X2_ARRIVAL_SCALE, X2_WTP_SIGMA_MULT
from revpar.market.family import FamilyMarketEnv, FamilyParams, build_config
from revpar.market.grid import RUN_RE
from revpar.market.oracle import FixedPricePolicy, _price_to_action, evaluate

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "checkpoints_market"
OUT = REPO / "data" / "results" / "x5_eval.csv"

TESTS = {  # test id -> (FamilyParams, specialist preset or None)
    "T1 medium R1": (FamilyParams("R1", (100,) * 4, 1.0), "v2_medium_R1_kall"),
    "T2 loose R1": (FamilyParams("R1", (150,) * 4, 400 / 600), "v2_loose_R1_kall"),
    "T3 tight R1": (FamilyParams("R1", (60,) * 4, 400 / 240), "v2_tight_R1_kall"),
    "T4 medium R0": (FamilyParams("R0", (100,) * 4, 1.0), "v2_medium_R0_kall"),
    "T5 loose R0": (FamilyParams("R0", (150,) * 4, 400 / 600), "v2_loose_R0_kall"),
    "T6 tight R0": (FamilyParams("R0", (60,) * 4, 400 / 240), "v2_tight_R0_kall"),
    "T7 medium R1, elasticity -0.7": (FamilyParams("R1", (100,) * 4, X2_ARRIVAL_SCALE, 1.0, X2_WTP_SIGMA_MULT),
                                      "v2_medium_R1_x2"),
    "T8 loose R1, elasticity -0.7": (FamilyParams("R1", (150,) * 4, X2_ARRIVAL_SCALE * 400 / 600, 1.0,
                                                  X2_WTP_SIGMA_MULT), "v2_loose_R1_x2"),
    "T9 medium R1, Resort curve": (FamilyParams("R1", (100,) * 4, 1.0, curve="resort"), "v2_medium_R1_resort"),
    "T10 loose R0, Resort curve": (FamilyParams("R0", (150,) * 4, 400 / 600, curve="resort"), "v2_loose_R0_resort"),
    "T11 medium R1, price level 0.7": (FamilyParams("R1", (100,) * 4, 1.0, lam=0.7), None),
}


def run_family_agent(pol, params: FamilyParams, regime: str, nights: list[int]) -> list[float]:
    env = FamilyMarketEnv(regime, fixed=params)
    out = []
    for n in nights:
        obs, info = env.reset(seed=n)
        total, done = 0.0, False
        while not done:
            obs, _, t, tr, info = env.step(_price_to_action(env.inner, pol.act(env, obs, info)))
            total += info["learner_profit"]
            done = t or tr
        out.append(total)
    return out


def main() -> int:
    nights = [70_000 + i for i in range(200)]
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["agent", "test"])
    have = set(zip(done["agent"], done["test"]))
    rows = []
    for d in sorted(CKPT.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m.group(1) != "v2_family" or not (d / "final").exists():
            continue
        regime, seed = m.group(2), int(m.group(3) or 0)
        pol = MarketRLPolicy(str(d / "best"))
        for test, (params, _) in TESTS.items():
            if (d.name, test) in have:
                continue
            per = run_family_agent(pol, params, regime, nights)
            rows += [{"agent": d.name, "regime": regime, "seed": seed, "test": test, "seed_id": n, "profit": p}
                     for n, p in zip(nights, per)]
            print(f"{d.name:24s} {test:34s} {sum(per) / len(per):9,.0f}", flush=True)
    # T11 baselines (no preset, so no stored bracket)
    params = TESTS["T11 medium R1, price level 0.7"][0]
    cfg = build_config(params, "blind")
    search = [4242 + i for i in range(40)]
    pace = dict(V2_PACE_PARAMS, delta=V2_PACE_DELTA)
    for name, pol in (("Fixed best", FixedPricePolicy.best_of_grid(cfg, search)), ("Pace rule", RuleInSlotPolicy("pace", pace)),
                      ("Empirical replay", EmpiricalReplayPolicy.from_grid(cfg, search))):
        if (name, "T11 medium R1, price level 0.7") in have:
            continue
        per: list[float] = []
        evaluate(cfg, pol, nights, collect=per)
        rows += [{"agent": name, "regime": "baseline", "seed": 0, "test": "T11 medium R1, price level 0.7",
                  "seed_id": n, "profit": p} for n, p in zip(nights, per)]
        print(f"{name:24s} T11 {sum(per) / len(per):9,.0f}", flush=True)
    pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(OUT, index=False)
    print(f"saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
