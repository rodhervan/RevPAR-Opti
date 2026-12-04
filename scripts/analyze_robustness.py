"""Robustness of the existing policies (pre-registration §18): analysis of scripts/robustness_eval.py.

Fixed-customer test nights 70000-70199. Relative differences of profit per night with 95% bootstrap
intervals: over seeds (each seeded policy; paired when the same agents are compared with themselves),
then nights (paired by night). Two-sided bootstrap p-values, Holm-corrected within each family of
6 markets (18.6). Exploratory: no earlier verdict changes.
Unaltered references: HPC/results/crn (§14 PPO, rules, clairvoyant), crn_algos/ppo (tuned PPO),
crn_planning (fair DLP, fair SAA).
Output: HPC/results/robustness/report.md and summary.csv
Usage : python scripts/analyze_robustness.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
ROB = RES / "robustness"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
PAIRS = [("v2_medium_R1_kall", "v2_medium_R1_x2"), ("v2_loose_R1_kall", "v2_loose_R1_x2"),
         ("v2_medium_R0_kall", "v2_medium_R0_x2"), ("v2_tight_R1_kall", "v2_tight_R1_x2")]
NIGHTS = list(range(70_000, 70_200))
B = 4000
RNG = np.random.default_rng(18)
SHORT = {p: p.replace("v2_", "").replace("_kall", "") for p in CELLS}


# ---------------------------------------------------------------- data

def mat(d: pd.DataFrame, nights=NIGHTS) -> np.ndarray:
    """seeds x nights (one row for unseeded policies)."""
    return d.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy()


def ref(preset: str, policy: str) -> np.ndarray:
    """Unaltered policy on the test nights."""
    if policy in ("PPO", "Pace rule", "Empirical replay"):
        d = pd.read_csv(RES / "crn" / preset / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        d = d[(d.policy == policy) & (d.regime == ("lagged" if policy == "PPO" else "rule"))]
    elif policy == "PPO-tuned":
        d = pd.read_csv(RES / "crn_algos" / "ppo" / preset / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        d = d[(d.policy == policy) & (d.regime == "lagged")]
    elif policy == "Oráculo":
        d = pd.read_csv(RES / "crn" / preset / "oracle.csv", usecols=["seed_id", "profit"]).assign(seed=0)
    else:
        d = pd.read_csv(RES / "crn_planning" / preset / "policies.csv", usecols=["policy", "seed_id", "profit"])
        d = d[d.policy == policy].assign(seed=0)
    return mat(d[d.seed_id.isin(NIGHTS)])


def block(name: str, preset: str) -> pd.DataFrame:
    return pd.read_csv(ROB / name / f"{preset}.csv", usecols=["policy", "seed", "scenario", "seed_id", "profit"])


def pick(d: pd.DataFrame, policy: str, scenario: str, nights=NIGHTS) -> np.ndarray:
    return mat(d[(d.policy == policy) & (d.scenario == scenario) & d.seed_id.isin(nights)], nights)


def best_fixed(d: pd.DataFrame, scenario: str, nights=NIGHTS) -> tuple[str, np.ndarray]:
    """Fixed price with the highest mean in this scenario (hindsight, favours the rule)."""
    f = d[d.policy.str.startswith("Fixed $") & (d.scenario == scenario) & d.seed_id.isin(nights)]
    name = f.groupby("policy").profit.mean().idxmax()
    return name, pick(d, name, scenario, nights)


# ---------------------------------------------------------------- statistics

def boot(x: np.ndarray, idx: np.ndarray, si: np.ndarray | None = None) -> np.ndarray:
    if x.shape[0] == 1:
        return x[0][idx].mean(1)
    si = si if si is not None else RNG.integers(0, x.shape[0], (len(idx), x.shape[0]))
    return np.array([x[s][:, i].mean() for s, i in zip(si, idx)])


def compare(a: np.ndarray, b: np.ndarray, paired: bool = False) -> dict:
    """a/b - 1 with interval and two-sided p; paired: the same seeds (rows) in a and b."""
    n = a.shape[1]
    idx = RNG.integers(0, n, (B, n))
    si = RNG.integers(0, a.shape[0], (B, a.shape[0])) if paired and a.shape[0] > 1 else None
    r = boot(a, idx, si) / boot(b, idx, si if paired else None) - 1
    lo, hi = np.percentile(r, [2.5, 97.5])
    p = min(1.0, 2 * min((r <= 0).mean(), (r >= 0).mean()))
    return {"est": a.mean() / b.mean() - 1, "lo": lo, "hi": hi, "p": p}


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def f(c: dict, holm_p: float | None = None) -> str:
    s = f"{c['est']:+.1%} [{c['lo']:+.1%}, {c['hi']:+.1%}]"
    return s + ("*" if holm_p is not None and holm_p < 0.05 else "")


# ---------------------------------------------------------------- blocks

def limit_block(out: list, rows: list) -> None:
    out += ["## 18.1 Daily price-change limit", "",
            "Profit change of each policy under the limit (vs the same policy unlimited). Agents, fair DLP and the "
            "rules closed loop; fair SAA and the clairvoyant open loop (a lower bound for them).", "",
            "| market | limit | PPO | PPO-tuned | fair DLP | fair SAA (open loop) | pace | NYC path | clairvoyant (open loop) |",
            "|---|---|---|---|---|---|---|---|---|"]
    gaps = []
    for p in CELLS:
        d = block("limit", p)
        base = {k: ref(p, k) for k in ["PPO", "PPO-tuned", "DLP (justo)", "SAA (justo)", "Pace rule", "Empirical replay", "Oráculo"]}
        for sc, lab in [("lim20", "±20%"), ("lim10", "±10%")]:
            cells = []
            for k in base:
                c = compare(pick(d, k, sc), base[k], paired=k.startswith("PPO"))
                cells.append(f(c))
                rows.append({"block": "18.1", "market": p, "scenario": sc, "what": f"{k} limited vs unlimited", **c})
            out.append(f"| {SHORT[p]} | {lab} | " + " | ".join(cells) + " |")
            for plan in ["DLP (justo)", "SAA (justo)"]:
                lim = compare(pick(d, "PPO", sc), pick(d, plan, sc))
                unl = compare(base["PPO"], base[plan])
                gaps.append((p, lab, plan, unl["est"], lim, lim["est"] - unl["est"]))
                rows.append({"block": "18.1", "market": p, "scenario": sc, "what": f"PPO vs {plan} limited", **lim})
    out += ["", "PPO vs the planners, unlimited and limited (percentage-point change in the gap):", "",
            "| market | limit | vs | unlimited | limited | change (pp) |", "|---|---|---|---|---|---|"]
    worst = 0.0
    for p, lab, plan, u, lim, ch in gaps:
        out.append(f"| {SHORT[p]} | {lab} | {plan} | {u:+.1%} | {f(lim)} | {100 * ch:+.1f} |")
        worst = min(worst, ch)
    out += ["", f"Reading: the largest fall of a PPO-vs-planner difference is {100 * worst:.1f} pp -> "
            + ("**comparisons robust to smoothness** (no fall > 1 pp)." if worst >= -0.01 else
               "**not robust by the 1 pp rule**; see which side gains above."), ""]
    out += ["Constrained clairvoyant (±20%, nights 70000-70049):", "",
            "| market | PPO limited / limited clairvoyant | PPO / clairvoyant, both unlimited (same nights) |", "|---|---|---|"]
    n50 = NIGHTS[:50]
    for p in ["v2_medium_R1_kall", "v2_tight_R0_kall"]:
        o = pd.read_csv(ROB / "oracle" / f"{p}.csv")
        orc = mat(o.assign(seed=0), n50)
        d = block("limit", p)
        lim = compare(pick(d, "PPO", "lim20", n50), orc)
        unl = compare(ref(p, "PPO")[:, :50], ref(p, "Oráculo")[:, :50])
        out.append(f"| {SHORT[p]} | {1 + lim['est']:.1%} [{1 + lim['lo']:.1%}, {1 + lim['hi']:.1%}] | {1 + unl['est']:.1%} |")
        rows.append({"block": "18.1", "market": p, "scenario": "lim20", "what": "PPO share of limited clairvoyant - 1", **lim})
    out.append("")


def level_block(out: list, rows: list) -> None:
    out += ["## 18.2 Demand level, season and events", "",
            "PPO vs each policy in the same scenario. Best fixed: the grid price with the highest mean in that "
            "scenario and market (hindsight). * = Holm-adjusted p < 0.05 within the 6 markets.", "",
            "| scenario | market | best fixed | PPO vs best fixed | PPO-tuned vs best fixed | PPO vs pace | PPO vs NYC path | PPO vs fair DLP |",
            "|---|---|---|---|---|---|---|---|"]
    robust = True
    for sc in ["m0.5", "m1.6", "m2.0", "surge"]:
        res = []
        for p in CELLS:
            d = block("level", p)
            name, fx = best_fixed(d, sc)
            ppo = pick(d, "PPO", sc)
            cs = [compare(ppo, fx), compare(pick(d, "PPO-tuned", sc), fx), compare(ppo, pick(d, "Pace rule", sc)),
                  compare(ppo, pick(d, "Empirical replay", sc)), compare(ppo, pick(d, "DLP (justo)", sc))]
            res.append((p, name, cs))
        adj = [holm([r[2][k]["p"] for r in res]) for k in range(5)]
        for j, (p, name, cs) in enumerate(res):
            robust &= cs[0]["hi"] >= 0
            out.append(f"| {sc} | {SHORT[p]} | {name[6:]} | " + " | ".join(f(c, adj[k][j]) for k, c in enumerate(cs)) + " |")
            for k, w in enumerate(["PPO vs best fixed", "PPO-tuned vs best fixed", "PPO vs pace", "PPO vs NYC path", "PPO vs fair DLP"]):
                rows.append({"block": "18.2", "market": p, "scenario": sc, "what": w, **cs[k], "p_holm": adj[k][j]})
    out += ["", "Reading: " + ("**robust to level shifts** (PPO never entirely below the best fixed price)." if robust else
                               "**not robust to level shifts**: PPO is below the best fixed price in at least one "
                               "scenario x market; the tool needs a calendar/event input and a level distribution "
                               "matched to the data (future work)."), ""]


def missp_block(out: list, rows: list) -> None:
    out += ["## 18.3 Wrong price sensitivity (X2: market elasticity -0.7)", "",
            "Agents trained in one market evaluated in the other, against that market's own agents and its best "
            "fixed price (hindsight). Per seed: each misspecified seed's mean against the own agents' mean.", "",
            "| evaluated in | agents from | vs own agents | median seed | worst seed | vs best fixed |", "|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        for ev, src in [(b, a), (a, b)]:
            d = block("missp", ev)
            cross, own = pick(d, "PPO", "cross"), pick(d, "PPO", "own")
            name, fx = best_fixed(d, "own")
            c, cf = compare(cross, own), compare(cross, fx)
            per = cross.mean(1) / own.mean() - 1
            out.append(f"| {ev.replace('v2_', '')} | {src.replace('v2_', '')} | {f(c)} | {np.median(per):+.1%} | "
                       f"{per.min():+.1%} | {f(cf)} |")
            rows.append({"block": "18.3", "market": ev, "scenario": src, "what": "cross vs own", **c})
            rows.append({"block": "18.3", "market": ev, "scenario": src, "what": "cross vs best fixed", **cf})
    out.append("")


def trees_block(out: list, rows: list) -> None:
    out += ["## 18.4 Readable rules out of sample", "",
            "Depth-3 trees fitted on the agents' decisions on validation nights 90000-90199, scored on the test "
            "nights. Share = (tree - best fixed) / (agent - best fixed); best fixed with hindsight on the test nights.", "",
            "| market | agent | R² (validation) | agent | tree | best fixed | share [95% CI] | reading |", "|---|---|---|---|---|---|---|---|"]
    for p in CELLS:
        t = pd.read_csv(ROB / "trees" / f"{p}.csv")
        info = json.loads((ROB / "trees" / f"{p}_trees.json").read_text(encoding="utf-8"))
        name, fx = best_fixed(block("level", p), "base")
        for agent in ["PPO", "PPO-tuned"]:
            ag = ref(p, agent)
            tr = mat(t[t.policy == f"Árbol {agent}"])
            idx = RNG.integers(0, len(NIGHTS), (B, len(NIGHTS)))
            fb, tb, ab = boot(fx, idx), boot(tr, idx), boot(ag, idx)
            sh = (tb - fb) / (ab - fb)
            est = (tr.mean() - fx.mean()) / (ag.mean() - fx.mean())
            lo, hi = np.percentile(sh, [2.5, 97.5])
            read = "usable rule" if est >= 0.9 else "approximate description" if est >= 0.5 else "not distillable at depth 3"
            out.append(f"| {SHORT[p]} | {agent} | {info[agent]['r2_valid']:.2f} | {ag.mean():,.0f} | {tr.mean():,.0f} | "
                       f"{fx.mean():,.0f} ({name[6:]}) | {est:.0%} [{lo:.0%}, {hi:.0%}] | {read} |")
            rows.append({"block": "18.4", "market": p, "scenario": agent, "what": "tree share of gain", "est": est, "lo": lo, "hi": hi})
    out.append("")


def mech_block(out: list, rows: list) -> None:
    out += ["## 18.5 Where the lagged agent's edge comes from", "",
            "§14 PPO with an altered observation vs the same seeds unaltered (paired). (a) the informed rival's slot "
            "(the same slot in R0) shows the median of the other rivals; (b) every rival price frozen at day 1.", "",
            "| market | (a) informed slot -> median | (b) rivals frozen |", "|---|---|---|"]
    loss = {}
    for p in CELLS:
        d = block("mech", p)
        base = ref(p, "PPO")
        cs = [compare(pick(d, "PPO", sc), base, paired=True) for sc in ["slot_median", "frozen"]]
        loss[p] = pick(d, "PPO", "slot_median"), base
        out.append(f"| {SHORT[p]} | {f(cs[0])} | {f(cs[1])} |")
        for sc, c in zip(["slot_median", "frozen"], cs):
            rows.append({"block": "18.5", "market": p, "scenario": sc, "what": "altered vs unaltered", **c})
    out += ["", "Edge from reading the informed rival = loss (a) in R1 minus loss (a) in R0, same capacity:", "",
            "| capacity | R1 (a) | R0 (a) | R1 minus R0 (pp) [95% CI] |", "|---|---|---|---|"]
    for cap in ["medium", "loose", "tight"]:
        r1, r0 = loss[f"v2_{cap}_R1_kall"], loss[f"v2_{cap}_R0_kall"]
        idx = RNG.integers(0, len(NIGHTS), (B, len(NIGHTS)))
        def paired(alt, base):
            si = RNG.integers(0, alt.shape[0], (B, alt.shape[0]))
            return boot(alt, idx, si) / boot(base, idx, si) - 1
        d = paired(*r1) - paired(*r0)
        est = (r1[0].mean() / r1[1].mean()) - (r0[0].mean() / r0[1].mean())
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append(f"| {cap} | {r1[0].mean() / r1[1].mean() - 1:+.1%} | {r0[0].mean() / r0[1].mean() - 1:+.1%} | "
                   f"{100 * est:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
        rows.append({"block": "18.5", "market": cap, "scenario": "R1-R0", "what": "edge from informed rival", "est": est, "lo": lo, "hi": hi})
    out.append("")


def main() -> int:
    out = ["# Robustness of the existing policies (pre-registration §18)", "",
           "Exploratory; no earlier verdict changes. Test nights 70000-70199; relative profit per night with 95% "
           "bootstrap intervals (seeds, then nights).", ""]
    rows: list = []
    for fn in [limit_block, level_block, missp_block, trees_block, mech_block]:
        fn(out, rows)
    (ROB / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(ROB / "summary.csv", index=False)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
