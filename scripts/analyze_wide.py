"""Wider demand level (pre-registration §22 with its amendment): readings as pre-registered.

PPO-wide (lagged PPO trained with the night level log-uniform on [0.5, 2.0], 30 seeds) against §14 PPO (30 seeds),
fair DLP and the best fixed price (hindsight per scenario), all in the BASE market on the same fixed-customer test
nights. Different training runs, so seeds are resampled independently; nights are paired.
Sources: level_wide/ (PPO-wide), crn/ and crn_planning/ (base), the §18.2 level block (m0.5, m1.6, m2.0, surge),
level_ext (m0.35, m2.8).
Output: HPC/results/robustness/report_wide.md
Usage : python scripts/analyze_wide.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_gate import DLP, others  # noqa: E402
from analyze_robustness import CELLS, NIGHTS, ROB, SHORT, block, pick  # noqa: E402

SCEN = ["base", "m0.35", "m0.5", "m1.6", "m2.0", "m2.8", "surge"]
B = 2000


def others_all(p: str, sc: str):
    if sc == "m1.6":
        d = block("level", p)
        ag = d[(d.policy == "PPO") & (d.scenario == sc) & d.seed_id.isin(NIGHTS)]
        ag = ag.pivot_table(index="seed", columns="seed_id", values="profit")[NIGHTS].to_numpy()
        f = d[d.policy.str.startswith("Fixed $") & (d.scenario == sc)]
        name = f.groupby("policy").profit.mean().idxmax()
        return ag, pick(d, DLP, sc), pick(d, name, sc), name
    return others(p, sc, list(range(30)))


def ratio(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    """mean(a)/mean(b) - 1, seeds of a and b resampled independently, nights paired."""
    n = a.shape[1]
    vals = []
    for _ in range(B):
        j = rng.integers(0, n, n)
        ia, ib = rng.integers(0, a.shape[0], a.shape[0]), rng.integers(0, b.shape[0], b.shape[0])
        vals.append(a[np.ix_(ia, j)].mean() / b[np.ix_(ib, j)].mean() - 1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return a.mean() / b.mean() - 1, lo, hi


def f(e) -> str:
    star = "" if e[1] <= 0 <= e[2] else (" ▲" if e[1] > 0 else " ▼")
    return f"{e[0]:+.1%} [{e[1]:+.1%}, {e[2]:+.1%}]{star}"


def main() -> int:
    rng = np.random.default_rng(22)
    out = ["# §22 Wider demand level (exploratory)", "",
           "PPO-wide = lagged PPO trained with the night level log-uniform on [0.5, 2.0] (30 seeds); PPO = §14 (trained on "
           "U(0.7, 1.3)). All evaluated in the base market, fixed-customer test nights 70000-70199. m0.35 and m2.8 lie "
           "outside the wide training range. ▲/▼ = 95% interval above/below 0.", "",
           "| market | scenario | PPO-wide vs PPO | PPO-wide vs best fixed | PPO vs best fixed | PPO-wide vs fair DLP | PPO vs fair DLP |",
           "|---|---|---|---|---|---|---|"]
    res = {}
    for p in CELLS:
        w = pd.read_csv(ROB / "level_wide" / f"{p}.csv")
        for sc in SCEN:
            wm = w[(w.scenario == sc) & w.seed_id.isin(NIGHTS)].pivot_table(
                index="seed", columns="seed_id", values="profit")[NIGHTS].to_numpy()
            ag, dl, fx, _name = others_all(p, sc)
            e = {"wp": ratio(wm, ag, rng), "wf": ratio(wm, fx, rng), "pf": ratio(ag, fx, rng),
                 "wd": ratio(wm, dl, rng), "pd": ratio(ag, dl, rng)}
            res[(p, sc)] = e
            out.append(f"| {SHORT[p]} | {sc} | {f(e['wp'])} | {f(e['wf'])} | {f(e['pf'])} | {f(e['wd'])} | {f(e['pd'])} |")
    above = lambda sc: sum(res[(p, sc)]["wf"][1] > 0 for p in CELLS)  # noqa: E731
    cheap = sum(res[(p, "base")]["wp"][0] > -0.01 for p in CELLS)
    out += ["", "## Pre-registered readings", "",
            f"- PPO-wide above the best fixed price (interval > 0): m = 0.5 in {above('m0.5')} of 6, m = 2.0 in {above('m2.0')} of 6 "
            f"(\"the range, not the method\" needs ≥ 4 in both: "
            f"{'met' if above('m0.5') >= 4 and above('m2.0') >= 4 else 'not met'}).",
            f"- Cost on base nights under 1%: {cheap} of 6 (\"cheap\" needs ≥ 4: {'met' if cheap >= 4 else 'not met'}).",
            f"- Outside the wide range: above the best fixed price at m = 0.35 in {above('m0.35')} of 6, at m = 2.8 in "
            f"{above('m2.8')} of 6 (≥ 4 in both means the envelope is removed, otherwise it only moves).", ""]
    (ROB / "report_wide.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
