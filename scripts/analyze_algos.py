"""Stage 3 of the algorithm comparison (pre-registration §16): each tuned algorithm vs PPO.

Reads the campaign evaluation of every algorithm (HPC/results/algos/<space>/episodes/, from
scripts/campaign_eval.py) and the §14 PPO reference (HPC/results/hpc30/episodes/), and, when
present, the fixed-customer evaluation (HPC/results/crn_algos/<space>/<preset>/policies.csv,
from crn_eval.py --agents-only) against the §15 planner (HPC/results/crn/).

Per cell and regime: mean profit per night, seed spread, and the difference with PPO.
Algorithms are independent samples, so the bootstrap resamples each one's training seeds
separately, then the common nights. Better = difference >= 1% with the 95% interval
excluding 0; worse = interval below 0. An algorithm replaces PPO if it is better in at
least 4 of the 6 lagged cells and worse in none. Also: value of competitor information
under the algorithm (lagged vs blind, matched seeds) and share of the clairvoyant profit
(per night, the planner's profit or the best evaluated policy's, whichever is higher).

Writes HPC/results/algos/report.md and report.json.
Usage: python scripts/analyze_algos.py [--spaces ppo_lstm ppo]
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_explore import vic  # noqa: E402
from analyze_hpc30 import load_episodes  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
TUNING_CELL = "v2_medium_R1_kall"
NAMES = {"ppo_lstm": "PPO-LSTM", "ppo": "PPO-tuned", "sac": "SAC", "tqc": "TQC", "dqn": "DQN", "appo": "APPO", "impala": "IMPALA"}  # also the crn_eval --label
B, MATERIAL, NEED = 4000, 0.01, 4


def matrix(eps: dict, preset: str, regime: str) -> np.ndarray:
    keys = sorted(k for k in eps if k[:2] == (preset, regime))
    if not keys:
        return np.empty((0, 0))
    nights = sorted(set.intersection(*(set(eps[k].index) for k in keys)))
    return np.vstack([eps[k].loc[nights].to_numpy() for k in keys])


def diff_vs(A: np.ndarray, R: np.ndarray, seed_key: str) -> tuple[float, float, float]:
    """Relative difference of means A vs R; seeds resampled independently, nights jointly."""
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    n = min(A.shape[1], R.shape[1])
    A, R = A[:, :n], R[:, :n]
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        a = A[rng.integers(0, len(A), len(A))][:, idx].mean()
        r = R[rng.integers(0, len(R), len(R))][:, idx].mean()
        d[i] = a / r - 1.0
    return float(A.mean() / R.mean() - 1.0), *map(float, np.quantile(d, [0.025, 0.975]))


def verdict(t) -> str:
    if t[0] >= MATERIAL and t[1] > 0:
        return "better"
    if t[2] < 0:
        return "worse"
    return "-"


def clairvoyant_share(space: str, label: str, preset: str, regime: str) -> dict | None:
    fa = RES / "crn_algos" / space / preset / "policies.csv"
    fo, fp = RES / "crn" / preset / "oracle.csv", RES / "crn" / preset / "policies.csv"
    if not (fa.exists() and fo.exists() and fp.exists()):
        return None
    cols = ["policy", "regime", "seed", "seed_id", "profit"]
    pol = pd.concat([pd.read_csv(fp, usecols=cols), pd.read_csv(fa, usecols=cols)])
    oracle = pd.read_csv(fo).set_index("seed_id")["profit"]
    best_pol = pol.groupby(["policy", "regime", "seed_id"])["profit"].mean().groupby("seed_id").max()
    ref = np.maximum(oracle, best_pol.reindex(oracle.index).fillna(-np.inf))
    out = {}
    for name, lab in (("algo", label), ("ppo", "PPO")):
        g = pol[(pol.policy == lab) & (pol.regime == regime)]
        if not g.empty:
            out[name] = float(g.groupby("seed_id")["profit"].mean().reindex(ref.index).mean() / ref.mean())
    out["clairvoyant"] = float(ref.mean())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spaces", nargs="+", default=list(NAMES))
    args = ap.parse_args()
    ppo = load_episodes(RES / "hpc30", "best")
    md = ["# Algorithm comparison, stage 3 (pre-registration §16)", "",
          "Best checkpoints, test nights 70000-70199, up to 30 training seeds per configuration (column seeds; fewer = partial). "
          "Reference: untuned PPO of §14 (same cells, regimes, seeds 0-29). Intervals: bootstrap of "
          "each algorithm's seeds independently, then the common nights. Better = at least +1% with the "
          "95% interval above 0; worse = interval below 0. "
          f"Tuning cell: {TUNING_CELL} (lagged), marked *.", ""]
    out: dict = {}
    for space in args.spaces:
        d = RES / "algos" / space
        if not (d / "episodes").exists():
            print(f"no results for {space}"); continue
        eps = load_episodes(d, "best")
        name = NAMES.get(space, space)
        regimes = sorted({r for _, r, _ in eps}, key=lambda r: r != "lagged")
        md += [f"## {name}", "",
               "| cell | regime | seeds | profit/night | seed sd | PPO (§14) | difference vs PPO [95% CI] | verdict | clairvoyant share (algo / PPO) |",
               "|---|---|---|---|---|---|---|---|---|"]
        res = out[space] = {"cells": {}}
        for regime in regimes:
            for c in CELLS:
                A, R = matrix(eps, c, regime), matrix(ppo, c, regime)
                if A.size == 0 or R.size == 0:
                    continue
                t = diff_vs(A, R, f"{space}|{c}|{regime}")
                sh = clairvoyant_share(space, name, c, regime)
                shs = f"{sh['algo']:.1%} / {sh['ppo']:.1%}" if sh and "algo" in sh and "ppo" in sh else "n/a"
                res["cells"][f"{c}|{regime}"] = {"seeds": len(A), "profit": float(A.mean()),
                                                 "seed_sd": float(A.mean(axis=1).std(ddof=1)),
                                                 "ppo": float(R.mean()), "ppo_seed_sd": float(R.mean(axis=1).std(ddof=1)),
                                                 "diff": t, "verdict": verdict(t), "share": sh}
                star = "*" if (c == TUNING_CELL and regime == "lagged") else ""
                md.append(f"| {c}{star} | {regime} | {len(A)} | {A.mean():,.0f} | {A.mean(axis=1).std(ddof=1):,.0f} | "
                          f"{R.mean():,.0f} (sd {R.mean(axis=1).std(ddof=1):,.0f}) | "
                          f"{t[0]:+.2%} [{t[1]:+.2%}, {t[2]:+.2%}] | {verdict(t)} | {shs} |")
        lag = [v for k, v in res["cells"].items() if k.endswith("|lagged")]
        nb, nw = sum(v["verdict"] == "better" for v in lag), sum(v["verdict"] == "worse" for v in lag)
        replaces = len(lag) == 6 and nb >= NEED and nw == 0
        res.update(better=nb, worse=nw, lagged_cells=len(lag), replaces_ppo=replaces)
        md += ["", f"**Decision rule (lagged cells):** better in {nb}, worse in {nw} of {len(lag)}. "
               f"{'Replaces PPO as the thesis learner.' if replaces else 'Does not replace PPO; reported as a comparison.'}"
               + ("" if len(lag) == 6 else " (incomplete: fewer than 6 lagged cells)"), ""]
        for vreg in [r for r in ("lagged", "full") if r in regimes and "blind" in regimes]:   # §28 adds full
            md += [f"Value of competitor information ({vreg} vs blind, matched seeds):", "",
                   "| cell | VIC under " + name + " [two-level CI] | VIC under PPO (§14) |", "|---|---|---|"]
            key = "vic" if vreg == "lagged" else f"vic_{vreg}"
            res[key] = {}
            for c in CELLS:
                va, vp = vic(eps, c, vreg), vic(ppo, c, vreg)
                if va:
                    res[key][c] = {"algo": va["vic"], "algo_ci": [va["ci2_lo"], va["ci2_hi"]],
                                   "ppo": vp.get("vic") if vp else None,
                                   "ppo_ci": [vp["ci2_lo"], vp["ci2_hi"]] if vp else None}
                    md.append(f"| {c} | {va['vic']:+.1%} [{va['ci2_lo']:+.1%}, {va['ci2_hi']:+.1%}] | "
                              + (f"{vp['vic']:+.1%} [{vp['ci2_lo']:+.1%}, {vp['ci2_hi']:+.1%}] |" if vp else "n/a |"))
            md.append("")
    (RES / "algos").mkdir(parents=True, exist_ok=True)
    (RES / "algos" / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES / "algos" / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
