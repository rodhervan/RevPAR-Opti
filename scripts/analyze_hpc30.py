"""Analysis of the 30-seed replication (pre-registration §14).

Reads the evaluation output fetched from Hypatia (HPC/results/<campaign>/) and writes
report.md and report.json next to it. Same statistics as §12-§13: two-level bootstrap
(training seeds, then nights), regimes compared on matched seeds, best checkpoints.

Tables:
  - every configuration: mean profit, seeds, per-seed spread, final-vs-best
  - value of competitor information (each regime vs blind of the same preset)
  - practical value: each agent vs the preset's best fixed price, pace rule, real NYC path
  - §6 verdicts (H1-H5) re-derived on two-level intervals
  - X5: general agent vs specialists in the test markets

Usage: bash HPC/scripts/fetch_from_hpc.sh 'HPC/results/hpc30'
       python scripts/analyze_hpc30.py [--campaign hpc30]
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
from analyze_explore import disjoint_gt, vic  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
B = 4000
BASELINES = {"fixed": "Fixed best", "pace": "Pace rule", "path": "Empirical replay"}


def load_episodes(d: Path, checkpoint: str = "best") -> dict:
    """(preset, regime, seed) -> per-night profit Series, from episodes/<preset>_<regime>.csv."""
    out = {}
    for f in sorted((d / "episodes").glob("*.csv")):
        preset, regime = split_name(f.stem)
        df = pd.read_csv(f).drop_duplicates(["seed", "checkpoint", "seed_id"])
        df = df[df["checkpoint"] == checkpoint]
        for s, g in df.groupby("seed"):
            out[(preset, regime, int(s))] = g.set_index("seed_id")["profit"].sort_index()
    return out


REGIMES = ("blind", "lagged", "full", "rms_only", "no_rms", "oracle")


def split_name(stem: str) -> tuple[str, str]:
    for r in sorted(REGIMES, key=len, reverse=True):
        if stem.endswith("_" + r):
            return stem[: -len(r) - 1], r
    raise ValueError(stem)


def bracket(d: Path, preset: str) -> pd.DataFrame | None:
    f = d / "bracket" / f"{preset}.csv"
    return pd.read_csv(f).pivot_table(index="seed_id", columns="policy", values="profit") if f.exists() else None


def ratio_vs(F: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float]:
    draws = np.empty(B)
    n = F.shape[1]
    for i in range(B):
        a = F[rng.integers(0, len(F), len(F))]
        idx = rng.integers(0, n, n)
        draws[i] = a[:, idx].mean() / b[idx].mean() - 1.0
    return float(F.mean() / b.mean() - 1.0), *map(float, np.quantile(draws, [0.025, 0.975]))


def f3(t) -> str:
    return f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}]" if t else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="hpc30")
    args = ap.parse_args()
    d = REPO / "HPC" / "results" / args.campaign
    best, final = load_episodes(d, "best"), load_episodes(d, "final")
    configs = sorted({(p, r) for p, r, _ in best})
    out: dict = {"campaign": args.campaign, "configs": {}}
    md = [f"# 30-seed replication ({args.campaign})", "",
          "Best checkpoints, 200 evaluation nights. Intervals: two-level bootstrap (training seeds, then nights), "
          "regimes compared on matched seeds. Material = VIC >= 3% and interval excludes 0.", "",
          "## Every configuration", "",
          "| preset | regime | seeds | mean profit | seed range (min-max) | final vs best |", "|---|---|---|---|---|---|"]
    for p, r in configs:
        keys = sorted(k for k in best if k[:2] == (p, r))
        m = np.array([best[k].mean() for k in keys])
        fk = [k for k in keys if k in final]
        fvb = np.mean([final[k].mean() for k in fk]) / np.mean([best[k].mean() for k in fk]) - 1 if fk else float("nan")
        md.append(f"| {p} | {r} | {len(keys)} | {m.mean():,.0f} | {m.min():,.0f}-{m.max():,.0f} | {fvb:+.1%} |")
        out["configs"][f"{p}|{r}"] = {"seeds": len(keys), "mean": float(m.mean()), "final_vs_best": float(fvb)}

    md += ["", "## Value of competitor information (regime vs blind, same preset)", "",
           "| preset | regime | VIC | two-level 95% CI | seeds | material |", "|---|---|---|---|---|---|"]
    vics = {}
    for p, r in configs:
        if r == "blind" or (p, "blind") not in configs:
            continue
        v = vic(best, p, r)
        if v:
            vics[(p, r)] = v
            md.append(f"| {p} | {r} | {v['vic']:+.1%} | [{v['ci2_lo']:+.1%}, {v['ci2_hi']:+.1%}] | "
                      f"{len(v['seeds'])} | {'yes' if v['material'] else 'no'} |")
    out["vic"] = {f"{p}|{r}": v for (p, r), v in vics.items()}

    md += ["", "## Practical value: each agent vs current practice in its market", "",
           "| preset | regime | vs best fixed price | vs pace rule | vs real NYC path | beats all three |",
           "|---|---|---|---|---|---|"]
    out["practical"] = {}
    for p, r in configs:
        br = bracket(d, p)
        if br is None:
            continue
        keys = sorted(k for k in best if k[:2] == (p, r))
        nights = sorted(set.intersection(*(set(best[k].index) for k in keys)) & set(br.index))
        F = np.vstack([best[k].loc[nights].to_numpy() for k in keys])
        rng = np.random.default_rng(zlib.crc32(f"prac|{p}|{r}".encode()))
        res = {}
        for key, prefix in BASELINES.items():
            col = next((c for c in br.columns if c.startswith(prefix)), None)
            if col:
                res[key] = ratio_vs(F, br.loc[nights, col].to_numpy(), rng)
        beats = all(res.get(k, (0, -1, 0))[1] > 0 for k in BASELINES)
        out["practical"][f"{p}|{r}"] = {**res, "beats_all": beats}
        md.append(f"| {p} | {r} | {f3(res.get('fixed'))} | {f3(res.get('pace'))} | {f3(res.get('path'))} | {'yes' if beats else 'no'} |")

    # §6 verdicts re-derived with the §8 comparison rule on two-level intervals
    g = lambda p: vics.get((p, "full"))
    md += ["", "## Pre-registered hypotheses (§6 grid, k = 3) with 30 seeds", ""]
    verdicts = {
        "H2 (R1 > R0) loose / medium / tight": [disjoint_gt(g(f"v2_{t}_R1"), g(f"v2_{t}_R0")) for t in ("loose", "medium", "tight")],
        "H3 R1 (tight > medium, medium > loose)": [disjoint_gt(g("v2_tight_R1"), g("v2_medium_R1")), disjoint_gt(g("v2_medium_R1"), g("v2_loose_R1"))],
        "H3 R0 (tight > medium, medium > loose)": [disjoint_gt(g("v2_tight_R0"), g("v2_medium_R0")), disjoint_gt(g("v2_medium_R0"), g("v2_loose_R0"))],
        "H4 (hi > hat, hat > 0)": [disjoint_gt(g("v2_medium_R1_sigmahi"), g("v2_medium_R1")), disjoint_gt(g("v2_medium_R1"), g("v2_medium_R1_sigma0"))],
    }
    for k, v in verdicts.items():
        md.append(f"- {k}: {', '.join(v)}")
    h1 = g("v2_medium_R0_sigma0")
    if h1:
        md.append(f"- H1 (constant level, uninformed rivals): {h1['vic']:+.1%} "
                  f"[{h1['ci2_lo']:+.1%}, {h1['ci2_hi']:+.1%}] -> {'consistent' if h1['vic'] < 0.03 or h1['ci2_lo'] <= 0 else 'violated'}")
    lag, full_ = vics.get(("v2_medium_R1", "lagged")), g("v2_medium_R1")
    if lag and full_:
        md.append(f"- H5 (lagged <= full): lagged {lag['vic']:+.1%}, full {full_['vic']:+.1%}")
    out["verdicts"] = verdicts

    # X5: general agent vs specialists in the test markets
    ff = d / "family" / "lagged.csv"
    if ff.exists():
        sys.path.insert(0, str(REPO / "scripts"))
        from x5_eval import TESTS  # noqa: PLC0415
        fam = pd.read_csv(ff).drop_duplicates(["seed", "checkpoint", "test", "seed_id"])
        fam = fam[fam["checkpoint"] == "best"]
        md += ["", "## X5: one agent across markets (general lagged agent vs specialist lagged agents)", "",
               "| test market | general vs specialist | seeds (general / specialist) |", "|---|---|---|"]
        for test, (_, spec) in TESTS.items():
            G = fam[fam["test"] == test].pivot_table(index="seed", columns="seed_id", values="profit")
            if spec is None or G.empty:
                continue
            sk = sorted(k for k in best if k[:2] == (spec, "lagged"))
            if not sk:
                continue
            nights = sorted(set(G.columns) & set.intersection(*(set(best[k].index) for k in sk)))
            Gm = G[nights].to_numpy()
            S = np.vstack([best[k].loc[nights].to_numpy() for k in sk])
            rng = np.random.default_rng(zlib.crc32(test.encode()))
            draws = np.empty(B)
            for i in range(B):
                a, b = Gm[rng.integers(0, len(Gm), len(Gm))], S[rng.integers(0, len(S), len(S))]
                idx = rng.integers(0, len(nights), len(nights))
                draws[i] = a[:, idx].mean() / b[:, idx].mean() - 1
            md.append(f"| {test} | {f3((Gm.mean() / S.mean() - 1, *np.quantile(draws, [0.025, 0.975])))} | {len(Gm)} / {len(S)} |")

    (d / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (d / "report.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
