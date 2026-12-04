"""X5 analysis (pre-registration §13): one agent across a market family.

Per test market: the general agent (lagged) against the market's specialist (lagged,
seeds pooled; two-level bootstrap, seeds of each resampled independently, nights jointly),
against the best fixed price, the pace rule and the real NYC path, and the value of daily
competitor prices inside the family (general lagged vs general blind).
Rule: success if every test market with a specialist has a lower bound above -10% and
every test market's lower bounds against fixed best and pace are above 0.

Input : data/results/x5_eval.csv, v2_episodes_explore/ (specialists, baselines)
Output: data/results/x5_results.md
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_explore import load  # noqa: E402
from x5_eval import TESTS  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "data" / "results"
B = 4000


def ratio(a: np.ndarray, b: np.ndarray, rng, resample_b: bool = True) -> tuple:
    n = a.shape[1]
    draws = np.empty(B)
    for i in range(B):
        x = a[rng.integers(0, len(a), len(a))]
        y = b[rng.integers(0, len(b), len(b))] if resample_b else b
        idx = rng.integers(0, n, n)
        draws[i] = x[:, idx].mean() / y[:, idx].mean() - 1.0
    return float(a.mean() / b.mean() - 1.0), *map(float, np.quantile(draws, [0.025, 0.975]))


def main() -> int:
    x = pd.read_csv(RES / "x5_eval.csv")
    exp = load("v2_episodes_explore")
    nights = sorted(x["seed_id"].unique())
    gen = lambda test, reg: x[(x["test"] == test) & (x["regime"] == reg)].pivot_table(
        index="seed", columns="seed_id", values="profit").reindex(columns=nights).to_numpy()
    f = lambda t: f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}]"
    md = ["# X5: one agent across a market family (general agent, lagged, best checkpoints)", "",
          "| test market | general vs specialist | vs fixed best | vs pace rule | vs real NYC path | "
          "daily prices inside the family (lagged vs blind) |", "|---|---|---|---|---|---|"]
    ok = True
    for test, (_, spec) in TESTS.items():
        g = gen(test, "lagged")
        if g.size == 0:
            continue
        rng = np.random.default_rng(zlib.crc32(test.encode()))
        cells = []
        if spec is not None:
            keys = sorted(k for k in exp if k[0] == spec and k[1] == "lagged")
            if keys:
                s = np.vstack([exp[k].loc[nights].to_numpy() for k in keys])
                r = ratio(g, s, rng)
                ok &= r[1] > -0.10
                cells.append(f(r) + f" ({len(keys)} seeds)")
            else:
                cells.append("specialist pending")
        else:
            cells.append("no specialist")
        if spec is not None:
            # the bracket (baselines) is stored with the first evaluated run of the preset:
            # the blind run, or the lagged run when only lagged specialists exist (Resort)
            bfile = next(f for f in (RES / "v2_episodes_explore" / f"{spec}_{r}.csv" for r in ("blind", "lagged"))
                         if f.exists() and "Pace rule" in pd.read_csv(f, nrows=1).columns)
            base = pd.read_csv(bfile).set_index("seed_id").loc[nights]
            cols = {k: next(c for c in base.columns if c.startswith(p))
                    for k, p in (("fixed", "Fixed best"), ("pace", "Pace rule"), ("path", "Empirical replay"))}
            bl = {k: base[c].to_numpy()[None, :] for k, c in cols.items()}
        else:
            bl = {k: x[(x["test"] == test) & (x["agent"] == p)].set_index("seed_id").loc[nights, "profit"].to_numpy()[None, :]
                  for k, p in (("fixed", "Fixed best"), ("pace", "Pace rule"), ("path", "Empirical replay"))}
        for k in ("fixed", "pace", "path"):
            r = ratio(g, bl[k], rng, resample_b=False)
            if k in ("fixed", "pace"):
                ok &= r[1] > 0
            cells.append(f(r))
        gb = gen(test, "blind")
        cells.append(f(ratio(g, gb, rng)) if gb.size else "n/a")
        md.append(f"| {test} | " + " | ".join(cells) + " |")
    md += ["", f"**Pre-registered rule (S4 succeeds): {'yes' if ok else 'no'}**"]
    (RES / "x5_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
