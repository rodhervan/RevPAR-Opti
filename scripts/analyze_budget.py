"""Training budget (pre-registration §21, exploratory): readings as pre-registered.

Input : HPC/results/budget/<preset>.csv (scripts/budget_wide_eval.py --block budget), fixed-customer mode.
Output: HPC/results/budget/report.md, curve.csv
Two-level bootstrap: seeds (matched by seed number across regimes), then nights.
Usage : python scripts/analyze_budget.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "HPC" / "results" / "budget"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
SHORT = {p: p.replace("v2_", "").replace("_kall", "") for p in CELLS}
B = 2000
STEPS = 8000            # environment steps per iteration


def cube(d: pd.DataFrame, regime: str, ckpt: str, sset: str = "test") -> np.ndarray:
    """seeds x nights matrix of profit."""
    x = d[(d.regime == regime) & (d.ckpt == ckpt) & (d.set == sset)]
    return x.pivot(index="seed", columns="seed_id", values="profit").sort_index().to_numpy()


def boot_stat(fn, *mats, rng) -> tuple[float, float, float]:
    s, n = mats[0].shape
    est = fn(*mats)
    vals = []
    for _ in range(B):
        i = rng.integers(0, s, s)
        j = rng.integers(0, n, n)
        vals.append(fn(*[m[np.ix_(i, j)] for m in mats]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, lo, hi


def pct(e, lo, hi) -> str:
    return f"{e:+.1%} [{lo:+.1%}, {hi:+.1%}]"


def main() -> int:
    rng = np.random.default_rng(21)
    out = ["# §21 Training budget (exploratory; 10 seeds, fixed-customer mode, test nights 70000-70199)", ""]
    curve, rows = [], []
    out += ["## Was 1.2M steps enough? (it300 vs it150, same runs)", "",
            "| market | lagged it150 | lagged change to 2.4M | blind it150 | blind change to 2.4M | smallest budget ≥ 99% of 2.4M (lagged / blind) |",
            "|---|---|---|---|---|---|"]
    vic_lines = ["## Value of competitor information against budget (VIC = lagged / blind − 1, seeds matched)", "",
                 "| market | VIC at 1.2M | VIC at 2.4M | change | criterion met? |", "|---|---|---|---|---|"]
    sel_lines = ["## Checkpoint selection (lagged and blind; test nights)", "",
                 "Validation pick = snapshot at or before it150 with the highest mean profit on the validation nights (per run).", "",
                 "| market | regime | best by training return (used) | final at 1.2M | validation pick | validation pick − training-return pick |",
                 "|---|---|---|---|---|---|"]
    repro = []
    for p in CELLS:
        d = pd.read_csv(RES / f"{p}.csv")
        snaps = sorted(c for c in d.ckpt.unique() if c.startswith("it"))
        for r in ("lagged", "blind"):
            for c in snaps:
                m = cube(d, r, c)
                curve.append({"market": p, "regime": r, "iter": int(c[2:]), "steps_M": int(c[2:]) * STEPS / 1e6,
                              "test_profit": m.mean(), "seeds": m.shape[0]})
        cells = [SHORT[p]]
        small = []
        for r in ("lagged", "blind"):
            a, b = cube(d, r, "it150"), cube(d, r, "it300")
            e = boot_stat(lambda x, y: y.mean() / x.mean() - 1, a, b, rng=rng)
            cells += [f"{a.mean():,.0f}", pct(*e)]
            top = b.mean()
            first = next(int(c[2:]) for c in snaps if cube(d, r, c).mean() >= 0.99 * top)
            small.append(f"{first * STEPS / 1e6:.2f}M")
            rows.append({"market": p, "regime": r, "what": "it300 vs it150", "est": e[0], "lo": e[1], "hi": e[2]})
        out.append("| " + " | ".join(cells) + f" | {' / '.join(small)} |")
        # VIC
        L1, B1, L2, B2 = (cube(d, "lagged", "it150"), cube(d, "blind", "it150"),
                          cube(d, "lagged", "it300"), cube(d, "blind", "it300"))
        v1 = boot_stat(lambda l, b: l.mean() / b.mean() - 1, L1, B1, rng=rng)
        v2 = boot_stat(lambda l, b: l.mean() / b.mean() - 1, L2, B2, rng=rng)
        dv = boot_stat(lambda l1, b1, l2, b2: (l2.mean() / b2.mean() - 1) - (l1.mean() / b1.mean() - 1),
                       L1, B1, L2, B2, rng=rng)
        informed = "R1" in p and "tight" not in p
        met = informed and v2[0] < 0.5 * v1[0] and dv[2] < 0
        vic_lines.append(f"| {SHORT[p]} | {pct(*v1)} | {pct(*v2)} | {pct(*dv)} | "
                         f"{'YES' if met else 'no' if informed else 'n/a (not an informed 100/150 market)'} |")
        rows += [{"market": p, "regime": "VIC", "what": w, "est": v[0], "lo": v[1], "hi": v[2]}
                 for w, v in (("VIC it150", v1), ("VIC it300", v2), ("VIC change", dv))]
        # selection
        early = [c for c in snaps if int(c[2:]) <= 150]
        for r in ("lagged", "blind"):
            tr, fin = cube(d, r, "best_it150"), cube(d, r, "it150")
            val = np.stack([cube(d, r, c, "valid").mean(axis=1) for c in early])      # ckpt x seed
            pick = val.argmax(axis=0)
            vp = np.stack([cube(d, r, early[k])[s] for s, k in enumerate(pick)])
            e = boot_stat(lambda v, t: v.mean() / t.mean() - 1, vp, tr, rng=rng)
            sel_lines.append(f"| {SHORT[p]} | {r} | {tr.mean():,.0f} | {fin.mean():,.0f} | {vp.mean():,.0f} | {pct(*e)} |")
            rows.append({"market": p, "regime": r, "what": "validation pick vs training-return pick",
                         "est": e[0], "lo": e[1], "hi": e[2]})
            # reproducibility: it150 vs the §14 run's final
            if "hpc30_final" in set(d[d.regime == r].ckpt):
                a = d[(d.regime == r) & (d.ckpt == "it150") & (d.set == "test")].set_index(["seed", "seed_id"]).profit
                b = d[(d.regime == r) & (d.ckpt == "hpc30_final") & (d.set == "test")].set_index(["seed", "seed_id"]).profit
                j = a.index.intersection(b.index)
                same = (a.loc[j].round(6) == b.loc[j].round(6)).groupby(level=0).all()
                repro.append(f"{SHORT[p]} {r}: it150 = §14 final in {int(same.sum())}/{len(same)} seeds")
    out += [""] + vic_lines + [""] + sel_lines + ["", "## Check: snapshot it150 against the §14 final checkpoint", ""]
    out += [f"- {x}" for x in repro] + [""]
    (RES / "report.md").write_text("\n".join(out), encoding="utf-8")
    pd.DataFrame(curve).to_csv(RES / "curve.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "summary.csv", index=False)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
