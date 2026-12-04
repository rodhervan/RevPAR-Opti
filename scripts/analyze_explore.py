"""Exploratory analysis of pre-registration §12 (E1-E5), with the §12 statistics.

Inputs : data/results/v2_episodes/          pre-registered runs, best checkpoint
         data/results/v2_episodes_explore/  exploratory runs (E1, E2, E3, E5)
         data/results/v2_episodes_final/    pre-registered runs, final checkpoint (E4)
Outputs: data/results/explore_map.json, data/results/explore_map.md

VIC_r = mean profit under r / mean profit under blind - 1, means over all
(training seed, night) pairs. Two-level bootstrap (§12): resample the training
seeds of r and of blind independently with replacement, then the 200 nights
(same nights for both); RNG seeded per cell. The §8 row bootstrap (pairs =
night x seed index) is reported for comparison with the grid.
The pre-registered outputs (voi_map.*) are not touched.
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from revpar.market.grid import RUN_RE

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "data" / "results"
OUT_JSON, OUT_MD = RES / "explore_map.json", RES / "explore_map.md"
B = 4000
THRESHOLD = 0.03


def load(dirname: str) -> dict[tuple, pd.Series]:
    """(preset, regime, seed) -> per-night PPO profit indexed by evaluation seed."""
    out = {}
    d = RES / dirname
    if not d.exists():
        return out
    for f in sorted(d.glob("*.csv")):
        m = RUN_RE.match(f.stem)
        if not m:
            continue
        df = pd.read_csv(f)
        col = [c for c in df.columns if c.startswith("PPO s")]
        if col:
            out[(m.group(1), m.group(2), int(m.group(3) or 0))] = df.set_index("seed_id")[col[0]]
    return out


def matrix(eps: dict, preset: str, regime: str) -> tuple[np.ndarray, list[int]]:
    keys = sorted(k for k in eps if k[0] == preset and k[1] == regime)
    if not keys:
        return np.empty((0, 0)), []
    nights = sorted(set.intersection(*(set(eps[k].index) for k in keys)))
    return np.vstack([eps[k].loc[nights].to_numpy() for k in keys]), [k[2] for k in keys]


def vic(eps: dict, preset: str, regime: str, blind_eps: dict | None = None) -> dict:
    """VIC of regime vs blind in one cell, with both bootstraps."""
    F, sf = matrix(eps, preset, regime)
    Bm, sb = matrix(blind_eps if blind_eps is not None else eps, preset, "blind")
    if F.size == 0 or Bm.size == 0:
        return {}
    # compare on the training seeds both regimes have (seed sets can differ in size,
    # e.g. 2-seed decomposition regimes against 4-seed blind arms)
    common = [s for s in sf if s in sb]
    if common and (len(common) < len(sf) or len(common) < len(sb)):
        F, Bm = F[[sf.index(s) for s in common]], Bm[[sb.index(s) for s in common]]
        sf, sb = common, list(common)
    n = min(F.shape[1], Bm.shape[1])
    F, Bm = F[:, :n], Bm[:, :n]
    rng = np.random.default_rng(zlib.crc32(f"{preset}|{regime}".encode()))
    two = np.empty(B)
    for i in range(B):
        nf = rng.integers(0, len(sf), len(sf))
        nb = rng.integers(0, len(sb), len(sb))
        idx = rng.integers(0, n, n)
        two[i] = F[nf][:, idx].mean() / Bm[nb][:, idx].mean() - 1.0
    # §8 row bootstrap: pairs on (night, seed index) present in both regimes
    common = [s for s in sf if s in sb]
    d = np.concatenate([F[sf.index(s)] - Bm[sb.index(s)] for s in common]) if common else np.array([])
    b = np.concatenate([Bm[sb.index(s)] for s in common]) if common else np.array([])
    row = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, len(d), len(d))
        row[i] = d[idx].mean() / b[idx].mean()
    point = F.mean() / Bm.mean() - 1.0
    lo, hi = np.quantile(two, [0.025, 0.975])
    return {"preset": preset, "regime": regime, "seeds": sf, "blind_seeds": sb, "nights": n,
            "pi": float(F.mean()), "pi_blind": float(Bm.mean()), "vic": float(point),
            "ci2_lo": float(lo), "ci2_hi": float(hi),
            "row_lo": float(np.quantile(row, 0.025)), "row_hi": float(np.quantile(row, 0.975)),
            "per_seed_pi": [float(x) for x in F.mean(axis=1)],
            "per_seed_pi_blind": [float(x) for x in Bm.mean(axis=1)],
            "material": bool(point >= THRESHOLD and lo > 0)}


BASELINES = {"fixed": "Fixed best", "pace": "Pace rule", "path": "Empirical replay"}


def practical(eps: dict, preset: str, regime: str = "lagged") -> dict:
    """§13 practical-value metric: the agent against the market's best fixed price, pace
    rule and real NYC path (per-night profits stored with the blind runs' bracket)."""
    F, sf = matrix(eps, preset, regime)
    if F.size == 0:
        return {}
    base = None
    for d in ("v2_episodes", "v2_episodes_explore"):
        f = RES / d / f"{preset}_blind.csv"
        if f.exists():
            base = pd.read_csv(f).set_index("seed_id")
            break
    if base is None:
        return {}
    nights = sorted(set(eps[(preset, regime, sf[0])].index) & set(base.index))
    F = np.vstack([eps[(preset, regime, s)].loc[nights].to_numpy() for s in sf])
    rng = np.random.default_rng(zlib.crc32(f"practical|{preset}|{regime}".encode()))
    out = {"seeds": sf, "pi": float(F.mean())}
    for key, prefix in BASELINES.items():
        cols = [c for c in base.columns if c.startswith(prefix)]
        if not cols:
            continue
        b = base.loc[nights, cols[0]].to_numpy()
        draws = np.empty(B)
        for i in range(B):
            a = F[rng.integers(0, len(sf), len(sf))]
            idx = rng.integers(0, len(nights), len(nights))
            draws[i] = a[:, idx].mean() / b[idx].mean() - 1.0
        out[key] = (float(F.mean() / b.mean() - 1.0), *map(float, np.quantile(draws, [0.025, 0.975])))
    out["beats_all"] = all(out.get(k, (0, -1, 0))[1] > 0 for k in BASELINES)
    return out


def fmt_p(r: dict) -> str:
    if not r:
        return "n/a | n/a | n/a | n/a"
    cell = lambda k: f"{r[k][0]:+.1%} [{r[k][1]:+.1%}, {r[k][2]:+.1%}]" if k in r else "n/a"
    return f"{cell('fixed')} | {cell('pace')} | {cell('path')} | {'yes' if r['beats_all'] else 'no'}"


def disjoint_gt(a: dict, b: dict) -> str:
    """§8 comparison on two-level intervals: a > b ?"""
    if not a or not b:
        return "missing"
    if a["ci2_lo"] > b["ci2_hi"]:
        return "supported"
    if b["ci2_lo"] > a["ci2_hi"]:
        return "contradicted"
    return "inconclusive"


def fmt(r: dict) -> str:
    if not r:
        return "| n/a |"
    return (f"{r['vic']:+.1%} | [{r['ci2_lo']:+.1%}, {r['ci2_hi']:+.1%}] | "
            f"[{r['row_lo']:+.1%}, {r['row_hi']:+.1%}] | {len(r['seeds'])}/{len(r['blind_seeds'])} | "
            f"{'yes' if r['material'] else 'no'} |")


HDR = "| cell | regime | VIC | two-level 95% CI | row CI (§8) | seeds r/blind | material |"
SEP = "|---|---|---|---|---|---|---|"


def main() -> int:
    pre, exp, fin = load("v2_episodes"), load("v2_episodes_explore"), load("v2_episodes_final")
    pooled = {**pre, **exp}            # E3 adds seeds 2-3 to pre-registered cells
    out: dict = {"threshold": THRESHOLD, "draws": B}
    md = ["# Exploratory results (pre-registration §12)", "",
          "Exploratory, not pre-registered. VIC = mean profit under the regime / blind - 1. "
          "Two-level CI resamples training seeds, then nights (§12). Material = VIC >= 3% and the "
          "two-level CI excludes 0.", ""]

    # ---- E1: consideration set
    e1 = {}
    for t in ("loose", "medium", "tight"):
        for r in ("R0", "R1"):
            base = f"v2_{t}_{r}"
            k3 = vic(pre, base, "full")
            kall = vic(exp, f"{base}_kall", "full")
            if kall:
                e1[base] = {"k3": k3, "kall": kall,
                            "ratio": kall["vic"] / k3["vic"] if k3 and k3["vic"] else None}
    if e1:
        md += ["## E1. Consideration set: k = 3 (grid) vs k = all", "", HDR, SEP]
        for base, v in e1.items():
            md.append(f"| {base} | full, k=3 | {fmt(v['k3'])}")
            md.append(f"| {base}_kall | full, k=all | {fmt(v['kall'])}")
        h = e1.get("v2_medium_R1")
        if h:
            robust = bool(h["kall"]["vic"] >= THRESHOLD and h["kall"]["ci2_lo"] > 0
                          and h["ratio"] is not None and 0.5 <= h["ratio"] <= 1.5)
            out["E1_headline_robust"] = robust
            md += ["", f"- Headline rule (medium R1, k=all: VIC >= 3%, CI excludes 0, 0.5-1.5x k=3): "
                       f"**{'robust' if robust else 'NOT robust'}** (ratio {h['ratio']:.2f})"]
        for r in ("R1", "R0"):
            lo_, ti_ = e1.get(f"v2_loose_{r}"), e1.get(f"v2_tight_{r}")
            if lo_ and ti_:
                md.append(f"- Capacity ordering {r}, k=all (loose > tight): "
                          f"{disjoint_gt(lo_['kall'], ti_['kall'])}")
        md.append("")
        out["E1"] = e1

    # ---- E2: decomposition and learned benchmark
    e2 = {r: vic(pooled, "v2_medium_R1", r) for r in ("full", "rms_only", "no_rms", "oracle")}
    if any(e2[r] for r in ("rms_only", "no_rms", "oracle")):
        md += ["## E2. What the competitor prices carry (medium R1)", "", HDR, SEP]
        for r, v in e2.items():
            md.append(f"| v2_medium_R1 | {r} | {fmt(v)}")
        f = e2["full"]["vic"]
        if e2["rms_only"]:
            md.append(f"- rms_only / full = {e2['rms_only']['vic'] / f:.2f} (demand channel dominant if >= 0.7)")
        if e2["no_rms"]:
            md.append(f"- no_rms / full = {e2['no_rms']['vic'] / f:.2f} (positioning channel dominant if >= 0.7)")
        if e2["oracle"]:
            md.append(f"- VIPD_learned = {e2['oracle']['vic']:+.1%}; full vs oracle: "
                      f"{disjoint_gt(e2['full'], e2['oracle'])} (supported = prices worth more than demand knowledge)")
        md.append("")
        out["E2"] = e2

    # ---- E6: E2 decomposition where the value survives (loose R1, k = all)
    e6 = {r: vic(exp, "v2_loose_R1_kall", r) for r in ("full", "lagged", "rms_only", "no_rms", "oracle")}
    if any(e6[r] for r in ("lagged", "rms_only", "no_rms", "oracle")):
        md += ["## E6. What the prices carry where the value survives (loose R1, k = all)", "", HDR, SEP]
        for r, v in e6.items():
            md.append(f"| v2_loose_R1_kall | {r} | {fmt(v)}")
        f = e6["full"]["vic"]
        for r, rule in (("rms_only", "demand channel dominant"), ("no_rms", "positioning channel dominant"),
                        ("lagged", "yesterday's prices suffice")):
            if e6[r]:
                md.append(f"- {r} / full = {e6[r]['vic'] / f:.2f} ({rule} if >= 0.7)")
        if e6["oracle"]:
            md.append(f"- VIPD_learned = {e6['oracle']['vic']:+.1%}; full vs oracle: "
                      f"{disjoint_gt(e6['full'], e6['oracle'])}")
        md.append("")
        out["E6"] = e6

    # ---- E3: more seeds (pooled) and the H1 cell
    e3_cells = ["v2_loose_R0", "v2_loose_R1", "v2_medium_R0", "v2_medium_R1", "v2_tight_R0", "v2_tight_R1",
                "v2_medium_R1_sigma0", "v2_medium_R1_sigmahi", "v2_medium_R0_sigma0"]
    e3 = {p: vic(pooled, p, "full") for p in e3_cells}
    if any(len(v.get("seeds", [])) > 2 for p, v in e3.items() if p != "v2_medium_R1") or e3.get("v2_medium_R0_sigma0"):
        md += ["## E3. All seeds pooled (two-level CI), and the H1 cell", "", HDR, SEP]
        for p, v in e3.items():
            md.append(f"| {p} | full | {fmt(v)}")
        g = e3.get
        md += ["", "Orderings with the §8 rule on two-level intervals:",
               f"- H2 (R1 > R0): loose {disjoint_gt(g('v2_loose_R1'), g('v2_loose_R0'))}, "
               f"medium {disjoint_gt(g('v2_medium_R1'), g('v2_medium_R0'))}, "
               f"tight {disjoint_gt(g('v2_tight_R1'), g('v2_tight_R0'))}",
               f"- H3 R1 (tight > medium > loose): {disjoint_gt(g('v2_tight_R1'), g('v2_medium_R1'))}, "
               f"{disjoint_gt(g('v2_medium_R1'), g('v2_loose_R1'))}",
               f"- H3 R0: {disjoint_gt(g('v2_tight_R0'), g('v2_medium_R0'))}, "
               f"{disjoint_gt(g('v2_medium_R0'), g('v2_loose_R0'))}",
               f"- H4 (hi > hat > 0): {disjoint_gt(g('v2_medium_R1_sigmahi'), g('v2_medium_R1'))}, "
               f"{disjoint_gt(g('v2_medium_R1'), g('v2_medium_R1_sigma0'))}"]
        h1 = g("v2_medium_R0_sigma0")
        if h1:
            ok = h1["vic"] < THRESHOLD or h1["ci2_lo"] <= 0
            md.append(f"- H1 (constant level, uninformed rivals: VIC < 3% or CI includes 0): "
                      f"**{'consistent' if ok else 'violated'}**")
        md.append("")
        out["E3"] = e3

    # ---- E4: checkpoint rule (best vs final vs mean)
    if fin:
        mean_eps = {k: (pre[k] + fin[k]) / 2 for k in pre if k in fin}
        e4 = {}
        md += ["## E4. Checkpoint rule (VIC_full under best, final, mean of both)", "",
               "| cell | best | final | mean | max move (pp) | materiality changes |", "|---|---|---|---|---|---|"]
        for p in sorted({k[0] for k in fin}):
            rb, rf, rm = vic(pre, p, "full"), vic(fin, p, "full"), vic(mean_eps, p, "full")
            if not (rb and rf and rm):
                continue
            move = 100 * max(abs(rf["vic"] - rb["vic"]), abs(rm["vic"] - rb["vic"]))
            changes = len({rb["material"], rf["material"], rm["material"]}) > 1
            e4[p] = {"best": rb, "final": rf, "mean": rm, "max_move_pp": move, "materiality_changes": changes}
            md.append(f"| {p} | {rb['vic']:+.1%} | {rf['vic']:+.1%} | {rm['vic']:+.1%} | {move:.1f} | {changes} |")
        imm = all(v["max_move_pp"] <= 1.5 for v in e4.values() if v["best"]["material"]) and \
            not any(v["materiality_changes"] for v in e4.values())
        md += ["", f"- Checkpoint rule immaterial (material cells move <= 1.5 pp, no materiality change): "
                   f"**{imm}**", ""]
        out["E4"] = e4
        out["E4_immaterial"] = imm

    # ---- E5: sensitivity
    e5 = {p: vic(exp, p, "full") for p in ("v2_medium_R1_beta05", "v2_medium_R1_wtplate")}
    if any(e5.values()):
        md += ["## E5. Price sensitivity and late WTP (medium R1)", "", HDR, SEP]
        md.append(f"| v2_medium_R1 (grid) | full | {fmt(vic(pre, 'v2_medium_R1', 'full'))}")
        for p, v in e5.items():
            md.append(f"| {p} | full | {fmt(v)}")
        md.append("")
        out["E5"] = e5

    # ---- §13 staircase: base market (X3), realistic elasticity (X2), realistic informed rival (X4)
    blocks = [
        ("X3. Base market (k = all): value of daily competitor prices and the deployable agent vs current practice",
         [f"v2_{t}_{r}_kall" for r in ("R1", "R0") for t in ("loose", "medium", "tight")], None),
        ("X2. Market elasticity -0.7 (+ late-WTP arm)",
         ["v2_medium_R1_x2", "v2_loose_R1_x2", "v2_medium_R0_x2", "v2_tight_R1_x2",
          "v2_medium_R1_x2late", "v2_loose_R1_x2late"], "x2"),
        ("X4. Realistic informed rival (noisy forecast, inventory-aware)",
         ["v2_medium_R1_kall_noisy", "v2_loose_R1_kall_noisy", "v2_medium_R1_kall_inv", "v2_loose_R1_kall_inv"], "x4"),
    ]
    s13 = {}
    for title, presets, tag in blocks:
        have = [p for p in presets if vic(exp, p, "lagged")]
        if not have:
            continue
        md += [f"## {title}", "",
               "| cell | VIC_lagged | two-level 95% CI | seeds | material | base-market VIC_lagged | "
               "lagged agent vs fixed best | vs pace rule | vs real NYC path | beats all three |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for p in have:
            v = vic(exp, p, "lagged")
            base_p = p.split("_x2")[0] + "_kall" if tag == "x2" else p.rsplit("_", 1)[0] if tag == "x4" else None
            b = vic(exp, base_p, "lagged") if base_p else {}
            pr = practical(exp, p, "lagged")
            md.append(f"| {p} | {v['vic']:+.1%} | [{v['ci2_lo']:+.1%}, {v['ci2_hi']:+.1%}] | {len(v['seeds'])}/{len(v['blind_seeds'])} | "
                      f"{'yes' if v['material'] else 'no'} | {(f'{b['vic']:+.1%}' if b else '—')} | {fmt_p(pr)} |")
            s13[p] = {"vic_lagged": v, "base_vic_lagged": b, "practical": pr}
        md.append("")
    if s13:
        out["section13"] = s13

    OUT_JSON.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
