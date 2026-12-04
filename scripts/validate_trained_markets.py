"""Validation of the trained markets (pre-registration §19; post-freeze, exploratory).

The §7 gate validated an all-rules market that no result comes from. This script checks the six
base markets of the results (k = all; R0/R1; 60/100/150 rooms) against the same NYC moments, with
the learner slot priced by the pace rule or by §14 lagged PPO (seed 0). Training mode, lagged regime,
nights 90000-90149.

Per (market, learner slot):
  - the 8 calibration moments (descriptive) and the 5 hold-out rows of §7 with their tolerances
    (scripts/validate_market.py: same empirical tape, same moment code);
  - a 6th descriptive row: the one-day comp-set pass-through on the daily simulated tape,
    dlog ~ comp_dlog_lag + own_dlog_lag + hotel + lead bucket, SE clustered by night (the comp set
    is the other three hotels, so night x pair fixed effects would leave only the mechanical
    leave-one-out variation; see Appendix A of the pre-registration).
Availability as in §7, except that the learner slot is unavailable only when sold out (the agent
posting the cap is a price, not a closure).

Output: HPC/results/validation/<preset>_<slot>.json; --summary writes HPC/results/validation/report.md
Usage : python scripts/validate_trained_markets.py --preset v2_medium_R1_kall --slot pace [--episodes 150]
        python scripts/validate_trained_markets.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_market as V  # noqa: E402

OUT = REPO / "HPC" / "results" / "validation"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
CKPT = Path(os.environ.get("REVPAR_VALID_CKPT", REPO / "checkpoints_hpc30"))
NYC = REPO / "data" / "results" / "nyc_competitor_response_2026-10-27.json"


def learner(preset: str, slot: str):
    from revpar.market.config import get_preset  # noqa: PLC0415
    if slot == "pace":
        from revpar.market.benchmark import bracket_policies  # noqa: PLC0415
        return bracket_policies(get_preset(preset, information_regime="blind"))[0]["Pace rule"]
    from revpar.market.benchmark import MarketRLPolicy  # noqa: PLC0415
    return MarketRLPolicy(str(CKPT / f"{preset}_lagged" / "best"))     # seed 0 has no _s suffix


def simulate(preset: str, slot: str, episodes: int, seed0: int = 90_000) -> tuple[pd.DataFrame, float]:
    """Daily tape (hotel, night, lead, price, available) of every hotel, and the mean occupancy."""
    from revpar.market.config import get_preset  # noqa: PLC0415
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from revpar.market.oracle import _price_to_action  # noqa: PLC0415
    env = CompetitiveHotelMarketEnv(get_preset(preset, information_regime="lagged"))
    pol = learner(preset, slot)
    rows, occ = [], []
    for e in range(episodes):
        obs, info = env.reset(seed=seed0 + e)
        pol.reset(obs, info)
        done = False
        while not done:
            lead = env.t
            p = pol.act(env, obs, info)
            obs, _, term, trunc, info = env.step(_price_to_action(env, p))
            done = term or trunc
            for i, name in enumerate(env.names):
                q = info["prices"][name]
                open_ = env.capacities[i] + info["sales"][name] > 0
                rows.append({"hotel": name, "night": f"e{e}", "lead": lead, "price": q,
                             "available": bool(open_ if i == env.learner_idx else open_ and q < env.mkt.price_max - 1e-6)})
        occ.append(float(np.mean([h["occupancy"] for h in env.episode_kpis()["hotels"].values()])))
    return pd.DataFrame(rows), float(np.mean(occ))


def passthrough(tape: pd.DataFrame) -> dict:
    """One-day comp-set pass-through on the daily simulated tape (NYC regression without pair FE)."""
    import statsmodels.formula.api as smf  # noqa: PLC0415
    av = tape[tape["available"]].sort_values(["hotel", "night", "lead"], ascending=[True, True, False]).copy()
    g = av.groupby(["hotel", "night"])
    av["prev"], av["prev_lead"] = g["price"].shift(1), g["lead"].shift(1)
    av = av[av["prev_lead"] == av["lead"] + 1].copy()                 # consecutive days only
    av["dlog"] = np.log(av["price"] / av["prev"])
    wide = av.pivot_table(index=["night", "lead"], columns="hotel", values="dlog")
    comp = []
    for h, n, l in zip(av["hotel"], av["night"], av["lead"]):
        row = wide.loc[(n, l)].drop(h).dropna()
        comp.append(float(row.median()) if len(row) >= 2 else np.nan)
    av["comp_dlog"] = comp
    av = av.sort_values(["hotel", "night", "lead"], ascending=[True, True, False])
    g = av.groupby(["hotel", "night"])
    av["own_dlog_lag"], av["comp_dlog_lag"] = g["dlog"].shift(1), g["comp_dlog"].shift(1)
    av["bucket"] = av["lead"].map(V.bucket)
    d = av.dropna(subset=["dlog", "own_dlog_lag", "comp_dlog_lag"]).reset_index(drop=True)
    groups = d["night"].astype("category").cat.codes.to_numpy()
    m = smf.ols("dlog ~ comp_dlog_lag + own_dlog_lag + C(hotel) + C(bucket)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    b, se = float(m.params["comp_dlog_lag"]), float(m.bse["comp_dlog_lag"])
    return {"b": b, "se": se, "ci95": [b - 1.96 * se, b + 1.96 * se], "n": int(m.nobs),
            "n_clusters": int(len(np.unique(groups)))}


def run(preset: str, slot: str, episodes: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    etape = V.empirical_tape()
    emp = V.moments_from_tape(etape, min_hotels_disp=15)
    emp["dispersion_by_bucket"] = V.matched_dispersion(etape)       # matched to the 4-hotel market, as §7
    daily, occ = simulate(preset, slot, episodes)
    sim = V.moments_from_tape(daily[daily["lead"].isin(V.GRID)], min_hotels_disp=4)
    hold = V.holdout_table(sim, emp)
    calib = [{"moment": k, "empirical": emp["changes"][k], "simulated": sim["changes"][k]} for k in V.CALIB_KEYS]
    out = {"preset": preset, "slot": slot, "episodes": episodes, "occupancy": occ,
           "calibration_moments": calib, "holdout_moments": hold,
           "holdout_passed": int(sum(r["pass"] for r in hold)), "passthrough": passthrough(daily)}
    f = OUT / f"{preset}_{slot}.json"
    f.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"{preset} {slot}: hold-out {out['holdout_passed']}/5, pass-through {out['passthrough']['b']:+.3f} "
          f"(se {out['passthrough']['se']:.3f}), occupancy {occ:.3f} -> {f}")
    return 0


def summary() -> int:
    nyc = json.loads(NYC.read_text(encoding="utf-8"))
    pr, mc = nyc["primary_lagged"]["coef"]["comp_dlog_lag"], nyc["lagged_market_control"]["coef"]["comp_dlog_lag"]
    out = ["# Validation of the trained markets (pre-registration §19)", "",
           "Hold-out rows of §7 (tolerances as there; a market passes with 4 of 5). Pass-through: one-day "
           "comp-set pass-through, simulated tape (no pair FE; comp set = the other three hotels).",
           f"NYC through 2026-10-27: primary {pr['b']:+.3f} [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}], "
           f"market control {mc['b']:+.3f} [{mc['ci95'][0]:+.3f}, {mc['ci95'][1]:+.3f}].", ""]
    rows = []
    for p in CELLS:
        for s in ["pace", "ppo"]:
            f = OUT / f"{p}_{s}.json"
            if f.exists():
                rows.append(json.loads(f.read_text(encoding="utf-8")))
    if not rows:
        print("no results"); return 1
    names = [r["moment"] for r in rows[0]["holdout_moments"]]
    out += ["| market | slot | " + " | ".join(f"H{i + 1}" for i in range(len(names))) + " | passed | verdict | pass-through [95% CI] | occupancy |",
            "|---|---|" + "---|" * len(names) + "---|---|---|---|"]
    for r in rows:
        cells = [f"{'✓' if h['pass'] else '✗'} {h['simulated']:.3f}" for h in r["holdout_moments"]]
        pt = r["passthrough"]
        out.append(f"| {r['preset'].replace('v2_', '').replace('_kall', '')} | {r['slot']} | " + " | ".join(cells)
                   + f" | {r['holdout_passed']}/5 | {'pass' if r['holdout_passed'] >= 4 else 'fail'} | "
                   f"{pt['b']:+.3f} [{pt['ci95'][0]:+.3f}, {pt['ci95'][1]:+.3f}] | {r['occupancy']:.3f} |")
    emp = rows[0]["holdout_moments"]
    out += ["", "Hold-out rows (empirical value; tolerance):", ""]
    out += [f"- H{i + 1}: {h['moment']} (NYC {h['empirical']:.3f}; {h['tolerance']})" for i, h in enumerate(emp)]
    out += ["", "Calibration moments (descriptive; NYC vs each market with the pace slot):", "",
            "| moment | NYC | " + " | ".join(r["preset"].replace("v2_", "").replace("_kall", "") for r in rows if r["slot"] == "pace") + " |",
            "|---|---|" + "---|" * sum(r["slot"] == "pace" for r in rows)]
    for k, c in enumerate(rows[0]["calibration_moments"]):
        out.append(f"| {c['moment']} | {c['empirical']:.3f} | "
                   + " | ".join(f"{r['calibration_moments'][k]['simulated']:.3f}" for r in rows if r["slot"] == "pace") + " |")
    (OUT / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")                   # ✓/✗ on a cp1252 Windows console
    print("\n".join(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset")
    ap.add_argument("--slot", choices=["pace", "ppo"])
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        return summary()
    if not (args.preset and args.slot):
        ap.error("--preset and --slot are required")
    return run(args.preset, args.slot, args.episodes)


if __name__ == "__main__":
    sys.exit(main())
