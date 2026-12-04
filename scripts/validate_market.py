"""Demand v2 market-layer validation gate (docs/preregistration_stage2.md §7).

Simulates the calibrated market with RULE-BASED hotels only and computes the
same competitor-dynamics moments as scripts/analyze_market_moments.py on the
simulated price tape, observed on the same lead grid as the snapshots that fit
inside the 30-day booking window (leads 30/14/7/3/1). The empirical moments are
recomputed on that same restricted grid so both sides are comparable.

Two modes:
  --calibrate   random search over the free parameters (promotion prob, closure
                prob, stickiness, pace delta, AR(1) sigma), each with the arrival
                scale solved so that all-rules market occupancy hits the NYC
                anchor; minimizes distance on the CALIBRATION moments only.
  (default)     evaluate the parameters in config.py (or a params JSON) and
                report calibration and HOLD-OUT moments with pass/fail.

Outputs data/calibration/market_v2_validation.json (and market_v2_params.json
with --calibrate).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from revpar.market.config import (V2_AR1, V2_BASE_ARRIVALS, V2_PACE_DELTA, V2_PACE_PARAMS,
                                  V2_SHOCKS, V2_TIGHTNESS, preset_v2)
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.calibration import snapshot_files

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "market_v2_validation.json"
PARAMS_OUT = REPO / "data" / "calibration" / "market_v2_params.json"
GRID = [30, 14, 7, 3, 1]                 # observation leads inside the horizon
OCC_TARGET = 0.841                       # NYC 2025 occupancy anchor
LEAD_BUCKETS = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 45)]
MIN_HEALTHY = 50                         # hotels returned for a snapshot-day x lead to trust absences
N_MATCH = 4                              # simulated market size; empirical dispersion matched by subsampling
MATCH_DRAWS = 25


def bucket(lead: int) -> str:
    for lo, hi in LEAD_BUCKETS:
        if lo <= lead <= hi:
            return f"{lo}-{hi}"
    return "45+"


# --------------------------------------------------------------------------- #
#  Shared moment calculator: tape = rows (hotel, night, lead, price, available)
# --------------------------------------------------------------------------- #

def matched_dispersion(tape: pd.DataFrame, n: int = N_MATCH, draws: int = MATCH_DRAWS, seed: int = 0) -> dict:
    """Within-night IQR/median inside COMP SETS of n price-similar hotels
    (hotels ranked by overall median price and cut into consecutive groups of n),
    so a homogeneous n-hotel simulated market is compared with real comp sets
    rather than with random draws that mix budget and luxury hotels. `draws`
    random rank offsets vary the grouping."""
    rng = np.random.default_rng(seed)
    av = tape[tape["available"]].assign(bucket=lambda d: d["lead"].map(bucket))
    rank = av.groupby("hotel")["price"].median().sort_values().index.tolist()
    out = {}
    for b, grp in av.groupby("bucket"):
        vals = []
        wide = grp.pivot_table(index=["night", "lead"], columns="hotel", values="price")
        for _ in range(draws):
            off = int(rng.integers(0, n))
            groups = [rank[i:i + n] for i in range(off, len(rank) - n + 1, n)]
            for gset in groups:
                cols = [h for h in gset if h in wide.columns]
                if len(cols) < n:
                    continue
                sub = wide[cols].dropna()
                if len(sub) == 0:
                    continue
                q75, q25, med = sub.quantile(0.75, axis=1), sub.quantile(0.25, axis=1), sub.median(axis=1)
                vals.extend(((q75 - q25) / med).tolist())
        if vals:
            out[b] = {"n_samples": len(vals), "iqr_over_median": float(np.median(vals))}
    return out


def moments_from_tape(tape: pd.DataFrame, min_hotels_disp: int) -> dict:
    av = tape[tape["available"]].sort_values(["hotel", "night", "lead"], ascending=[True, True, False])
    g = av.groupby(["hotel", "night"])
    av = av.assign(prev=g["price"].shift(1), prev_lead=g["lead"].shift(1)).dropna(subset=["prev"])
    av["pct"] = av["price"] / av["prev"] - 1.0
    av["dlog_day"] = np.log(av["price"] / av["prev"]) / (av["prev_lead"] - av["lead"]).clip(lower=1)
    av["bucket"] = av["lead"].map(bucket)
    changes = {
        "n_pairs": int(len(av)),
        "share_unchanged": float((av["pct"].abs() < 0.005).mean()),
        "pct_q05": float(av["pct"].quantile(0.05)), "pct_q25": float(av["pct"].quantile(0.25)),
        "pct_q50": float(av["pct"].quantile(0.50)), "pct_q75": float(av["pct"].quantile(0.75)),
        "pct_q95": float(av["pct"].quantile(0.95)),
        "share_drop_gt20": float((av["pct"] < -0.20).mean()),
        "share_rise_gt20": float((av["pct"] > 0.20).mean()),
        "abs_dlog_per_day_median": float(av["dlog_day"].abs().median()),
    }
    by_bucket = {b: {"n": int(len(grp)), "median_pct": float(grp["pct"].median()),
                     "share_up": float((grp["pct"] > 0.005).mean())}
                 for b, grp in av.groupby("bucket")}
    # dispersion: within-night IQR / median across available hotels at each lead
    disp = {}
    for b, grp in tape[tape["available"]].assign(bucket=lambda d: d["lead"].map(bucket)).groupby("bucket"):
        per = grp.groupby(["night", "lead"])["price"].agg(
            lambda s: (s.quantile(0.75) - s.quantile(0.25)) / s.median() if len(s) >= min_hotels_disp else np.nan
        ).dropna()
        if len(per):
            disp[b] = {"n_nights": int(len(per)), "iqr_over_median": float(per.median())}
    # sell-out / closure proxy: available at lead >= 7, never available at lead <= 3
    st = tape.groupby(["hotel", "night"]).apply(
        lambda d: pd.Series({"early": bool(d.loc[d["lead"] >= 7, "available"].any()),
                             "late_obs": bool((d["lead"] <= 3).any()),
                             "late": bool(d.loc[d["lead"] <= 3, "available"].any())}),
        include_groups=False)
    st = st[st["early"] & st["late_obs"]]
    sellout = float((~st["late"]).mean()) if len(st) else float("nan")
    return {"changes": changes, "direction_by_bucket": by_bucket,
            "dispersion_by_bucket": disp, "sellout_share": sellout}


# --------------------------------------------------------------------------- #
#  Empirical tape on the restricted grid
# --------------------------------------------------------------------------- #

def empirical_tape() -> pd.DataFrame:
    files = snapshot_files(REPO)   # frozen cutoff, revpar.market.calibration
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df[df["city"] == "NYC"].copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"]); df["stay_date"] = pd.to_datetime(df["stay_date"])
    best = df.groupby(["hotel_key", "stay_date", "snapshot_date"])["nightly_rate"].min().reset_index()
    best["lead"] = (best["stay_date"] - best["snapshot_date"]).dt.days
    best = best[best["lead"].isin(GRID)]
    # A missing hotel at a grid lead counts as UNAVAILABLE (sold out / closed) only
    # when that snapshot-day x lead fetch was healthy (>= MIN_HEALTHY hotels
    # returned); otherwise the observation is simply absent (API failure).
    healthy = best.groupby(["snapshot_date", "lead"])["hotel_key"].nunique()
    healthy = set(healthy[healthy >= MIN_HEALTHY].index)
    rows = []
    for (h, d), grp in best.groupby(["hotel_key", "stay_date"]):
        seen = dict(zip(grp["lead"], grp["nightly_rate"]))
        for L in GRID:
            snap = d - pd.Timedelta(days=L)
            if (snap, L) not in healthy:
                continue
            rows.append({"hotel": h, "night": d.strftime("%Y%m%d"), "lead": L,
                         "price": seen.get(L, np.nan), "available": L in seen})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  Simulated tape
# --------------------------------------------------------------------------- #

def validation_config(promo_prob, close_prob, stickiness, delta, sigma, arrivals_scale, **preset_kw):
    """All-rules market: the learner slot is a second shocked pace hotel. preset_kw go to preset_v2 (§29)."""
    cfg = preset_v2("medium", "R1", sigma=sigma, **preset_kw)
    shocks = {"promo_prob": promo_prob, "promo_depth": V2_SHOCKS["promo_depth"],
              "close_prob": close_prob, "stickiness": stickiness}
    pace_params = {"delta": delta, **V2_PACE_PARAMS}
    hotels = []
    for h in cfg.hotels:
        if h.behavior == "learner":
            hotels.append(replace(h, name="pace2", behavior="shocked",
                                  behavior_params={"base": "pace", "base_params": pace_params, **shocks}))
        elif h.behavior == "shocked":
            hotels.append(replace(h, behavior_params={"base": "pace", "base_params": pace_params, **shocks}))
        elif h.behavior == "matcher":
            hotels.append(replace(h, behavior="shocked",
                                  behavior_params={"base": "matcher", "base_params": {"offset": 0.0}, **shocks}))
        else:
            hotels.append(h)
    lo, hi = V2_BASE_ARRIVALS[1] * arrivals_scale, V2_BASE_ARRIVALS[2] * arrivals_scale
    return replace(cfg, hotels=hotels, demand=replace(cfg.demand, arrivals=("uniform", lo, hi)))


def simulate_tape(cfg, episodes: int, seed0: int = 90_000):
    env = CompetitiveHotelMarketEnv(cfg)
    rows, occ = [], []
    for e in range(episodes):
        env.reset(seed=seed0 + e)
        done = False
        while not done:
            lead = env.t
            _, _, term, trunc, info = env.step(np.zeros(1, dtype=np.float32))
            done = term or trunc
            if lead in GRID:
                for i, name in enumerate(env.names):
                    p = info["prices"][name]
                    available = env.capacities[i] + info["sales"][name] > 0 and p < env.mkt.price_max - 1e-6
                    rows.append({"hotel": name, "night": f"e{e}", "lead": lead,
                                 "price": p, "available": bool(available)})
        k = env.episode_kpis()
        occ.append(float(np.mean([h["occupancy"] for h in k["hotels"].values()])))
    return pd.DataFrame(rows), float(np.nanmean(occ))


def solve_arrival_scale(params, episodes=60):
    """Bisection on the arrival scale so that market occupancy hits OCC_TARGET."""
    lo, hi = 0.3, 4.0
    for _ in range(9):
        mid = (lo + hi) / 2
        _, occ = simulate_tape(validation_config(**params, arrivals_scale=mid), episodes)
        if occ < OCC_TARGET:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


CALIB_KEYS = ["share_unchanged", "pct_q05", "pct_q25", "pct_q50", "pct_q75", "pct_q95",
              "share_drop_gt20", "share_rise_gt20"]


def calib_distance(sim: dict, emp: dict) -> float:
    d = 0.0
    for k in CALIB_KEYS:
        scale = 0.05 if k.startswith("pct") else 0.03
        d += ((sim["changes"][k] - emp["changes"][k]) / scale) ** 2
    return float(d)


def holdout_table(sim: dict, emp: dict) -> list[dict]:
    def disp(m, b):
        return m["dispersion_by_bucket"].get(b, {}).get("iqr_over_median", float("nan"))
    def dirn(m, b, key):
        return m["direction_by_bucket"].get(b, {}).get(key, float("nan"))
    mid_sim = disp(sim, "11-20"); near_sim = disp(sim, "0-2")
    late_sim = np.nanmedian([dirn(sim, b, "median_pct") for b in ("6-10", "3-5", "0-2")])
    late_emp = np.nanmedian([dirn(emp, b, "median_pct") for b in ("6-10", "3-5", "0-2")])
    mid_emp = disp(emp, "11-20")
    rows = [
        {"moment": "IQR/median, leads 11-20 (mid-window, matched N=4)", "empirical": mid_emp,
         "simulated": mid_sim, "tolerance": "within 35% of matched empirical",
         "pass": abs(mid_sim - mid_emp) <= 0.35 * mid_emp},
        {"moment": "IQR/median, leads 0-2 vs mid-window", "empirical": disp(emp, "0-2"),
         "simulated": near_sim, "tolerance": "higher than mid-window", "pass": near_sim > mid_sim},
        {"moment": "share of increases, pair ending at lead 14 (11-20 bucket)",
         "empirical": dirn(emp, "11-20", "share_up"), "simulated": dirn(sim, "11-20", "share_up"),
         "tolerance": "0.50 to 0.70", "pass": 0.50 <= dirn(sim, "11-20", "share_up") <= 0.70},
        {"moment": "median pct change inside 10 days", "empirical": float(late_emp),
         "simulated": float(late_sim), "tolerance": "-0.05 to 0.02", "pass": -0.05 <= late_sim <= 0.02},
        {"moment": "sell-out / closure share", "empirical": emp["sellout_share"],
         "simulated": sim["sellout_share"], "tolerance": "0.02 to 0.10 (re-based, see preregistration deviations)",
         "pass": 0.02 <= sim["sellout_share"] <= 0.10},
    ]
    for r in rows:
        r["pass"] = bool(r["pass"]) if not (isinstance(r["simulated"], float) and np.isnan(r["simulated"])) else False
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--draws", type=int, default=120)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--params", type=str, default=None, help="JSON with promo_prob, close_prob, stickiness, delta, sigma, arrivals_scale")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    etape = empirical_tape()
    emp = moments_from_tape(etape, min_hotels_disp=15)
    emp["dispersion_full_n"] = emp["dispersion_by_bucket"]
    emp["dispersion_by_bucket"] = matched_dispersion(etape)      # matched to the 4-hotel simulated market
    print("EMPIRICAL (grid 30/14/7/3/1):", json.dumps(emp["changes"], indent=None), "sellout", round(emp["sellout_share"], 3))

    if args.calibrate:
        rng = np.random.default_rng(args.seed)
        best = None
        for i in range(args.draws):
            params = {"promo_prob": float(rng.uniform(0.0, 0.15)), "close_prob": float(rng.uniform(0.0, 0.06)),
                      "stickiness": float(rng.uniform(0.0, 0.10)), "delta": float(rng.uniform(0.03, 0.20)),
                      "sigma": float(rng.uniform(0.0, 0.30))}
            scale = solve_arrival_scale(params, episodes=40)
            tape, occ = simulate_tape(validation_config(**params, arrivals_scale=scale), args.episodes)
            sim = moments_from_tape(tape, min_hotels_disp=4)
            d = calib_distance(sim, emp)
            if best is None or d < best[0]:
                best = (d, {**params, "arrivals_scale": scale}, sim, occ)
                print(f"  draw {i:3d}: dist {d:8.1f}  occ {occ:.3f}  {json.dumps({k: round(v, 3) for k, v in best[1].items()})}")
        d, params, sim, occ = best
        PARAMS_OUT.write_text(json.dumps({"params": params, "calibration_distance": d, "occupancy": occ,
                                          "calibration_keys": CALIB_KEYS, "draws": args.draws,
                                          "episodes": args.episodes, "seed": args.seed}, indent=2), encoding="utf-8")
        print(f"saved -> {PARAMS_OUT}")
    else:
        if args.params:
            params = json.loads(Path(args.params).read_text(encoding="utf-8"))["params"]
        else:
            params = {"promo_prob": V2_SHOCKS["promo_prob"], "close_prob": V2_SHOCKS["close_prob"],
                      "stickiness": V2_SHOCKS.get("stickiness", 0.0), "delta": V2_PACE_DELTA,
                      "sigma": V2_AR1[1], "arrivals_scale": 1.0}
        tape, occ = simulate_tape(validation_config(**params), args.episodes)
        sim = moments_from_tape(tape, min_hotels_disp=4)

    hold = holdout_table(sim, emp)
    # diagnostic (not a gate criterion): sell-out share and occupancy by tightness at the calibrated parameters
    by_tight = {}
    for tight, cap in V2_TIGHTNESS.items():
        c = validation_config(**params)
        c = replace(c, hotels=[replace(h, capacity=cap) for h in c.hotels])
        tp, oc = simulate_tape(c, 120)
        by_tight[tight] = {"capacity": cap, "occupancy": oc, "sellout_share": moments_from_tape(tp, 4)["sellout_share"]}
    print("sell-out share by tightness:", json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in by_tight.items()}))
    calib = [{"moment": k, "empirical": emp["changes"][k], "simulated": sim["changes"][k]} for k in CALIB_KEYS]
    out = {"params": params, "occupancy_all_rules": occ, "occupancy_target": OCC_TARGET,
           "sellout_by_tightness": by_tight,
           "calibration_moments": calib, "holdout_moments": hold,
           "gate_pass": all(r["pass"] for r in hold),
           "empirical": emp, "simulated": sim,
           "note": "empirical dispersion uses nights with >= 15 hotels; simulated markets have 4 hotels, so IQR/median levels are not strictly comparable (the direction toward arrival is)"}
    OUT.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print("\nCALIBRATION MOMENTS")
    for r in calib:
        print(f"  {r['moment']:>24}: emp {r['empirical']:7.3f}  sim {r['simulated']:7.3f}")
    print("HOLD-OUT MOMENTS")
    for r in hold:
        print(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['moment']:<58} emp {r['empirical']:6.3f}  sim {r['simulated']:6.3f}  ({r['tolerance']})")
    print(f"occupancy (all rules) {occ:.3f}  target {OCC_TARGET}   GATE: {'PASS' if out['gate_pass'] else 'FAIL'}")
    print(f"saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
