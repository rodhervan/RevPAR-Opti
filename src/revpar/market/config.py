"""Configuration surface of the competitive market framework.

Everything a user plugs in lives here. Distributions are specified as
tuples — ("uniform", a, b) or ("triangular", a, mode, b) — or as a callable
rng -> float, so any distribution can be introduced without touching the
framework (design doc §10).
"""

from __future__ import annotations

import numpy as np

from dataclasses import dataclass, field
from typing import Callable, Sequence

DistributionSpec = tuple | Callable  # ("uniform", a, b) | ("triangular", a, m, b) | rng -> float

# Logit price coefficient, sanity-calibrated from NYC comp-set price dispersion
# (scripts/calibrate_choice.py -> data/calibration/choice_model_params.json):
# beta_p = 1 / robust sigma of within-night cross-hotel prices (~$101), so a
# $100 premium multiplies choice odds by ~0.37. Scale choice, not an estimate.
CALIBRATED_BETA_PRICE = 0.0099


def spec_mean(spec: DistributionSpec) -> float:
    """Mean of a DistributionSpec (uniform, triangular, constant)."""
    kind = spec[0]
    if kind == "uniform":
        return 0.5 * (spec[1] + spec[2])
    if kind == "triangular":
        return (spec[1] + spec[2] + spec[3]) / 3.0
    if kind == "constant":
        return float(spec[1])
    raise ValueError(f"no closed-form mean for {spec!r}")


def sample(spec: DistributionSpec, rng) -> float:
    """Draw one value from a DistributionSpec."""
    if callable(spec):
        return float(spec(rng))
    kind = spec[0]
    if kind == "uniform":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "triangular":
        return float(rng.triangular(spec[1], spec[2], spec[3]))
    if kind == "constant":
        return float(spec[1])
    if kind == "lognormal":          # ("lognormal", median, sigma_log)
        return float(spec[1] * np.exp(spec[2] * rng.normal()))
    if kind == "loguniform":         # ("loguniform", a, b): log m uniform on [log a, log b] (§22)
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    raise ValueError(f"Unknown distribution spec: {spec!r}")


@dataclass(frozen=True)
class HotelConfig:
    """One hotel. behavior: 'learner' or a rule name from behaviors.REGISTRY."""

    name: str
    capacity: int = 100
    quality_tier: float = 1.0          # only used by the logit choice model
    unit_cost: float = 0.0             # variable cost per room sold (profit = (p - c) q)
    behavior: str = "learner"
    behavior_params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DemandConfig:
    """Market demand: arrivals per period, willingness-to-pay, choice model.

    episode_multiplier: a persistent demand level m drawn ONCE per episode
    (hidden from all hotels) that scales every period's arrivals — the
    latent state the learner must infer from its own sales
    (docs/rl_market_model.md §3). ("constant", 1.0) disables it.
    """

    arrivals: DistributionSpec = ("uniform", 5, 15)     # base customers per period
    episode_multiplier: DistributionSpec = ("constant", 1.0)
    wtp: DistributionSpec = ("uniform", 80.0, 400.0)    # willingness-to-pay
    # Headline choice model is LOGIT (differentiated competition; consistent
    # with observed coexistence of $120 and $900 hotels on the same nights).
    # "cheapest" (pure price-rank, Bertrand cascade) is the sharp-competition
    # robustness case — docs/market_framework_design.md §4.3.
    choice_model: str = "logit"                         # "logit" | "cheapest" | callable
    logit_beta_price: float = CALIBRATED_BETA_PRICE     # logit only
    logit_beta_quality: float = 1.0                     # logit only
    tier_wtp_scaling: float = 0.0                       # w * (1 + γ·tier)

    # ---- Demand v2 (all optional; None reproduces the v1 model exactly) ----
    # Lead-time arrival profile {bucket_label: share} (labels as in
    # demand.LEAD_BUCKET_LABELS). Base arrivals are redistributed over the
    # horizon by lead weight so the expected total per episode is unchanged.
    arrival_profile: dict | None = None
    # Evolving demand level: level_t = m * exp(x_t), x_{t+1} = rho x_t + sigma eps.
    level_ar1: tuple | None = None                      # (rho, sigma)
    # WTP distribution by lead bucket {label: DistributionSpec}; falls back to wtp.
    wtp_by_lead: dict | None = None
    # OTA sort-order effect: customers consider only the k cheapest affordable
    # hotels with inventory (None = all).
    consideration_k: int | None = None
    # §29 (advisor item O6): negative binomial (Poisson-gamma) arrivals with variance = phi x mean and the
    # same mean as the base draw (None = the base law: round(level x base draw), base uniform).
    arrival_dispersion: float | None = None


@dataclass(frozen=True)
class MarketConfig:
    horizon: int = 30                       # booking days per episode (t = T..1)
    price_min: float = 50.0
    price_max: float = 500.0
    information_regime: str = "lagged"      # "lagged" | "full" | "blind"
    reward_scale: float = 1.0               # agent reward = profit (p - unit_cost) * q * scale
    sales_history: int = 3                  # own-sales window W in the observation
    # ---- exploratory options (defaults reproduce the pre-registered grid) ----
    # Rival names whose prices the learner sees (None = all); hidden rivals are
    # zeroed and the median is taken over the visible ones (E2 decomposition).
    observe_rivals: tuple | None = None
    # Learner observes the true current demand level m_t in the median slot
    # (with the blind regime: the learned "knows demand" benchmark, E2).
    observe_level: bool = False
    # End the episode when the learner sells out (True, as trained). False keeps
    # simulating the rivals to the arrival date; the learner then posts its last
    # price and sells nothing (untruncated agent-vs-rivals replay, E4).
    end_on_learner_sellout: bool = True
    # Fixed-customer evaluation mode (pre-registration §15): separate random streams per
    # night for the demand path, for each period's customers and for each rival, so the
    # customers of a night do not depend on the prices posted. Evaluation and the
    # clairvoyant planner only; training and every earlier result use False.
    crn: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    hotels: Sequence[HotelConfig]
    demand: DemandConfig = DemandConfig()
    market: MarketConfig = MarketConfig()

    def __post_init__(self):
        learners = [h for h in self.hotels if h.behavior == "learner"]
        if len(learners) > 1:
            raise ValueError("v1 supports exactly one learner slot (or none for ZI runs)")


# ---------------------------------------------------------------------------
# Shipped presets (design doc §10)
# ---------------------------------------------------------------------------

def preset_uniform_basic() -> ExperimentConfig:
    """4 hotels, all-uniform distributions — the minimal default market.

    Episode demand multiplier ~ U(0.7, 1.3): a hidden per-episode demand
    level the learner must infer (weak/strong nights).
    """
    return ExperimentConfig(
        hotels=[
            HotelConfig("learner", capacity=100, behavior="learner"),
            HotelConfig("pace", capacity=100, behavior="pace",
                        behavior_params={"delta": 0.10}),
            HotelConfig("matcher", capacity=100, behavior="matcher",
                        behavior_params={"offset": 0.0}),
            HotelConfig("random", capacity=100, behavior="zi_random"),
        ],
        demand=DemandConfig(episode_multiplier=("uniform", 0.7, 1.3)),
    )


def preset_triangular_market() -> ExperimentConfig:
    """Triangular arrivals and WTP; heterogeneous capacities."""
    return ExperimentConfig(
        hotels=[
            HotelConfig("learner", capacity=120, behavior="learner"),
            HotelConfig("budget", capacity=80, quality_tier=0.5, behavior="cost_plus",
                        behavior_params={"cost": 60.0, "markup": 0.5}),
            HotelConfig("pace", capacity=150, behavior="pace",
                        behavior_params={"delta": 0.08}),
            HotelConfig("undercut", capacity=100, behavior="undercutter",
                        behavior_params={"delta": 10.0}),
        ],
        demand=DemandConfig(
            arrivals=("triangular", 4, 10, 20),
            episode_multiplier=("triangular", 0.6, 1.0, 1.6),
            wtp=("triangular", 80.0, 200.0, 450.0),
        ),
    )


def preset_memoryless() -> ExperimentConfig:
    """Learner vs tape-independent competitors (fixed / cost_plus / random):
    the roster for which an EXACT informed DP ceiling exists (oracle.py)."""
    return ExperimentConfig(
        hotels=[
            HotelConfig("learner", capacity=100, behavior="learner"),
            HotelConfig("fixed", capacity=100, behavior="fixed",
                        behavior_params={"price": 260.0}),
            HotelConfig("costplus", capacity=100, behavior="cost_plus",
                        behavior_params={"cost": 120.0, "markup": 0.6}),
            HotelConfig("zi", capacity=100, behavior="zi_random"),
        ],
        demand=DemandConfig(episode_multiplier=("uniform", 0.7, 1.3)),
        market=MarketConfig(horizon=30),
    )


# ---------------------------------------------------------------- Demand v2
# Calibrated NYC preset family (docs/preregistration_stage2.md §5-§6).
# Free parameters marked CALIBRATE are set by scripts/validate_market.py
# against data/calibration/nyc_market_moments.json and then frozen here.
V2_UNIT_COST = 40.0
V2_TIGHTNESS = {"loose": 150, "medium": 100, "tight": 60}
V2_ARRIVAL_PROFILE = {   # 119k City Hotel lead-time shares (demand_parameters.json)
    "0-1": 0.0568, "2-3": 0.0262, "4-7": 0.0452, "8-14": 0.0574,
    "15-30": 0.1012, "31-60": 0.1512, "61-90": 0.1133, "90+": 0.4486,
}
V2_RESORT_PROFILE = {    # 119k Resort Hotel (Algarve) shares: books much later; X5 test markets only
    "0-1": 0.1174, "2-3": 0.0428, "4-7": 0.0583, "8-14": 0.0609,
    "15-30": 0.0983, "31-60": 0.1275, "61-90": 0.0925, "90+": 0.4024,
}
# WTP by lead bucket: lognormal fitted to City Hotel ADR p10/p50/p90 per bucket
# (wtp_by_lead.json), median rescaled by V2_WTP_SCALE to NYC price levels.
# Median is flat across leads; the upper tail is thicker inside 30 days.
V2_WTP_SCALE = 3.0                       # NYC best-rate median (~300) / City Hotel median (~100)
V2_WTP_LOG_SIGMA = {"0-1": 0.355, "2-3": 0.369, "4-7": 0.366, "8-14": 0.346,
                    "15-30": 0.352, "31-60": 0.349, "61-90": 0.321, "90+": 0.327}
V2_WTP_MEDIAN_REL = {"0-1": 1.003, "2-3": 1.003, "4-7": 1.000, "8-14": 1.040,
                     "15-30": 1.071, "31-60": 0.990, "61-90": 1.000, "90+": 0.990}
# FROZEN 2026-09-21 by scripts/validate_market.py --calibrate --draws 120 --episodes 150 --seed 2026
# (data/calibration/market_v2_params.json; calibration distance 9.9; all-rules occupancy 0.831).
V2_BASE_ARRIVALS = ("uniform", 8 * 1.142, 24 * 1.142)   # arrival scale solved for occupancy 0.841
V2_AR1 = (0.9, 0.026)                    # sigma calibrated (weakly identified; see pre-registration deviations)
V2_SIGMA_HI = 0.15                       # a-priori "volatile market" arm for H4 (2*sigma_hat is indistinguishable)
V2_SHOCKS = {"promo_prob": 0.029, "promo_depth": 0.25, "close_prob": 0.024, "stickiness": 0.053}
V2_PACE_DELTA = 0.047
V2_OCC_TARGET = 0.841                    # NYC 2025 occupancy anchor; pace rules budget to it
V2_PACE_PARAMS = {"curve_profile": V2_ARRIVAL_PROFILE, "target_occ": V2_OCC_TARGET}


def v2_wtp_by_lead(scale: float = V2_WTP_SCALE) -> dict:
    return {b: ("lognormal", 100.0 * scale * V2_WTP_MEDIAN_REL[b], V2_WTP_LOG_SIGMA[b])
            for b in V2_WTP_LOG_SIGMA}


def preset_v2(tightness: str = "medium", roster: str = "R1",
              sigma: float | None = None, consideration_k: int | None = 3,
              beta_price: float = CALIBRATED_BETA_PRICE,
              late_wtp_mult: float = 1.0, wtp_sigma_mult: float = 1.0,
              arrival_scale: float = 1.0, rms_params: dict | None = None,
              curve: str = "city", wtp_scale: float | None = None,
              matcher_adjust: float = 1.0) -> ExperimentConfig:
    """Demand v2 calibrated market. roster R0 = uninformed (pace/matcher/zi),
    R1 = informed RMS + shocked pace + matcher. sigma overrides the AR(1)
    volatility (0 -> constant level as in v1). consideration_k, beta_price and
    late_wtp_mult (WTP median multiplier at leads <= 7) are the exploratory
    sensitivity knobs; wtp_sigma_mult (every bucket's WTP log-sigma) and arrival_scale
    (base arrivals) build the X2 market (pre-registration §13). Defaults are the frozen
    values."""
    cap = V2_TIGHTNESS[tightness]
    c = V2_UNIT_COST
    ws = V2_WTP_SCALE if wtp_scale is None else wtp_scale   # §29 (advisor O2.3): price-level factor
    profile = V2_RESORT_PROFILE if curve == "resort" else V2_ARRIVAL_PROFILE
    pace_params = {"curve_profile": profile, "target_occ": V2_OCC_TARGET}   # rivals know their own curve
    if roster == "R0":
        rivals = [
            HotelConfig("pace", capacity=cap, unit_cost=c, behavior="pace",
                        behavior_params={"delta": V2_PACE_DELTA, **pace_params}),
            HotelConfig("matcher", capacity=cap, unit_cost=c, behavior="matcher",
                        behavior_params={"offset": 0.0}),
            HotelConfig("random", capacity=cap, unit_cost=c, behavior="zi_random"),
        ]
    elif roster == "R1":
        rivals = [
            HotelConfig("rms", capacity=cap, unit_cost=c, behavior="informed_rms",
                        behavior_params={"anchor": 100.0 * ws, "kappa": 1.0,
                                         "noise_sd": 0.15, **(rms_params or {})}),
            HotelConfig("shocked_pace", capacity=cap, unit_cost=c, behavior="shocked",
                        behavior_params={"base": "pace",
                                         "base_params": {"delta": V2_PACE_DELTA, **pace_params},
                                         **V2_SHOCKS}),
            HotelConfig("matcher", capacity=cap, unit_cost=c, behavior="matcher",
                        behavior_params={"offset": 0.0,      # §29 (advisor O1.1): partial adjustment
                                         **({"adjust": matcher_adjust} if matcher_adjust < 1.0 else {})}),
        ]
    else:
        raise ValueError(f"unknown roster {roster!r}")
    rho, sig = V2_AR1
    if sigma is not None:
        sig = sigma
    wtp_by_lead = v2_wtp_by_lead(ws)
    if wtp_sigma_mult != 1.0:
        wtp_by_lead = {b: (s[0], s[1], s[2] * wtp_sigma_mult) for b, s in wtp_by_lead.items()}
    if late_wtp_mult != 1.0:
        wtp_by_lead = {b: (s[0], s[1] * late_wtp_mult, s[2]) if b in LATE_BUCKETS else s
                       for b, s in wtp_by_lead.items()}
    return ExperimentConfig(
        hotels=[HotelConfig("learner", capacity=cap, unit_cost=c, behavior="learner")] + rivals,
        demand=DemandConfig(
            arrivals=(V2_BASE_ARRIVALS[0], V2_BASE_ARRIVALS[1] * arrival_scale,
                      V2_BASE_ARRIVALS[2] * arrival_scale),
            episode_multiplier=("uniform", 0.7, 1.3),
            wtp=("lognormal", 100.0 * ws, 0.35),
            logit_beta_price=beta_price,
            arrival_profile=profile,
            level_ar1=(rho, sig) if sig > 0 else None,
            wtp_by_lead=wtp_by_lead,
            consideration_k=consideration_k,
        ),
    )


LATE_BUCKETS = ("0-1", "2-3", "4-7")     # leads <= 7 days
# X2 market (pre-registration §13), solved by scripts/calibrate_x2.py on 2026-10-01:
# market elasticity -0.70 at 275 (exact; target -0.7), all-rules occupancy 0.838 (target 0.841).
X2_WTP_SIGMA_MULT = 2.97
X2_ARRIVAL_SCALE = 1.093
# e38 market (pre-registration §26), solved by scripts/calibrate_x2.py --target -0.383 on 2026-11-14:
# market elasticity -0.383 (the 119k within-night estimate), all-rules occupancy 0.845 (target 0.841).
E38_WTP_SIGMA_MULT = 5.64
E38_ARRIVAL_SCALE = 1.144
# Price-level factor markets (§29, advisor O2.3), solved by scripts/calibrate_wtp_scale.py on 2026-11-23
# (data/calibration/wtp_scale_params.json): all-rules occupancy 0.834 (2.5) and 0.833 (3.5); 0.833 at factor 3.
WTP25_ARRIVAL_SCALE = 0.985
WTP35_ARRIVAL_SCALE = 0.996
# Low-reaction informed markets (§29, advisor O1.1), solved by scripts/calibrate_matcher_adjust.py on 2026-11-23
# (data/calibration/matcher_adjust_params.json): one-day comp-set pass-through 0.055 (100 rooms) and 0.047 (150
# rooms) with the pace rule in the learner slot; NYC 0.047. Full matching gives 0.30-0.33.
LOWREACT_ADJUST = {"medium": 0.053, "loose": 0.045}
# Combined market (§29, 2026-11-27): low reaction AND an inventory-managing informed rival; adjust re-solved in
# that market (scripts/calibrate_matcher_adjust.py --inv, data/calibration/matcher_adjust_inv_params.json):
# pass-through 0.043 (100 rooms) and 0.054 (150 rooms).
LRINV_ADJUST = {"medium": 0.061, "loose": 0.006}


def _v2_presets() -> dict:
    out = {}
    for tight in V2_TIGHTNESS:
        for roster in ("R0", "R1"):
            out[f"v2_{tight}_{roster}"] = (lambda t=tight, r=roster: preset_v2(t, r))
    out["v2_medium_R1_sigma0"] = lambda: preset_v2("medium", "R1", sigma=0.0)
    out["v2_medium_R1_sigmahi"] = lambda: preset_v2("medium", "R1", sigma=V2_SIGMA_HI)
    # ---- exploratory (post-grid; docs/preregistration_stage2.md §12) ----
    for tight in V2_TIGHTNESS:                                   # E1: no consideration cutoff
        for roster in ("R0", "R1"):
            out[f"v2_{tight}_{roster}_kall"] = (
                lambda t=tight, r=roster: preset_v2(t, r, consideration_k=None))
    out["v2_medium_R0_sigma0"] = lambda: preset_v2("medium", "R0", sigma=0.0)       # E3: H1 cell
    out["v2_medium_R1_beta05"] = lambda: preset_v2(                                 # E5a
        "medium", "R1", beta_price=0.5 * CALIBRATED_BETA_PRICE)
    out["v2_medium_R1_wtplate"] = lambda: preset_v2("medium", "R1", late_wtp_mult=1.15)  # E5b
    # X2 (§13): k = all, market elasticity -0.7 (data/calibration/x2_params.json)
    x2 = {"consideration_k": None, "wtp_sigma_mult": X2_WTP_SIGMA_MULT, "arrival_scale": X2_ARRIVAL_SCALE}
    for tight, roster in (("medium", "R1"), ("loose", "R1"), ("medium", "R0"), ("tight", "R1")):
        out[f"v2_{tight}_{roster}_x2"] = lambda t=tight, r=roster: preset_v2(t, r, **x2)
    for tight in ("medium", "loose"):
        out[f"v2_{tight}_R1_x2late"] = lambda t=tight: preset_v2(t, "R1", late_wtp_mult=1.15, **x2)
    # e38 (§26): k = all, market elasticity -0.383 (data/calibration/e38_params.json), all six markets
    e38 = {"consideration_k": None, "wtp_sigma_mult": E38_WTP_SIGMA_MULT, "arrival_scale": E38_ARRIVAL_SCALE}
    for tight in V2_TIGHTNESS:
        for roster in ("R0", "R1"):
            out[f"v2_{tight}_{roster}_e38"] = lambda t=tight, r=roster: preset_v2(t, r, **e38)
    # X5 (§13): out-of-distribution test markets (Resort Hotel booking curve), k = all
    out["v2_medium_R1_resort"] = lambda: preset_v2("medium", "R1", consideration_k=None, curve="resort")
    out["v2_loose_R0_resort"] = lambda: preset_v2("loose", "R0", consideration_k=None, curve="resort")
    # X4 (§13): realistic informed rival, k = all
    x4 = {"noisy": {"noise_sd": 0.30, "smoothing": 0.3},
          "inv": {"curve_profile": V2_ARRIVAL_PROFILE, "target_occ": V2_OCC_TARGET}}
    for tight in ("medium", "loose"):
        for var, rp in x4.items():
            out[f"v2_{tight}_R1_kall_{var}"] = (
                lambda t=tight, rp=rp: preset_v2(t, "R1", consideration_k=None, rms_params=rp))
    # §29 (2026-11-22, advisor review O1.2 and O2.2): one factor at a time around the informed k = all markets
    # (defaults: noise_sd 0.15, smoothing 0.3, beta = CALIBRATED_BETA_PRICE; X4 `noisy` is noise_sd 0.30)
    sens = {"nu05": {"rms_params": {"noise_sd": 0.05}},
            "th01": {"rms_params": {"smoothing": 0.1}},
            "th06": {"rms_params": {"smoothing": 0.6}},
            "bhalf": {"beta_price": 0.5 * CALIBRATED_BETA_PRICE},
            "b2": {"beta_price": 2.0 * CALIBRATED_BETA_PRICE}}
    for tight in ("medium", "loose"):
        for var, kw in sens.items():
            out[f"v2_{tight}_R1_kall_{var}"] = (
                lambda t=tight, kw=kw: preset_v2(t, "R1", consideration_k=None, **kw))
    # §29 addition of 2026-11-29 (advisor item O1.2): the four corners of signal noise x smoothing
    for tight in ("medium", "loose"):
        for nu, nlab in ((0.05, "nu05"), (0.30, "nu30")):
            for th, tlab in ((0.1, "th01"), (0.6, "th06")):
                out[f"v2_{tight}_R1_kall_{nlab}{tlab}"] = (lambda t=tight, nu=nu, th=th: preset_v2(
                    t, "R1", consideration_k=None, rms_params={"noise_sd": nu, "smoothing": th}))
    # §29 (advisor item O2.3): price-level factor 2.5 and 3.5 instead of 3 (WTP medians and the informed rival's
    # anchor), arrivals re-solved for all-rules occupancy 0.841 (scripts/calibrate_wtp_scale.py, 2026-11-23)
    for tight in ("medium", "loose"):
        for var, (f, sc) in {"w25": (2.5, WTP25_ARRIVAL_SCALE), "w35": (3.5, WTP35_ARRIVAL_SCALE)}.items():
            out[f"v2_{tight}_R1_kall_{var}"] = (lambda t=tight, f=f, sc=sc: preset_v2(
                t, "R1", consideration_k=None, wtp_scale=f, arrival_scale=sc))
    # §29 (advisor item O1.1): the matcher moves only part of the way to the lagged median each day, solved for
    # the NYC one-day pass-through (scripts/calibrate_matcher_adjust.py, 2026-11-23)
    for tight, adj in LOWREACT_ADJUST.items():
        out[f"v2_{tight}_R1_kall_lowreact"] = (lambda t=tight, a=adj: preset_v2(
            t, "R1", consideration_k=None, matcher_adjust=a))
    for tight, adj in LRINV_ADJUST.items():
        out[f"v2_{tight}_R1_kall_lrinv"] = (lambda t=tight, a=adj: preset_v2(
            t, "R1", consideration_k=None, matcher_adjust=a,
            rms_params={"curve_profile": V2_ARRIVAL_PROFILE, "target_occ": V2_OCC_TARGET}))
    # §29 (advisor item O6): negative binomial arrivals, var = 1.18 x mean (City Hotel parties counted once,
    # scripts/arrival_dispersion.py), same mean; informed 100 and 150 rooms, k = all
    for tight in ("medium", "loose"):
        out[f"v2_{tight}_R1_kall_nb"] = (lambda t=tight: _nb(preset_v2(t, "R1", consideration_k=None)))
    # §22 (2026-11-04, exploratory): the k = all base markets with a wider night demand level,
    # log-uniform on [0.5, 2.0] instead of U(0.7, 1.3); everything else unchanged.
    for tight in V2_TIGHTNESS:
        for roster in ("R0", "R1"):
            out[f"v2_{tight}_{roster}_kall_wide"] = (lambda t=tight, r=roster: _wide(
                preset_v2(t, r, consideration_k=None)))
    return out


NB_DISPERSION = 1.18


def _nb(cfg: "ExperimentConfig") -> "ExperimentConfig":
    from dataclasses import replace
    return replace(cfg, demand=replace(cfg.demand, arrival_dispersion=NB_DISPERSION))


def _wide(cfg: "ExperimentConfig") -> "ExperimentConfig":
    from dataclasses import replace
    return replace(cfg, demand=replace(cfg.demand, episode_multiplier=WIDE_LEVEL))


WIDE_LEVEL = ("loguniform", 0.5, 2.0)


# Exploratory observation regimes (E2): name -> (base regime, MarketConfig overrides).
# "full"/"lagged"/"blind" are the pre-registered regimes and need no entry.
EXPLORE_REGIMES = {
    "rms_only": ("full", {"observe_rivals": ("rms",)}),
    "no_rms": ("full", {"observe_rivals": ("shocked_pace", "matcher")}),
    "oracle": ("blind", {"observe_level": True}),
}
REGIMES = ("blind", "lagged", "full", *EXPLORE_REGIMES)


PRESETS = {
    "memoryless": preset_memoryless,     # exact DP ceiling available
    "reactive": preset_uniform_basic,    # pace / matcher / zi -> rollout benchmark
    "triangular": preset_triangular_market,
    **_v2_presets(),
}


def get_preset(name: str, information_regime: str | None = None,
               reward_scale: float | None = None) -> ExperimentConfig:
    """Named preset with optional market overrides (regime, reward scale)."""
    from dataclasses import replace
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; available: {sorted(PRESETS)}")
    cfg = PRESETS[name]()
    mk = cfg.market
    if information_regime in EXPLORE_REGIMES:
        base, overrides = EXPLORE_REGIMES[information_regime]
        mk = replace(mk, information_regime=base, **overrides)
    elif information_regime is not None:
        mk = replace(mk, information_regime=information_regime)
    if reward_scale is not None:
        mk = replace(mk, reward_scale=reward_scale)
    return replace(cfg, market=mk)
