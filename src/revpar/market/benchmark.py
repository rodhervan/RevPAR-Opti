"""Stage-2 benchmark bracket, RL checkpoint adapter, and behavioral probes.

Everything a learned policy is reported against lives here so training,
bracket computation, and evaluation share one definition
(docs/rl_market_model.md §8).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .behaviors import REGISTRY
from .config import ExperimentConfig
from .env import CompetitiveHotelMarketEnv
from .oracle import (
    FixedPricePolicy,
    InformedDPOracle,
    InformedRolloutOracle,
    _learner_index,
    _price_to_action,
    evaluate,
    is_memoryless_roster,
)


class RuleInSlotPolicy:
    """Run a menagerie rule in the learner slot (reset/act interface)."""

    def __init__(self, name: str, params: dict | None = None):
        self.name, self.params = name, params or {}
        self.beh = None

    def reset(self, obs, info):
        self.beh = None

    def act(self, env, obs, info) -> float:
        if self.beh is None:
            self.beh = REGISTRY[self.name](env.np_random, env.mkt.price_min,
                                           env.mkt.price_max, **self.params)
        return float(self.beh.price(env._own(env.learner_idx), env._public()))


class MarketRLPolicy:
    """Greedy policy from an RLlib checkpoint trained on the market env.

    Lazy-imports ray/torch. Uses the mean components of the action
    distribution inputs only (never the full [mean, log_std] vector).
    Recurrent modules (use_lstm) carry their state through the night and
    start each night from the initial state. Discrete modules (a price grid,
    revpar.market.wrappers.DiscretePriceEnv) take the arg-max price.
    """

    def __init__(self, checkpoint_path: str):
        import torch  # noqa: PLC0415
        from gymnasium import spaces  # noqa: PLC0415
        from ray.rllib.core.rl_module import RLModule  # noqa: PLC0415

        root = Path(checkpoint_path).resolve()
        nested = root / "learner_group" / "learner" / "rl_module" / "default_policy"
        self.module = RLModule.from_checkpoint(str(nested if nested.is_dir() else root))
        self._torch = torch
        self.stateful = bool(self.module.is_stateful())
        self.discrete = isinstance(self.module.action_space, spaces.Discrete)
        # SAC/TQC: squashed Gaussian, the greedy action is tanh(mean) (action space [-1, 1])
        dist_cls = self.module.get_inference_action_dist_cls()
        self.squashed = "Squashed" in getattr(dist_cls, "__name__", "")
        self._state = None

    def reset(self, obs, info):
        if self.stateful:
            import tree  # noqa: PLC0415  (dm-tree, a ray dependency)
            torch = self._torch
            self._state = tree.map_structure(lambda v: torch.as_tensor(np.asarray(v))[None],
                                             self.module.get_initial_state())

    def act(self, env, obs, info) -> float:
        torch = self._torch
        x = torch.from_numpy(np.asarray(obs)[None].astype(np.float32))
        batch = {"obs": x[:, None] if self.stateful else x}   # recurrent: [batch, time, ...]
        if self.stateful:
            batch["state_in"] = self._state
        with torch.no_grad():
            out = self.module.forward_inference(batch)
        if self.stateful:
            self._state = out["state_out"]
        lo, hi = env.mkt.price_min, env.mkt.price_max
        if self.discrete:   # DQN returns the greedy action itself; others return logits
            i = (int(out["actions"].reshape(-1)[0]) if "actions" in out
                 else int(np.argmax(out["action_dist_inputs"].reshape(-1).cpu().numpy())))
            return lo + i * (hi - lo) / (self.module.action_space.n - 1)
        dist = out["action_dist_inputs"].reshape(1, -1)[0].cpu().numpy()
        a = float(np.tanh(dist[0]) if self.squashed else np.clip(dist[0], -1.0, 1.0))  # mean of the 1-D Gaussian
        return lo + 0.5 * (a + 1.0) * (hi - lo)


def bracket_policies(cfg: ExperimentConfig, rollout_kwargs: dict | None = None,
                     dp_kwargs: dict | None = None) -> tuple[dict, str, bool]:
    """Floor, rule baselines, and the ceiling/benchmark for this roster.

    Returns (policies, ceiling_label, ceiling_is_proven).
    """
    env = CompetitiveHotelMarketEnv(cfg)
    env.reset(seed=0)
    if is_memoryless_roster(env):
        ceiling = InformedDPOracle(cfg, **(dp_kwargs or {"mc_samples": 200, "ce_episodes": 20}))
        label, proven = "InformedDP (ceiling)", True
    else:
        ceiling = InformedRolloutOracle(cfg, **(rollout_kwargs or {"rollouts": 12}))
        label, proven = "InformedRollout (benchmark)", False
    # rival pace parameters (Demand v2 presets carry a booking curve and budget)
    pace_params = {"delta": 0.10}
    for h in cfg.hotels:
        if h.behavior == "pace":
            pace_params = dict(h.behavior_params)
        elif h.behavior == "shocked" and h.behavior_params.get("base") == "pace":
            pace_params = dict(h.behavior_params.get("base_params", {}))
    search_seeds = [4242 + i for i in range(40)]      # disjoint from evaluation seeds
    best_fixed = FixedPricePolicy.best_of_grid(cfg, search_seeds)
    policies = {
        "ZI (floor)": RuleInSlotPolicy("zi_random"),
        "Fixed $200": FixedPricePolicy(200.0),
        "Fixed $260": FixedPricePolicy(260.0),
        f"Fixed best (${best_fixed.price:.0f})": best_fixed,
        "Pace rule": RuleInSlotPolicy("pace", pace_params),
        "Matcher rule": RuleInSlotPolicy("matcher"),
        "Undercutter rule": RuleInSlotPolicy("undercutter", {"delta": 10.0}),
        "Empirical replay": EmpiricalReplayPolicy.from_grid(cfg, search_seeds),
        label: ceiling,
    }
    return policies, label, proven


class EmpiricalReplayPolicy:
    """What real NYC hotels visibly do: the median within-hotel-stay relative
    price path by lead (best OTA rate at lead L divided by the same hotel-stay's
    rate at lead 30; data/snapshots, 2,479 hotel-stays), interpolated in log
    space over the 30-day window and scaled by a base price chosen by grid
    search on seeds disjoint from evaluation. A pre-registered baseline: if the
    learner cannot beat the empirical path, that is a finding.
    """

    # lead -> median relative price (scripts/analyze_market_moments companion query, 2026-09-21)
    PATH = {30: 1.000, 14: 1.031, 7: 1.013, 3: 1.088, 1: 1.030}

    def __init__(self, base: float, horizon: int = 30):
        leads = np.array(sorted(self.PATH), dtype=float)
        logs = np.log([self.PATH[int(k)] for k in leads])
        self.rel = {t: float(np.exp(np.interp(t, leads, logs))) for t in range(1, horizon + 1)}
        self.base = float(base)

    @classmethod
    def from_grid(cls, cfg: ExperimentConfig, seeds: list[int], grid=None) -> "EmpiricalReplayPolicy":
        mk = cfg.market
        grid = grid if grid is not None else np.linspace(mk.price_min + 50, mk.price_max - 50, 9)
        scores = {float(b): evaluate(cfg, cls(float(b), mk.horizon), seeds)["profit_mean"] for b in grid}
        return cls(max(scores, key=scores.get), mk.horizon)

    def reset(self, obs, info):
        pass

    def act(self, env, obs, info) -> float:
        return self.base * self.rel.get(env.t, 1.0)


# --------------------------------------------------------------------------- #
#  Behavioral probes — did the agent learn what we claim? (doc §8)
# --------------------------------------------------------------------------- #

def probe_policy(cfg: ExperimentConfig, policy, seeds: list[int]) -> dict:
    """Roll the policy out and measure:
    - scarcity_slope: OLS slope of price on own capacity fraction, controlling
      for time fraction (negative => prices up as inventory depletes)
    - responsiveness: corr(Δ own price, Δ lagged market median)
    - demand_sensitivity: corr(price, hidden episode multiplier) at t = T/2
      (positive => it infers strong nights and prices them higher)
    - price_vs_market: mean(own price − lagged market median)
    """
    env = CompetitiveHotelMarketEnv(cfg)
    li = _learner_index(cfg)
    rows = []          # (t_frac, cap_frac, price, lag_median, m)
    dprice, dmedian = [], []
    mid_prices, mids_m = [], []
    for s in seeds:
        obs, info = env.reset(seed=s)
        policy.reset(obs, info)
        m = info["episode_multiplier"]
        prev_price = prev_median = None
        done = False
        while not done:
            lag = [p for j, p in enumerate(env.last_prices) if j != li]
            median = float(np.median(lag)) if lag else float("nan")
            cap_frac = env.capacities[li] / max(1, cfg.hotels[li].capacity)
            t_frac = env.t / cfg.market.horizon
            price = policy.act(env, obs, info)
            rows.append((t_frac, cap_frac, price, median, m))
            if prev_price is not None:
                dprice.append(price - prev_price)
                dmedian.append(median - prev_median)
            if env.t == cfg.market.horizon // 2:
                mid_prices.append(price)
                mids_m.append(m)
            prev_price, prev_median = price, median
            obs, _, done, _, info = env.step(_price_to_action(env, price))
    R = np.asarray(rows, dtype=float)
    X = np.column_stack([np.ones(len(R)), R[:, 1], R[:, 0]])   # const, cap_frac, t_frac
    beta = np.linalg.lstsq(X, R[:, 2], rcond=None)[0]

    def corr(a, b):
        a, b = np.asarray(a), np.asarray(b)
        if len(a) < 3 or a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    return {
        "scarcity_slope": float(beta[1]),
        "responsiveness": corr(dprice, dmedian),
        "demand_sensitivity": corr(mid_prices, mids_m),
        "price_vs_market": float(np.nanmean(R[:, 2] - R[:, 3])),
        "mean_price": float(R[:, 2].mean()),
        "price_std_within": float(R[:, 2].std()),
    }
