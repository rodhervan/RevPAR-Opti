"""Planning policies for the learner slot (pre-registration §17).

Classical revenue-management policies, each in two information versions:

  informed   knows the market model and the night's current demand level (the hidden
             multiplier m and its AR(1) state), but not the future customers or shocks;
  realistic  knows the market model but estimates the demand level from its own sales
             (LevelFilter, a particle filter on m and the AR(1) state).

Both simulate the rivals with their true rules and states (a generous view of competitor
information; see §17). Policies (all re-decide every period):

  Myopic    the price that maximises this period's expected profit, ignoring that a room
            sold today cannot be sold later (no opportunity cost of capacity);
  DLP       re-solved deterministic LP (bid-price logic): expected demand per price for every
            remaining period, rivals held at their current prices, capacity constraint;
            post this period's LP price (Gallego & van Ryzin 1994; Cooper 2002);
  SAA       rolling-horizon stochastic programme by sample average approximation: plans
            "price p1 now, then p2 until arrival" are scored on simulated futures (with
            the rivals' reactions), the best p1 is posted and the plan is re-made next period.

`branch` copies the environment and re-seeds every random generator in the copy, so a
simulated future never uses the night's real customers or shocks.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.optimize import linprog

from .config import ExperimentConfig, sample
from .demand import allocate_period_crn

BRANCH_OFFSET = 1_000_000_000      # scenario seeds never coincide with evaluation-night seeds


# ---------------------------------------------------------------- simulated futures

def _generators(obj, seen: dict, depth: int = 0) -> None:
    if depth > 4 or id(obj) in seen:
        return
    if isinstance(obj, np.random.Generator):
        seen[id(obj)] = obj
        return
    if isinstance(obj, dict):
        items = obj.values()
    elif isinstance(obj, (list, tuple)):
        items = obj
    elif hasattr(obj, "__dict__") and not isinstance(obj, (ExperimentConfig, type)):
        items = vars(obj).values()
    else:
        return
    for v in items:
        _generators(v, seen, depth + 1)


def branch(env, seed: int, level: tuple[float, float] | None = None):
    """Copy of `env` whose future randomness is fresh (seeded by `seed`).

    `level` = (m, x) replaces the hidden demand level (realistic planners pass a sample
    from their filter; informed planners pass the true one or None)."""
    c = copy.deepcopy(env)
    gens: dict = {}
    _generators(c.__dict__, gens)
    for k, g in enumerate(gens.values()):
        g.bit_generator.state = np.random.PCG64([BRANCH_OFFSET + seed, k]).state
    if c.mkt.crn:
        c._crn_base = BRANCH_OFFSET + seed
    if level is not None:
        m, x = level
        c.episode_multiplier, c._level_x = float(m), float(x)
        c.current_level = max(0.05, c.episode_multiplier * float(np.exp(c._level_x)))
    return c


def _true_level(env) -> tuple[float, float]:
    return float(env.episode_multiplier), float(env._level_x)


# ---------------------------------------------------------------- demand level filter

class LevelFilter:
    """Particle filter on the hidden demand level from the learner's own sales.

    Arrivals scale with the level, so given the posted prices the learner's expected sales
    are about level x mu(prices); mu is estimated by simulating one period at level 1.
    The likelihood of the observed sales is Poisson with that mean."""

    def __init__(self, cfg: ExperimentConfig, seed: int, n: int = 400, sims: int = 48):
        self.cfg, self.n, self.sims = cfg, n, sims
        self.rng = np.random.default_rng([BRANCH_OFFSET + 7, seed])
        self.m = np.array([max(0.0, sample(cfg.demand.episode_multiplier, self.rng)) for _ in range(n)])
        self.x = np.zeros(n)
        self.w = np.full(n, 1.0 / n)

    def level(self) -> np.ndarray:
        return np.maximum(0.05, self.m * np.exp(self.x))

    def update(self, prices, capacities, lead: int, horizon: int, li: int, sold: int,
               extra_logl=None) -> None:
        """Condition on the learner's sales in the period just played, then step the AR(1).
        `extra_logl(levels) -> array` adds evidence from other observations (§17.3: rival prices)."""
        d = self.cfg.demand
        big = [10_000] * len(prices)                 # demand, not capacity-censored sales
        mu = np.mean([allocate_period_crn(d, prices, big, _tiers(self.cfg), np.random.default_rng([BRANCH_OFFSET + 11, lead, s]),
                                          multiplier=1.0, lead=lead, horizon=horizon)[0][li] for s in range(self.sims)])
        lam = np.maximum(1e-6, self.level() * mu)
        if capacities[li] > sold:                    # not sold out: sales = demand
            logl = sold * np.log(lam) - lam
        else:                                        # sold out: demand >= sales
            from scipy.stats import poisson
            logl = np.log(np.maximum(1e-300, poisson.sf(sold - 1, lam)))
        if extra_logl is not None:
            logl = logl + extra_logl(self.level())
        lw = np.log(self.w) + logl
        self.w = np.exp(lw - lw.max())
        self.w /= self.w.sum()
        if 1.0 / np.sum(self.w ** 2) < self.n / 2:   # resample
            idx = self.rng.choice(self.n, self.n, p=self.w)
            self.m, self.x, self.w = self.m[idx], self.x[idx], np.full(self.n, 1.0 / self.n)
        if d.level_ar1 is not None:
            rho, sigma = d.level_ar1
            self.x = rho * self.x + sigma * self.rng.normal(size=self.n)

    def draw(self, k: int) -> list[tuple[float, float]]:
        idx = self.rng.choice(self.n, k, p=self.w)
        return [(float(self.m[i]), float(self.x[i])) for i in idx]

    def mean_level(self) -> float:
        return float(np.sum(self.w * self.level()))


def _tiers(cfg: ExperimentConfig) -> list:
    return [h.quality_tier for h in cfg.hotels]


# ---------------------------------------------------------------- estimated competitors (§17.1)

class RivalModel:
    """Each rival's price as a linear function of what a rate shopper shows (yesterday's and
    the day before's prices of every hotel) and days to arrival, with the empirical
    distribution of its surprises (promotions, closures, private pace moves). Fitted on
    simulated history the hotel could have collected: `nights` past nights of the same
    market, the hotel itself pricing by a random walk. Rival occupancy is not observed; the
    planner uses each rival's average remaining rooms by days to arrival (comp-set
    statistics such as STR reports provide)."""

    _cache: dict = {}

    @classmethod
    def get(cls, cfg: ExperimentConfig, level_feature: bool = False) -> "RivalModel":
        from dataclasses import replace  # noqa: PLC0415
        m = replace(cfg.market, crn=False, reward_scale=1.0)
        key = repr((m, cfg.demand, cfg.hotels, level_feature))   # the market's definition
        if key not in cls._cache:
            cls._cache[key] = cls(cfg, level_feature=level_feature)
        return cls._cache[key]

    def __init__(self, cfg: ExperimentConfig, nights: int = 3000, seed0: int = 50_000,
                 level_feature: bool = False):
        # level_feature (§17.3): log demand level as an extra regressor (past nights' levels
        # estimated ex post; the true historical level is used, which favours the planner)
        self.level_feature = level_feature
        from dataclasses import replace  # noqa: PLC0415
        from .env import CompetitiveHotelMarketEnv  # noqa: PLC0415

        c = replace(cfg, market=replace(cfg.market, crn=False))
        env = CompetitiveHotelMarketEnv(c)
        self.lo, self.hi, self.H = c.market.price_min, c.market.price_max, c.market.horizon
        self.li = env.learner_idx
        self.rivals = [j for j in range(env.n) if j != self.li]
        rows = {j: ([], []) for j in self.rivals}
        caps = {j: np.zeros(self.H + 1) for j in self.rivals}
        posted_sum = {j: np.zeros(self.H + 1) for j in self.rivals}   # §29 blind planner: mean price by lead
        rng = np.random.default_rng([BRANCH_OFFSET + 13])
        for n in range(nights):
            env.reset(seed=seed0 + n)
            p_own, prev = float(rng.uniform(150, 400)), list(env.last_prices)
            done = False
            while not done:
                last, t, lvl = list(env.last_prices), env.t, env.current_level
                for j in self.rivals:
                    caps[j][t] += env.capacities[j]
                p_own = float(np.clip(p_own + rng.normal(0, 25), self.lo, self.hi))
                a = np.array([2 * (p_own - self.lo) / (self.hi - self.lo) - 1], dtype=np.float32)
                _, _, done, _, info = env.step(a)
                posted = [info["prices"][nm] for nm in env.names]
                for j in self.rivals:
                    rows[j][0].append(self.features(j, last, prev, t, lvl))
                    rows[j][1].append(posted[j])
                    posted_sum[j][t] += posted[j]
                prev = last
        self.coef, self.resid, self.r2 = {}, {}, {}
        for j in self.rivals:
            X, y = np.array(rows[j][0]), np.array(rows[j][1])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ b
            self.coef[j], self.resid[j] = b, e
            self.r2[j] = 1 - e.var() / y.var()
        self.cap_hat = {j: caps[j] / nights for j in self.rivals}   # mean remaining rooms by lead
        self.p_hat = {j: posted_sum[j] / nights for j in self.rivals}  # mean posted price by lead (blind view)
        # robust residual scale for the rival-price likelihood (§17.3): MAD x 1.4826
        self.scale = {j: max(1.0, 1.4826 * float(np.median(np.abs(self.resid[j] - np.median(self.resid[j])))))
                      for j in self.rivals}

    def features(self, j: int, last, prev, t: int, level: float = 1.0) -> list[float]:
        others = [last[k] for k in range(len(last)) if k != j]
        sc = 1.0 / (self.hi - self.lo)
        f = [1.0, last[j] * sc, prev[j] * sc, float(np.median(others)) * sc, last[self.li] * sc,
             t / self.H, (t / self.H) * last[j] * sc, float(last[j] >= self.hi - 1e-6)]
        if self.level_feature:
            f.append(float(np.log(max(level, 0.05))))
        return f

    def mean(self, j: int, last, prev, t: int, level: float = 1.0) -> float:
        return float(np.clip(np.dot(self.coef[j], self.features(j, last, prev, t, level)), self.lo, self.hi))

    def sample(self, j: int, last, prev, t: int, rng, level: float = 1.0) -> float:
        e = self.resid[j][int(rng.integers(len(self.resid[j])))]
        return float(np.clip(np.dot(self.coef[j], self.features(j, last, prev, t, level)) + e, self.lo, self.hi))

    def price_logl(self, observed, last, prev, t: int, levels: np.ndarray) -> np.ndarray:
        """Log-likelihood of the rivals' posted prices for each candidate demand level (§17.3).
        Huber-type: Gaussian within 2 robust scales, linear beyond (promotions and closures
        are heavy-tailed surprises, not evidence about demand)."""
        assert self.level_feature
        out = np.zeros(len(levels))
        logl = np.log(np.maximum(levels, 0.05))
        for j in self.rivals:
            base = np.dot(self.coef[j][:-1], self.features(j, last, prev, t)[:-1])
            mu = np.clip(base + self.coef[j][-1] * logl, self.lo, self.hi)
            z = np.abs(observed[j] - mu) / self.scale[j]
            out -= np.where(z <= 2.0, 0.5 * z ** 2, 2.0 * z - 2.0)
        return out

    def capacity(self, j: int, t: int, true_cap: int) -> int:
        if true_cap <= 0:                       # a closed (sold-out) rival is visible on the shopper
            return 0
        return max(1, int(round(self.cap_hat[j][t])))


class ModelRival:
    """Behavior that prices a rival with the RivalModel (used inside fair simulated futures)."""

    def __init__(self, model: RivalModel, j: int, names: list[str], rng, prev: list[float]):
        self.model, self.j, self.names, self.rng, self.prev = model, j, names, rng, list(prev)

    def price(self, own, public) -> float:
        last = [public["prices"][nm] for nm in self.names]
        p = self.model.sample(self.j, last, self.prev, own["t"], self.rng, own.get("demand_level", 1.0))
        self.prev = last
        return p


def branch_fair(env, seed: int, level: tuple[float, float], model: RivalModel, prev: list[float]):
    """Simulated future with estimated rivals: their rules, today's prices and their remaining
    rooms are replaced by the RivalModel; the demand level by the filter's sample."""
    c = branch(env, seed, level)
    for j in list(c.behaviors):
        c.behaviors[j] = ModelRival(model, j, c.names, np.random.default_rng([BRANCH_OFFSET + seed, 50, j]), prev)
        c.capacities[j] = model.capacity(j, c.t, env.capacities[j])
    last = list(env.last_prices)
    rng = np.random.default_rng([BRANCH_OFFSET + seed, 51])
    pend = list(last)
    for j in c.behaviors:
        pend[j] = model.sample(j, last, prev, c.t, rng, c.current_level)
    c._pending_comp_prices = pend
    return c


class ModelRivalMarketEnv:
    """§17.2 training market: the true market with every rival priced by the fitted RivalModel
    (the fair planners' knowledge of the rivals). Built lazily so the import stays cheap."""

    def __new__(cls, cfg: ExperimentConfig):
        from .env import CompetitiveHotelMarketEnv  # noqa: PLC0415

        class _Env(CompetitiveHotelMarketEnv):
            def __init__(self, c):
                super().__init__(c)
                self._model = RivalModel.get(c)

            def reset(self, seed=None, options=None):
                obs, info = super().reset(seed=seed, options=options)
                rng = np.random.default_rng(int(self.np_random.integers(2 ** 31)))
                for j in list(self.behaviors):
                    self.behaviors[j] = ModelRival(self._model, j, self.names, rng, list(self.last_prices))
                self._pending_comp_prices = self._decide_competitor_prices()
                obs_prices = (self._pending_comp_prices
                              if self.mkt.information_regime == "full" else self.last_prices)
                return self._obs(obs_prices), info

        return _Env(cfg)


# ---------------------------------------------------------------- policies

class _Planner:
    name = "planner"

    INFO_ES = {"informed": "informado", "realistic": "realista", "fair": "justo", "blind": "ciego"}

    def __init__(self, cfg: ExperimentConfig, info: str, scenarios: int, seed: int = 0):
        assert info in self.INFO_ES
        self.cfg, self.info, self.S, self.seed = cfg, info, scenarios, seed
        self.label = f"{self.name} ({self.INFO_ES[info]})"
        # fair (§17.1): estimated rivals, yesterday's rival prices only, rival occupancy unknown
        self.model = (RivalModel.get(cfg, level_feature=self.riv)
                      if info in ("fair", "blind") and cfg is not None else None)
        # blind (§29, advisor item R1.3): sees no rival price at all; rivals are forecast by their
        # average posted price and remaining rooms by days to arrival (from the same simulated history)

    riv = False        # §17.3: the demand filter also reads the rivals' posted prices

    night = 0          # set by the evaluator before reset: seeds the simulated futures

    def reset(self, obs, info) -> None:
        self.filter = (LevelFilter(self.cfg, self.seed * 1_000_003 + self.night)
                       if self.info in ("realistic", "fair", "blind") else None)
        self.prev = None
        self.seen = None          # rival prices seen the day before (rate-shopper history)
        self.prev_prices = None

    def market_view(self, env) -> tuple[list[float], list[int]]:
        """Rival prices for this period and capacities, as this planner may know them."""
        if self.model is None:
            return list(env._pending_comp_prices), list(env.capacities)
        if self.info == "blind":
            return self._blind_view(env, env.t)
        last = list(env.last_prices)
        prices = list(last)
        caps = list(env.capacities)
        lvl = self.mean_level(env)
        for j in self.model.rivals:
            prices[j] = self.model.mean(j, last, self.prev_prices, env.t, lvl)
            caps[j] = self.model.capacity(j, env.t, env.capacities[j])
        return prices, caps

    def _blind_view(self, env, t: int) -> tuple[list[float], list[int]]:
        li = env.learner_idx
        prices = [float(env.last_prices[li])] * env.n
        caps = [10_000] * env.n
        caps[li] = env.capacities[li]
        for j in self.model.rivals:
            prices[j] = float(self.model.p_hat[j][t])
            caps[j] = max(1, int(round(self.model.cap_hat[j][t])))
        return prices, caps

    def _observe(self, env) -> None:
        """Realistic: condition the filter on what the hotel saw in the last period."""
        if self.filter is None or self.prev is None:
            return
        li = env.learner_idx
        if self.info == "blind":                      # own price and sales only; rivals at their lead averages
            prices, caps = self._blind_view(env, self.prev)
            caps[li] = env.capacities[li] + env.last_sales[li]
            self.filter.update(prices, caps, self.prev, env.mkt.horizon, li, env.last_sales[li])
            return
        caps_before = [c + s for c, s in zip(env.capacities, env.last_sales)]
        extra = None
        if self.riv and self.model is not None:      # rival prices posted in that period
            seen, prev_p, t_prev, posted = self.seen, self.prev_prices, self.prev, list(env.last_prices)
            extra = lambda levels: self.model.price_logl(posted, seen, prev_p, t_prev, levels)  # noqa: E731
        self.filter.update(env.last_prices, caps_before, self.prev, env.mkt.horizon, li, env.last_sales[li],
                           extra_logl=extra)

    def levels(self, env, k: int) -> list[tuple[float, float]]:
        return [_true_level(env)] * k if self.filter is None else self.filter.draw(k)

    def mean_level(self, env) -> float:
        return env.current_level if self.filter is None else self.filter.mean_level()

    def act(self, env, obs, info) -> float:
        self._observe(env)
        self.prev = env.t
        self.prev_prices = self.seen if self.seen is not None else list(env.last_prices)
        self.seen = list(env.last_prices)
        return float(np.clip(self.decide(env), env.mkt.price_min, env.mkt.price_max))

    def decide(self, env) -> float:  # pragma: no cover
        raise NotImplementedError


def _period_sales(env, price: float, level: float, scenario: int, lead: int, prices=None, caps=None) -> int:
    """Learner sales in one simulated period at `price` (rivals at their committed prices)."""
    p = list(env._pending_comp_prices if prices is None else prices)
    li = env.learner_idx
    p[li] = price
    sales, _, _ = allocate_period_crn(env.cfg.demand, p, env.capacities if caps is None else caps, env.tiers,
                                      np.random.default_rng([BRANCH_OFFSET + 3, scenario, lead]),
                                      multiplier=level, lead=lead, horizon=env.mkt.horizon)
    return sales[li]


class Myopic(_Planner):
    name = "miope"

    def __init__(self, cfg, info, scenarios: int = 50, seed: int = 0):
        super().__init__(cfg, info, scenarios, seed)

    def decide(self, env) -> float:
        grid = np.arange(env.mkt.price_min, env.mkt.price_max + 1e-9, 10.0)
        cost = env.hotels[env.learner_idx].unit_cost
        lv = self.levels(env, self.S)
        prices, caps = self.market_view(env)
        best, best_p = -np.inf, grid[0]
        for p in grid:
            val = np.mean([(p - cost) * _period_sales(env, p, max(0.05, m * np.exp(x)), s, env.t, prices, caps)
                           for s, (m, x) in enumerate(lv)])
            if val > best:
                best, best_p = val, p
        return float(best_p)


class DLP(_Planner):
    """Re-solved pricing DLP. The first period's price mix is posted as its mean (§17.1); §29 (advisor item O4)
    adds the top-weight price or a draw from the mix, 100 and 200 demand streams, and logs every first-period mix
    in `diag` as [days to arrival, prices with positive weight, top weight]."""
    name = "DLP"
    post = "mean"

    def __init__(self, cfg, info, scenarios: int = 20, seed: int = 0):
        super().__init__(cfg, info, scenarios, seed)

    def reset(self, obs, info) -> None:
        super().reset(obs, info)
        self.diag = []

    def decide(self, env) -> float:
        grid = np.arange(env.mkt.price_min, env.mkt.price_max + 1e-9, 25.0)
        cost = env.hotels[env.learner_idx].unit_cost
        level = self.mean_level(env)
        leads = list(range(env.t, 0, -1))
        big = [10_000] * env.n
        li = env.learner_idx
        D = np.zeros((len(leads), len(grid)))     # expected demand per remaining period and price
        rivals_now, _ = self.market_view(env)
        for a, lead in enumerate(leads):
            for b, p in enumerate(grid):
                pr = list(rivals_now)
                pr[li] = p
                D[a, b] = np.mean([allocate_period_crn(env.cfg.demand, pr, big, env.tiers,
                                                       np.random.default_rng([BRANCH_OFFSET + 5, s, lead]),
                                                       multiplier=level, lead=lead, horizon=env.mkt.horizon)[0][li]
                                   for s in range(self.S)])
        T, K = D.shape
        c = -((grid - cost)[None, :] * D).ravel()                 # maximise profit
        A_eq = np.kron(np.eye(T), np.ones((1, K)))                 # one price mix per period
        res = linprog(c, A_ub=D.ravel()[None, :], b_ub=[env.capacities[li]], A_eq=A_eq, b_eq=np.ones(T),
                      bounds=(0, None), method="highs")
        if not res.success:
            return float(env.last_prices[li])
        x0 = res.x[:K]
        w = np.maximum(x0, 0.0) / max(1e-9, x0.sum())
        self.diag.append([int(env.t), int((w > 1e-6).sum()), round(float(w.max()), 4)])
        if self.post == "top":
            return float(grid[int(np.argmax(w))])
        if self.post == "draw":
            rng = np.random.default_rng([BRANCH_OFFSET + 13, self.night, env.t])
            return float(rng.choice(grid, p=w / w.sum()))
        return float(np.dot(x0, grid) / max(1e-9, x0.sum()))


class DLPTop(DLP):
    name = "DLP-top"
    post = "top"


class DLPDraw(DLP):
    name = "DLP-draw"
    post = "draw"


class DLP100(DLP):
    name = "DLP100"

    def __init__(self, cfg, info, scenarios: int = 100, seed: int = 0):
        super().__init__(cfg, info, scenarios, seed)


class DLP200(DLP):
    name = "DLP200"

    def __init__(self, cfg, info, scenarios: int = 200, seed: int = 0):
        super().__init__(cfg, info, scenarios, seed)


class SAA(_Planner):
    name = "SAA"

    def __init__(self, cfg, info, scenarios: int = 20, seed: int = 0, step: float = 25.0):
        super().__init__(cfg, info, scenarios, seed)
        self.step = step

    def _score(self, bases, p1: float, p2: float) -> float:
        tot = 0.0
        for b in bases:
            e = copy.deepcopy(b)
            done, first = False, True
            while not done:
                price = p1 if first else p2
                first = False
                a = np.array([2.0 * (price - e.mkt.price_min) / (e.mkt.price_max - e.mkt.price_min) - 1.0],
                             dtype=np.float32)
                _, _, done, _, info = e.step(a)
                tot += info["learner_profit"]
        return tot / len(bases)

    def decide(self, env) -> float:
        lo, hi = env.mkt.price_min, env.mkt.price_max
        grid = np.arange(lo, hi + 1e-9, self.step)
        seeds = [self.night * 1000 + env.t * 37 + s for s in range(self.S)]
        if self.model is None:
            bases = [branch(env, sd, lv) for sd, lv in zip(seeds, self.levels(env, self.S))]
        else:
            bases = [branch_fair(env, sd, lv, self.model, self.prev_prices)
                     for sd, lv in zip(seeds, self.levels(env, self.S))]
        if env.t == 1:                                   # last period: p2 is irrelevant
            scores = {(p, p): self._score(bases, p, p) for p in grid}
        else:
            scores = {(p1, p2): self._score(bases, p1, p2) for p1 in grid for p2 in grid}
        (p1, p2), _ = max(scores.items(), key=lambda kv: kv[1])
        for d in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0):  # refine today's price
            q = float(np.clip(p1 + d, lo, hi))
            if (q, p2) not in scores:
                scores[(q, p2)] = self._score(bases, q, p2)
        (p1, _), _ = max(scores.items(), key=lambda kv: kv[1])
        return float(p1)


class SAA3(SAA):
    """§17.3 strength check: 50 futures; optionally three-price plans and a rival-price filter.
    Three-price plan: p1 today, p2 over the first half of the remaining periods, p3 afterwards;
    coordinate descent from the best two-price plan, then p1 refined by ±5 to ±15 USD."""
    name = "SAA50"
    plan3 = False

    def __init__(self, cfg, info, scenarios: int = 50, seed: int = 0, step: float = 25.0):
        super().__init__(cfg, info, scenarios, seed, step)

    def _score3(self, bases, plan: tuple[float, float, float]) -> float:
        p1, p2, p3 = plan
        tot = 0.0
        for b in bases:
            e = copy.deepcopy(b)
            split = 1 + (e.t - 1 + 1) // 2           # periods 1..split-1 at p2, the rest at p3
            k, done = 0, False
            while not done:
                price = p1 if k == 0 else (p2 if k < split else p3)
                k += 1
                a = np.array([2.0 * (price - e.mkt.price_min) / (e.mkt.price_max - e.mkt.price_min) - 1.0],
                             dtype=np.float32)
                _, _, done, _, info = e.step(a)
                tot += info["learner_profit"]
        return tot / len(bases)

    def decide(self, env) -> float:
        if not self.plan3 or env.t <= 2:
            return super().decide(env)
        lo, hi = env.mkt.price_min, env.mkt.price_max
        grid = np.arange(lo, hi + 1e-9, self.step)
        seeds = [self.night * 1000 + env.t * 37 + s for s in range(self.S)]
        bases = [branch_fair(env, sd, lv, self.model, self.prev_prices)
                 for sd, lv in zip(seeds, self.levels(env, self.S))]
        two = {(p1, p2): self._score(bases, p1, p2) for p1 in grid for p2 in grid}
        (p1, p2), _ = max(two.items(), key=lambda kv: kv[1])
        cache = {(p1, p2, p2): two[(p1, p2)]}

        def score(plan):
            if plan not in cache:
                cache[plan] = self._score3(bases, plan)
            return cache[plan]

        plan = (p1, p2, p2)
        for _ in range(3):                            # coordinate descent sweeps: p3, p2, p1
            before = plan
            for pos in (2, 1, 0):
                cands = [plan[:pos] + (float(q),) + plan[pos + 1:] for q in grid]
                plan = max(cands + [plan], key=score)
            if plan == before:
                break
        for d in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0):
            q = (float(np.clip(plan[0] + d, lo, hi)),) + plan[1:]
            plan = max([plan, q], key=score)
        return float(plan[0])


class SAA3p(SAA3):
    name = "SAA50-3p"
    plan3 = True


class SAA3pRiv(SAA3):
    name = "SAA50-3p-riv"
    plan3 = True
    riv = True


class _LSTMLevel:
    """§17.4: the demand level comes from the standalone LSTM forecaster (revpar.market.forecast)
    fed with the agent's observation sequence, instead of the particle filter."""

    def reset(self, obs, info) -> None:
        from .forecast import Forecaster  # noqa: PLC0415  (needs torch)
        super().reset(obs, info)
        self.filter = None
        self.fc = Forecaster(self.cfg)
        self.fc_rng = np.random.default_rng([BRANCH_OFFSET + 17, self.night])

    def act(self, env, obs, info) -> float:
        self.fc.observe(obs)
        return super().act(env, obs, info)

    def levels(self, env, k: int) -> list[tuple[float, float]]:
        return self.fc.draw(k, self.fc_rng)

    def mean_level(self, env) -> float:
        return self.fc.mean_level()


class DLPLSTM(_LSTMLevel, DLP):
    name = "DLP-LSTM"


class SAALSTM(_LSTMLevel, SAA):
    name = "SAA-LSTM"


POLICIES = {"myopic": Myopic, "dlp": DLP, "dlp_top": DLPTop, "dlp_draw": DLPDraw, "dlp100": DLP100,
            "dlp200": DLP200, "saa": SAA,
            "saa50": SAA3, "saa50_3p": SAA3p, "saa50_3p_riv": SAA3pRiv,
            "dlp_lstm": DLPLSTM, "saa_lstm": SAALSTM}
