"""Two-panel trade-off map of one market (slides): every policy of the reference and agent slides.

Left: overview with all policies (rules, planners, RL agents, clairvoyant) and the zoom box.
Right: zoom on the RL agents and the planners near them, with direct labels.
x = mean profit per night, y = mean profit of the worst 10% of nights; same 200 fixed-customer nights.

Output: Report/advisor_report/figures/mapa2_<preset>.png
        --lang en (WSC paper, 2026-11-14): Report/wsc2027/figures/market_map_<preset>.png, English labels, only the
        rules the paper defines (no random price, no arbitrary fixed prices), LSTM planners marked as privileged.
Usage : python scripts/plot_market_map.py [presets ...] [--extra tqc=DIR] [--lang en]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from analyze_crn import _place, rule_label  # noqa: E402

CRN = REPO / "HPC" / "results" / "crn"
ALGOS = REPO / "HPC" / "results" / "crn_algos"
PLAN = REPO / "HPC" / "results" / "crn_planning"
FIG = REPO / "Report" / "advisor_report" / "figures"
WORST = 20
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RULE, GOLD = "#6b7b86", "#eda100"
# RL agents: validated categorical palette, fixed order; marker shape as second encoding
AGENTS = [("hpc30", "PPO", "PPO de referencia", "#2a78d6", "o"),
          ("ppo", "PPO-tuned", "PPO afinado", "#1baf7a", "^"),
          ("ppo_lstm", "PPO-LSTM", "PPO-LSTM", "#eb6834", "s"),
          ("sac", "SAC", "SAC", "#e87ba4", "D"),
          ("tqc", "TQC", "TQC", "#008300", "v"),
          ("dqn", "DQN", "DQN", "#6250d6", "P"),
          # APPO and IMPALA (2026-11-09): the eight categorical slots are taken, so they share a neutral ink and
          # are told apart by marker shape and their direct labels (composite encoding, dataviz rule: no 9th hue)
          ("appo", "APPO", "APPO", "#3a3936", "<"),
          ("impala", "IMPALA", "IMPALA", "#3a3936", ">"),
          ("cql", "CQL", "CQL", "#e34948", "h"),             # offline: learn only from the hotel's history
          ("bc", "BC", "BC", "#e34948", "h")]
OFFLINE = {"cql", "bc"}
HOLLOW = {"bc"}                                             # BC shares CQL's hue; hollow marker tells them apart
# fair planners only (same observations as the agents); the rule-knowing SAA is left out (author, 2026-10-24)
PLANNERS = {"miope (justo)": "miope", "DLP (justo)": "DLP", "SAA (justo)": "SAA",
            "DLP-LSTM (justo)": "DLP-LSTM", "SAA-LSTM (justo)": "SAA-LSTM"}
# English (WSC): SAA50-3p is the main stochastic planner (advisor item O3.2, 2026-11-27); SAA with 20 futures left out
PLANNERS_EN = {"miope (justo)": "miope", "DLP (justo)": "DLP", "SAA50-3p (justo)": "SAA50-3p",
               "DLP-LSTM (justo)": "DLP-LSTM", "SAA-LSTM (justo)": "SAA-LSTM"}
TITLES = {"v2_medium_R1_kall": "100 habitaciones, rivales informados",
          "v2_loose_R1_kall": "150 habitaciones, rivales informados",
          "v2_tight_R1_kall": "60 habitaciones, rivales informados",
          "v2_medium_R0_kall": "100 habitaciones, rivales no informados",
          "v2_loose_R0_kall": "150 habitaciones, rivales no informados",
          "v2_tight_R0_kall": "60 habitaciones, rivales no informados"}
COLS = ["policy", "regime", "seed", "seed_id", "profit"]
LANG = "es"
FIG_EN = REPO / "Report" / "wsc2027" / "figures"
EN_AGENTS = {"PPO de referencia": "PPO reference", "PPO afinado": "tuned PPO"}   # the paper's names (WSC v4)
EN_PLANNERS = {"miope": "myopic", "DLP-LSTM": "DLP-LSTM*", "SAA-LSTM": "SAA-LSTM*"}
EN_RULES = {"Fixed best": "best fixed price", "Pace rule": "pacing", "Matcher rule": "matching",
            "Undercutter rule": "undercutting", "Empirical replay": "New York path"}
EN_SKIP = {"ZI (floor)", "Fixed $200", "Fixed $260"}       # not defined in the paper
S = {"es": {"all": "Todas las políticas", "zoom": "Ampliación: agentes de RL y planificadores",
            "x": "utilidad media por noche [USD]  →", "xz": "utilidad media por noche [USD]  →  mejor",
            "y": "media del 10% de peores noches [USD]  →", "orc": "oráculo", "box": "ampliación →",
            "gap": "sobre el mejor agente", "rules": "reglas de la práctica", "plan": "planificadores (mismas obs.)",
            "rl": "agentes de RL (30 semillas, IC 95%)", "off": "offline (solo historial)",
            "note": ("200 noches con los mismos clientes · agentes con precios de ayer · planificadores con las mismas "
                     "observaciones y rivales estimados · BC relleno blanco, CQL relleno rojo"), "run": "en curso"},
     "en": {"all": "All policies", "zoom": "Zoom: RL agents and planners",
            "x": "mean profit per night [USD]  →", "xz": "mean profit per night [USD]  →  better",
            "y": "mean of the worst 10% of nights [USD]  →", "orc": "clairvoyant", "box": "zoom →",
            "gap": "over the best agent", "rules": "practice rules", "plan": "equally informed planners",
            "rl": "RL agents (30 seeds, 95% CI)", "off": "offline (history only)",
            "note": ("200 nights with the same customers · agents see yesterday's rival prices · planners get the same "
                     "observation and forecast the rivals · * privileged in training (Appendix C) · BC hollow, CQL "
                     "filled"), "run": "running"}}


def num(v: float) -> str:
    return f"{v:,.0f}" if LANG == "en" else f"{v:,.0f}".replace(",", " ")


def rlabel(name: str) -> str:
    if LANG == "es":
        return rule_label(name)
    return next(v for k, v in EN_RULES.items() if name.startswith(k))


def worst(v: np.ndarray) -> float:
    return float(np.sort(v)[:WORST].mean())


def agent_point(f: Path, label: str) -> dict | None:
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=COLS)
    d = d[(d.policy == label) & (d.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
    if d.empty:
        return None
    M = d.pivot_table(index="seed", columns="seed_id", values="profit").dropna().to_numpy()
    mx, wy = M.mean(axis=1), np.array([worst(m) for m in M])
    ci = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v))  # noqa: E731
    return {"x": mx.mean(), "y": wy.mean(), "ex": ci(mx), "ey": ci(wy), "seeds": len(M)}


def collect(preset: str, extra: dict) -> dict:
    pol = pd.read_csv(CRN / preset / "policies.csv", usecols=COLS)
    rules = []
    for name, g in pol[pol.regime == "rule"].groupby("policy"):
        if LANG == "en" and name in EN_SKIP:
            continue
        M = g.pivot_table(index="seed", columns="seed_id", values="profit").to_numpy()
        rules.append({"name": rlabel(name), "x": M.mean(), "y": float(np.mean([worst(m) for m in M]))})
    planners = []
    fp = PLAN / preset / "policies.csv"
    if fp.exists():
        dp = pd.read_csv(fp, usecols=["policy", "seed_id", "profit"]).drop_duplicates(["policy", "seed_id"])
        for name, short in (PLANNERS_EN if LANG == "en" else PLANNERS).items():
            v = dp[dp.policy == name]["profit"].to_numpy()
            if len(v) == 200:
                planners.append({"name": EN_PLANNERS.get(short, short) if LANG == "en" else short, "x": v.mean(), "y": worst(v), "ref": name == "SAA (informado)"})
    agents, missing = [], []
    for space, label, short, colour, marker in AGENTS:
        src = Path(extra[space]) if space in extra else (CRN if space == "hpc30" else ALGOS / space)
        p = agent_point(src / preset / "policies.csv", label)
        if p is None:
            missing.append(short)
            continue
        if LANG == "en":
            short = EN_AGENTS.get(short, short)
        agents.append({**p, "name": short + (" (partial)" if LANG == "en" else " (parcial)") * (space in extra), "colour": colour,
                       "marker": marker, "mfc": "white" if space in HOLLOW else colour, "offline": space in OFFLINE})
    o = pd.read_csv(CRN / preset / "oracle.csv").drop_duplicates("seed_id")["profit"].to_numpy()
    return {"rules": rules, "planners": planners, "agents": agents, "missing": missing,
            "orc": {"x": o.mean(), "y": worst(o)}}


def place_clear(ax, renderer, taken, text, xy, markers_px, offsets, nearest=True, **kw):
    """Like analyze_crn._place, but a label is accepted only if its own point is the nearest marker
    to the label (so no label can be read as belonging to another point). Leader line when offset."""
    frame = ax.get_window_extent(renderer)
    own = ax.transData.transform(xy)
    best, fallback = None, None
    others = [p for p in markers_px if np.hypot(*(p - own)) > 1]
    for k, (dx, dy, ha) in enumerate(offsets):
        a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", **kw)
        bb = a.get_window_extent(renderer)
        a.remove()
        if not (frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1):
            continue
        if any(bb.overlaps(b) for b in taken):
            continue
        # distance from each marker to the label box
        def dist(p):
            cx = min(max(p[0], bb.x0), bb.x1)
            cy = min(max(p[1], bb.y0), bb.y1)
            return np.hypot(p[0] - cx, p[1] - cy)
        d_own = dist(own)
        closer = sum(dist(p) < d_own - 1 for p in others)          # markers nearer the label than its own
        if not nearest and np.hypot(dx, dy) > 10:                   # a drawn leader makes the link explicit
            closer = 0
        # the leader (own point -> nearest point of the label) must not pass through another marker
        anchor = np.array([min(max(own[0], bb.x0), bb.x1), min(max(own[1], bb.y0), bb.y1)])
        seg = anchor - own
        crossed = 0
        if np.hypot(*seg) > 10 and others:
            def seg_dist(p):
                t = np.clip(np.dot(p - own, seg) / np.dot(seg, seg), 0, 1)
                return np.hypot(*(p - (own + t * seg)))
            crossed = sum(seg_dist(p) < 24 for p in others)
        if closer == 0 and crossed == 0:
            best = (dx, dy, ha, bb)
            break
        score = (2 * crossed + closer, k)                           # fewest violations, then nearest spot
        if fallback is None or score < fallback[0]:
            fallback = (score, (dx, dy, ha, bb))
    if best is None and fallback is not None:
        best = fallback[1]
    if best is None:                               # no free spot at all: first free spot of _place
        return _place(ax, renderer, taken, text, xy, offsets=offsets, **kw)
    dx, dy, ha, bb = best
    taken.append(bb.expanded(1.04, 1.2))
    lead = ({"arrowprops": dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=1, shrinkB=5)}
            if np.hypot(dx, dy) > 10 else {})
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", **lead, **kw)


def style(ax, fmt):
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def boxes_for(ax, pts, r=9):
    from analyze_crn import _box  # noqa: PLC0415
    return [_box(ax, p["x"], p["y"], r) for p in pts]


def draw(preset: str, extra: dict) -> Path:
    D = collect(preset, extra)
    rules, planners, agents, orc = D["rules"], D["planners"], D["agents"], D["orc"]
    best = max((a for a in agents if not a["offline"]), key=lambda a: a["x"])
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    if LANG == "en":                     # paper: the serif face of the other figures (WSC v4)
        plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
    fig = plt.figure(figsize=(11.2, 5.5) if LANG == "es" else (9.4, 4.9))   # paper: 6.5 in wide, ~8 pt labels
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.16 if LANG == "es" else 0.27)
    axo, axz = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g} k")
    fmtz = matplotlib.ticker.FuncFormatter(lambda v, _: num(v))
    L = S[LANG]

    # ---- zoom region: agents and the planners near them
    near = agents + [p for p in planners if p["x"] >= best["x"] - 0.12 * best["x"]]
    zx = [a["x"] - a.get("ex", 0) for a in near] + [a["x"] + a.get("ex", 0) for a in near]
    zy = [a["y"] - a.get("ey", 0) for a in near] + [a["y"] + a.get("ey", 0) for a in near]
    px, py = 0.12 * (max(zx) - min(zx)), 0.15 * (max(zy) - min(zy))
    z0, z1, w0, w1 = min(zx) - px, max(zx) + px, min(zy) - py, max(zy) + 1.6 * py
    if LANG == "en":                     # paper: more room right and above, where the best policies crowd
        z1, w1 = max(zx) + 3.2 * px, max(zy) + 2.6 * py

    # ---- overview
    allp = rules + planners + agents + [orc]
    xs, ys = [p["x"] for p in allp], [p["y"] for p in allp]
    ox, oy = 0.06 * (max(xs) - min(xs)), 0.08 * (max(ys) - min(ys))
    axo.set_xlim(min(xs) - ox, max(xs) + 1.8 * ox)
    axo.set_ylim(min(ys) - oy, max(ys) + 2.0 * oy)
    for r in rules:
        axo.plot(r["x"], r["y"], "o", ms=7, color=RULE, mec="white", mew=1, zorder=3)
    for p in planners:
        axo.plot(p["x"], p["y"], "p" if p["ref"] else "s", ms=8, mfc="white", mec=INK, mew=1.2, zorder=4)
    for a in agents:
        axo.plot(a["x"], a["y"], a["marker"], ms=7, color=a["colour"], mfc=a["mfc"],
                 mec=a["colour"] if a["mfc"] == "white" else INK, mew=1.2 if a["mfc"] == "white" else 0.6, zorder=5)
    axo.plot(orc["x"], orc["y"], "D", ms=11, color=GOLD, mec="white", mew=1.5, zorder=6)
    axo.add_patch(Rectangle((z0, w0), z1 - z0, w1 - w0, fill=False, ec=INK2, lw=1.0, ls="--", zorder=2))
    style(axo, fmt)
    axo.set_title(L["all"], loc="left", fontsize=11.5, color=INK)
    axo.set_xlabel(L["x"])
    axo.set_ylabel(L["y"])

    # ---- zoom
    axz.set_xlim(z0, z1)
    axz.set_ylim(w0, w1)
    for r in rules:
        if z0 <= r["x"] <= z1 and w0 <= r["y"] <= w1:
            axz.plot(r["x"], r["y"], "o", ms=8, color=RULE, mec="white", mew=1, zorder=3)
    for p in planners:
        if z0 <= p["x"] <= z1:
            axz.plot(p["x"], p["y"], "p" if p["ref"] else "s", ms=12 if p["ref"] else 10, mfc="white", mec=INK,
                     mew=1.5, zorder=4)
    for a in agents:
        hollow = a["mfc"] == "white"
        axz.errorbar(a["x"], a["y"], xerr=a["ex"], yerr=a["ey"], fmt=a["marker"], ms=10, color=a["colour"],
                     mfc=a["mfc"], mec=a["colour"] if hollow else INK, mew=1.6 if hollow else 0.8,
                     ecolor=a["colour"], elinewidth=1.6, capsize=3, zorder=5)
        # the same interval in ink on top of the marker, so a CI narrower than the marker stays visible
        axz.errorbar(a["x"], a["y"], xerr=a["ex"], yerr=a["ey"], fmt="none", ecolor=INK, elinewidth=0.9,
                     capsize=2.5, capthick=0.9, zorder=6)
    style(axz, fmtz)
    axz.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axo.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axz.set_title(L["zoom"], loc="left", fontsize=11.5, color=INK)
    axz.set_xlabel(L["xz"])

    if LANG == "es":
        fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.15)
    else:                                # no footnote: the caption carries it
        fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.11)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    # labels, overview: rules and planners outside the box, the clairvoyant, the box itself
    taken = boxes_for(axo, allp, 7)
    _place(axo, rend, taken, f"{L['orc']}\n{num(orc['x'])}", (orc["x"], orc["y"]),
           offsets=[(0, -26, "center"), (-12, 0, "right"), (0, 24, "center")], leader=False, color="#8a5a00", fontsize=10)
    _place(axo, rend, taken, L["box"], (z1, w1),
           offsets=[(4, 8, "left"), (-4, 8, "right"), (4, -8, "left")], leader=False, color=INK2, fontsize=9.5)
    inside = lambda q: z0 <= q["x"] <= z1 and w0 <= q["y"] <= w1  # noqa: E731  (labelled in the zoom)
    from analyze_crn import OFFSETS  # noqa: PLC0415
    def by_side(away: str):                       # nearest positions first; at similar distance, away from the box
        pen = {away: 0, "center": 1}
        return sorted(OFFSETS, key=lambda o: (round(np.hypot(o[0], o[1]) / 15), pen.get(o[2], 2)))
    left, right = by_side("right"), by_side("left")    # ha="right" puts the text to the left of the point
    # the box is a dashed rectangle: block it so outside labels never sit on or against it
    from matplotlib.transforms import Bbox  # noqa: PLC0415
    b0, b1 = axo.transData.transform((z0, w0)), axo.transData.transform((z1, w1))
    m = 5                                          # the four dashed edges only
    taken += [Bbox([[b0[0] - m, b0[1] - m], [b0[0] + m, b1[1] + m]]), Bbox([[b1[0] - m, b0[1] - m], [b1[0] + m, b1[1] + m]]),
              Bbox([[b0[0] - m, b0[1] - m], [b1[0] + m, b0[1] + m]]), Bbox([[b0[0] - m, b1[1] - m], [b1[0] + m, b1[1] + m]])]
    taken += [Bbox([[b0[0], b0[1]], [b1[0], b1[1]]])] if False else []
    markers = [axo.transData.transform((p["x"], p["y"])) for p in allp]
    for r in sorted([q for q in rules + planners if not inside(q)], key=lambda r: -r["x"]):
        offs = left if r["x"] < z0 else right       # label on the side away from the zoom box
        place_clear(axo, rend, taken, r["name"], (r["x"], r["y"]), markers, offs, fontsize=9.5,
                    color=INK2 if r in rules else INK)

    # labels, zoom
    zpts = ([p for p in planners if z0 <= p["x"] <= z1] + agents
            + [r for r in rules if z0 <= r["x"] <= z1 and w0 <= r["y"] <= w1])
    taken = boxes_for(axz, zpts, 11)
    for a in agents:
        for t in np.linspace(-1, 1, 9):
            taken += boxes_for(axz, [{"x": a["x"] + t * a["ex"], "y": a["y"]}, {"x": a["x"], "y": a["y"] + t * a["ey"]}], 4)
    offs = [(14, 0, "left"), (-14, 0, "right"), (10, 16, "left"), (10, -16, "left"), (-10, 16, "right"),
            (-10, -16, "right"), (0, 22, "center"), (0, -22, "center"), (30, 30, "left"), (-30, 30, "right"),
            (30, -30, "left"), (-30, -30, "right"), (50, 0, "left"), (-50, 0, "right"), (0, 44, "center"),
            (0, -44, "center"), (60, 40, "left"), (-60, 40, "right"), (60, -40, "left"), (-60, -40, "right")]
    offs += [(0, 60, "center"), (0, -60, "center"), (80, 0, "left"), (-80, 0, "right"), (40, 60, "left"),
             (-40, 60, "right"), (40, -60, "left"), (-40, -60, "right")]
    gap = orc["x"] - best["x"]
    oa = axz.annotate(f"{L['orc']}: {num(orc['x'])}\n(+{num(gap)} {L['gap']}) →",
                      xy=(1.0, 0.97), xycoords="axes fraction", ha="right", va="top", fontsize=10, color="#8a5a00")
    taken.append(oa.get_window_extent(rend).expanded(1.02, 1.15))      # no label on the oracle note
    # every label must stay inside the panel and have its own point as the nearest marker, so no label or leader
    # can be read as another point's (the two PPO points nearly overlap in several markets)
    zm = [axz.transData.transform((q["x"], q["y"])) for q in zpts]
    ring = [(round(r * np.cos(a)), round(r * np.sin(a)),
             "left" if np.cos(a) > 0.3 else "right" if np.cos(a) < -0.3 else "center")
            for r in (16, 24, 34, 46, 60, 76, 94) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    offs = offs + [o for o in ring if o not in offs]
    first = {"PPO reference": 0, "PPO de referencia": 0, "tuned PPO": 1, "PPO afinado": 1}   # the near-twin pair first
    labs = ([(a["name"], a, 11, INK, "bold" if a is best else "normal")
             for a in sorted(agents, key=lambda a: (first.get(a["name"], 2), -a["x"]))]
            + [(p["name"] + (" (ref.)" if p["ref"] else ""), p, 11, INK, "normal") for p in planners
               if z0 <= p["x"] <= z1]
            + [(r["name"], r, 10, INK2, "normal") for r in rules if z0 <= r["x"] <= z1 and w0 <= r["y"] <= w1])
    # when the two PPO markers nearly coincide, one two-line label names both, each with its marker shape
    pair = [a for a in agents if first.get(a["name"]) in (0, 1)]
    if len(pair) == 2:
        p0, p1 = (axz.transData.transform((a["x"], a["y"])) for a in sorted(pair, key=lambda a: first[a["name"]]))
        if np.hypot(*(p0 - p1)) < 26:
            ref, tun = sorted(pair, key=lambda a: first[a["name"]])
            labs = [lab for lab in labs if lab[1] not in pair]
            mid = ((ref["x"] + tun["x"]) / 2, (ref["y"] + tun["y"]) / 2)
            rest = [m for m in zm if min(np.hypot(*(m - p0)), np.hypot(*(m - p1))) > 1]
            bold = "bold" if best in pair else "normal"
            place_clear(axz, rend, taken, f"{ref['name']} ●\n{tun['name']} ▲", mid, rest, offs, nearest=False,
                        fontsize=11, color=INK, fontweight=bold)
    for name, q, fs, col, fw in labs:
        place_clear(axz, rend, taken, name, (q["x"], q["y"]), zm, offs, fontsize=fs, color=col, fontweight=fw)

    # legend of marker meanings + notes
    h = [plt.Line2D([], [], ls="", marker="o", ms=8, color=RULE, mec="white", label=L["rules"]),
         plt.Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec=INK, label=L["plan"]),
         plt.Line2D([], [], ls="", marker="o", ms=8, color="#2a78d6", mec=INK, mew=0.6, label=L["rl"]),
         plt.Line2D([], [], ls="", marker="h", ms=8, color="#e34948", mec=INK, mew=0.6, label=L["off"]),
         plt.Line2D([], [], ls="", marker="D", ms=9, color=GOLD, mec="white", label=L["orc"])]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handletextpad=0.3)
    note = L["note"]
    if D["missing"]:
        note += f" · {L['run']}: " + ", ".join(D["missing"])
    if LANG == "es":
        fig.text(0.5, 0.015, note, ha="center", fontsize=8, color=MUTED, wrap=True)
    out = FIG / f"mapa2_{preset}.png" if LANG == "es" else FIG_EN / f"market_map_{preset}.png"
    fig.savefig(out, dpi=200 if LANG == "es" else 300)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("presets", nargs="*", default=list(TITLES))
    ap.add_argument("--extra", action="append", default=[], help="SPACE=DIR with <preset>/policies.csv")
    ap.add_argument("--lang", choices=("es", "en"), default="es")
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    extra = dict(e.split("=", 1) for e in a.extra)
    for p in a.presets:
        print("saved", draw(p, extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
