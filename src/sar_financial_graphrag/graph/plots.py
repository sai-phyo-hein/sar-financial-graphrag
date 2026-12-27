"""Schema figures (matplotlib, Agg backend)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..runtime import say
from .case_graph import case_schema
from .flat import network_schema


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    return plt, FancyBboxPatch, FancyArrowPatch


def draw_network_schema(graph, path="network_schema.png", max_preds=4):
    """Ticker in the centre, one box per node type, an arrow per (src,dst) type pair labelled
    with its top predicates and edge count."""
    plt, FancyBboxPatch, FancyArrowPatch = _plt()
    sch = network_schema(graph)
    types = [k for k, _ in sorted(sch["node_types"].items(), key=lambda kv: -kv[1]) if k not in ("Ticker", "Sector")]
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-4.6, 4.6)
    ax.axis("off")
    pos = {"Ticker": (0, 0.6), "Sector": (0, -3.6)}
    n = max(len(types), 1)
    for i, t in enumerate(types):
        ang = math.pi * (0.1 + 0.8 * i / max(n - 1, 1))
        pos[t] = (4.6 * math.cos(ang), 0.6 + 3.2 * math.sin(ang))

    def box(name, xy, color):
        x, y = xy
        ax.add_patch(FancyBboxPatch((x - 1.05, y - 0.38), 2.1, 0.76, boxstyle="round,pad=0.05", fc=color, ec="black", lw=1.2))
        ax.text(x, y, f"{name}\n(n={sch['node_types'].get(name, 0)})", ha="center", va="center", fontsize=9.5, weight="bold")

    box("Ticker", pos["Ticker"], "#ffe08a")
    box("Sector", pos["Sector"], "#c9e4ff")
    for t in types:
        box(t, pos[t], "#d8f5d0")
    pair = defaultdict(list)
    for et in sch["edge_types"]:
        pair[(et["src"], et["dst"])].append(et)
    for (s, d), ets in pair.items():
        if s not in pos or d not in pos:
            continue
        (x1, y1), (x2, y2) = pos[s], pos[d]
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.1,
                                     color="#444", shrinkA=28, shrinkB=28, connectionstyle="arc3,rad=0.08"))
        tot = sum(e["n"] for e in ets)
        roles = Counter()
        for e in ets:
            roles.update(e["roles"])
        label = "\n".join(f"{e['predicate']} ({e['n']})" for e in ets[:max_preds]) + (
            f"\n+{len(ets)-max_preds} more" if len(ets) > max_preds else "")
        rl = ", ".join(f"{k}:{v}" for k, v in roles.most_common(3))
        ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2 + 0.15, f"{label}\n[{tot} edges; role {rl}]",
                fontsize=7.2, ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.85))
    ax.set_title("Network schema of the unified precedent HIN\nedge properties: value, reference_year, file_date, "
                 "role∈{situation, action}, outcome (other tickers, public by T-1 only)", fontsize=11)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    say(f"[schema] {len(sch['node_types'])} node types, {sch['n_relation_types_sar']} role-typed relations "
        f"({sch['n_relation_types_untyped']} once role is collapsed) -> {path}")
    return sch


def draw_case_schema(cg, path="case_schema.png"):
    plt, FancyBboxPatch, FancyArrowPatch = _plt()
    sch = case_schema(cg)
    nt = sch["node_types"]
    pos = {"Company": (0, 2.2), "Sector": (-4.2, 2.2), "Case": (0, 0), "Metric": (-4.2, -1.6),
           "ActionType": (4.2, -1.6), "Entity": (4.2, 1.0)}
    ent_kinds = [k for k in nt if k not in pos]
    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-3.6, 3.6)
    ax.axis("off")
    colors = {"Company": "#ffe08a", "Sector": "#c9e4ff", "Case": "#ffd6d6", "Metric": "#d8f5d0",
              "ActionType": "#e8d8ff", "Entity": "#eeeeee"}
    for k, (x, y) in pos.items():
        n = nt.get(k, 0) if k != "Entity" else sum(nt.get(e, 0) for e in ent_kinds)
        lab = k if k != "Entity" else "Entity\n(" + ", ".join(ent_kinds[:4]) + ("…" if len(ent_kinds) > 4 else "") + ")"
        ax.add_patch(FancyBboxPatch((x - 1.2, y - 0.45), 2.4, 0.9, boxstyle="round,pad=0.05", fc=colors[k], ec="black", lw=1.3))
        ax.text(x, y, f"{lab}\n(n={n})", ha="center", va="center", fontsize=9.5, weight="bold")

    def arrow(a, b, label, rad=0.0, dx=0, dy=0):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.1, color="#444",
                                     shrinkA=32, shrinkB=32, connectionstyle=f"arc3,rad={rad}"))
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, fontsize=8, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.9))

    def cnt(p):
        return sum(e["n"] for e in sch["edge_types"] if e["predicate"] == p)

    arrow("Company", "Sector", f"IN_SECTOR ({cnt('IN_SECTOR')})")
    arrow("Company", "Case", f"HAS_CASE ({cnt('HAS_CASE')})", dx=1.2)
    arrow("Case", "Metric", f"REPORTS ({cnt('REPORTS')}) situation\nRESULTED_IN ({cnt('RESULTED_IN')}) result, "
          "known_at = result filing", dx=-0.3, dy=0.35)
    arrow("Case", "ActionType", f"TOOK ({cnt('TOOK')})\ndescription · target", dx=0.3, dy=0.35)
    arrow("Case", "Entity", f"CITES ({cnt('CITES')}) / ACTS_ON ({cnt('ACTS_ON')})", dx=0.9, dy=-0.25)
    ax.add_patch(FancyArrowPatch((1.2, 0.3), (1.2, -0.3), arrowstyle="-|>", mutation_scale=12, lw=1.0, color="#444",
                                 shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=1.6"))
    ax.text(2.35, 0.0, f"PRECEDES ({cnt('PRECEDES')})\nsame company, previous window", fontsize=8, ha="left", va="center")
    ax.text(0, -2.9, "Case {situation_date, result_known_date, outcome*}   * visible iff result_known_date ≤ T−1",
            ha="center", fontsize=9)
    ax.text(0, -3.35, "meta-paths: Case–Metric–Case (same YoY sign) · Case–ActionType–Case · Case–Entity–Case · "
            "Case–Company–Sector–Company–Case", ha="center", fontsize=8.5, color="#333")
    ax.set_title("Case-centric network schema (event-centric HIN with a CBR case node)", fontsize=12)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    say("[schema] case graph: " + ", ".join(f"{k}={v}" for k, v in nt.items())
        + f"; {len(sch['edge_types'])} typed relations; {len(sch['action_types'])} action types -> {path}")
    return sch
