"""Graph quality report (proposal objective O2, "Graph Verification"): connectivity and network schema.

Connectivity is the largest-component fraction plus the count of nodes shared across more than one
ticker; the schema is the set of node types and typed relations, for the case graph and for the flat
projection the agents walk. A report, not a gate. The sampled LLM-judge check is ``extraction_check``.
"""
from __future__ import annotations

import os

from .. import config as cfg
from ..checkpoint import checkpoint, write_json
from ..graph.case_graph import case_schema
from ..graph.flat import network_schema, unified_connectivity_report
from ..runtime import say
from ..state import STATE


def graph_report(draw=True):
    if STATE.case_graph is None or STATE.unified_graph is None:
        raise RuntimeError("no graph in memory: build first, or load a saved build (build.load_build)")
    if draw:
        from ..graph.plots import draw_case_schema, draw_network_schema
        png = os.path.join(cfg.run_dir(), "case_schema.png")
        sch = draw_case_schema(STATE.case_graph, path=png)
        STATE.artifacts["case_schema.png"] = png
    else:
        sch = case_schema(STATE.case_graph)
    write_json("case_schema.json", sch, indent=1)
    say("  action types: " + ", ".join(f"{k}={v}" for k, v in list(sch["action_types"].items())[:12]))
    conn = unified_connectivity_report(STATE.unified_graph)
    if draw:
        png = os.path.join(cfg.run_dir(), "network_schema.png")
        nsch = draw_network_schema(STATE.unified_graph, path=png)
        STATE.artifacts["network_schema.png"] = png
    else:
        nsch = network_schema(STATE.unified_graph)
    write_json("network_schema.json", nsch, indent=1)
    say("  node types: " + ", ".join(f"{k}={v}" for k, v in nsch["node_types"].items()))
    say("  top typed relations: " + "; ".join(f"{e['src']}-{e['predicate']}->{e['dst']} ({e['n']})" for e in nsch["edge_types"][:8]))
    checkpoint("graph_quality")
    return {"connectivity": conn, "case_schema": sch, "network_schema": nsch}
