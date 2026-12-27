"""The flat Ticker -> Entity projection: point-in-time view, connectivity and schema report."""
from __future__ import annotations

from collections import Counter, defaultdict

from ..runtime import say
from ..utils import as_date


def point_in_time_view(graph, query_ticker, query_situation_date):
    """Keep every edge FILED on/before T-1 (any ticker). Drop the ``outcome`` key (not just
    null it) from any edge whose result_known_date is after T-1: an outcome that wasn't public
    yet is not a usable precedent. The target's current case is hidden by the same rule (its
    result is filed at/after T); its own earlier resolved windows remain valide precedents."""
    qd = as_date(query_situation_date)
    nodes, adjacency, edges = {}, {}, []
    for e in graph["edges"]:
        p = e["properties"]
        if p.get("file_date") is None or as_date(p["file_date"]) > qd:
            continue
        rk = p.get("result_known_date")
        outcome_public = rk is not None and as_date(rk) <= qd
        props = {k: v for k, v in p.items() if k != "outcome"}
        if outcome_public:
            props["outcome"] = p.get("outcome")
        props["_target"] = p.get("ticker") == query_ticker
        e2 = {"u": e["u"], "v": e["v"], "predicate": e["predicate"], "properties": props}
        new_i = len(edges)
        edges.append(e2)
        for nid in (e["u"], e["v"]):
            nodes[nid] = graph["nodes"][nid]
            adjacency.setdefault(nid, []).append(new_i)
    entity_vecs = {nid: graph["nodes"][nid].get("vector") for nid in nodes if nid in graph.get("entity_vecs", {})}
    return {"nodes": nodes, "edges": edges, "adjacency": adjacency, "entity_vecs": entity_vecs, "query_ticker": query_ticker, "qd": qd}

def largest_component_fraction(graph):
    """Weak connectivity via union-find. fraction is None for an empty graph."""
    node_ids = list(graph["nodes"].keys())
    if not node_ids:
        return {"fraction": None, "n_components": 0, "largest_size": 0, "n_nodes": 0}
    parent = {n: n for n in node_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in graph["edges"]:
        u, v = (e["u"], e["v"]) if isinstance(e, dict) else (e[0], e[1])
        if u in parent and v in parent:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    comp = Counter(find(n) for n in node_ids)
    largest = max(comp.values())
    return {"fraction": largest / len(node_ids), "n_components": len(comp), "largest_size": largest, "n_nodes": len(node_ids)}

def unified_connectivity_report(graph, label="unified cross-ticker graph"):
    conn = largest_component_fraction(graph)
    frac = f"{conn['fraction']:.3f}" if conn['fraction'] is not None else "n/a"
    say("\n" + "=" * 60)
    say(f"CONNECTIVITY: {label} (report, not a gate)")
    say("=" * 60)
    say(f"  nodes={conn['n_nodes']}  edges={len(graph['edges'])}  "
        f"components={conn['n_components']}  largest-component fraction={frac}")
    node_tickers = {}
    for e in graph["edges"]:
        for nid in (e["u"], e["v"]):
            node_tickers.setdefault(nid, set()).add(e["properties"].get("ticker"))
    shared = sum(1 for s in node_tickers.values() if len(s) > 1)
    say(f"  nodes shared across >1 ticker: {shared} / {conn['n_nodes']} "
        "-- these interconnect the graph ACROSS tickers rather than per-company islands")
    return conn

def network_schema(graph):
    """Meta-graph: node types + (src_type, role/predicate, dst_type) with counts and role mix."""
    kinds = Counter(d["kind"] for d in graph["nodes"].values())
    rel = defaultdict(lambda: {"n": 0, "roles": Counter()})
    for e in graph["edges"]:
        role = e["properties"].get("role") or "-"
        k = (graph["nodes"][e["u"]]["kind"], f"{role}/{e['predicate']}", graph["nodes"][e["v"]]["kind"])
        rel[k]["n"] += 1
        rel[k]["roles"][role] += 1
    blind = Counter()
    for (s, rp, d), v in rel.items():
        blind[(s, rp.split("/", 1)[1], d)] += v["n"]
    return {
        "node_types": dict(kinds),
        "edge_types": [{"src": s, "predicate": p, "dst": d, "n": v["n"], "roles": dict(v["roles"])}
                        for (s, p, d), v in sorted(rel.items(), key=lambda kv: -kv[1]["n"])],
        "n_relation_types_sar": len(rel),
        "n_relation_types_untyped": len(blind)
    }
