"""Case-centric HIN: Company / Sector / Case / Metric / ActionType / Entity.

A case-based-reasoning case (problem -> solution -> outcome; Aamodt & Plaza 1994) reified as an
event node (W3C n-ary pattern, EventKG/SEM), with XBRL's fact model for the numeric layer::

    Company --IN_SECTOR--> Sector
    Company --HAS_CASE---> Case {ticker, situation_date, result_known_date, outcome*, fiscal}
    Case ----PRECEDES----> Case          same company, previous window
    Case ----REPORTS-----> Metric        situation: valid time <= anchor quarter
    Case ----RESULTED_IN-> Metric        result: valid time = target quarter, known_at = result filing
    Case ----SHOWS-------> SituationType closed set, computed from the statements (``situation.py``)
    Case ----TOOK--------> ActionType    closed taxonomy
    Case ----ACTS_ON-----> Entity        the action's object
    Case ----CITES-------> Entity        qualitative situation facts
    * outcome visible iff result_known_date <= T-1

SAR is structural: SHOWS/REPORTS/CITES = situation, TOOK/ACTS_ON = action, outcome = result. The flat
Ticker->Entity graph used by the exploration tools is a projection (``project_flat``).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from ..runtime import Stage
from ..utils import as_date
from .taxonomy import action_type

# metric_sign and situation share what the metric directions alone had: about a hundred lines, most of them minor, drowned
# the few that say what state a company is in. Set by design, not fitted to any result.
META_PATH_WEIGHTS = {"metric_sign": 0.20, "situation": 0.20, "action_type": 0.20, "cites": 0.05, "sector": 0.10,
                     "same_period": 0.20, "embedding": 0.05}
# same_period: the precedent's target quarter and result filing form equal the target's
# (Q4/10-K with Q4/10-K, Q2/10-Q with Q2/10-Q) -- the comparability rule the label itself uses.


# The model labels entities freely, and some labels are names of this graph's own node types. An acquired "Company" is
# not a study firm and a legal "Case" is not a SAR case: such an entity gets another label.
_OWN_TYPES = {"company": "Organization", "ticker": "Organization", "sector": "Industry", "case": "Entity", "sarcase": "Entity",
              "actiontype": "Entity", "situationtype": "Entity"}


def entity_label(label):
    return _OWN_TYPES.get(re.sub(r"[^a-z]", "", label.lower()), label)


def fiscal_label(sd):
    d = as_date(sd)
    return f"{d.year}-Q{(d.month - 1)//3 + 1}(filed)"


def case_id(ticker, situation_date):
    return f"C:{ticker}@{as_date(situation_date)}"


def build_case_graph(cases, registries):
    """cases: case-store dicts (ticker, triples, result, result_known_date, situation_date, sector,
    embedding, target_label, result_form, situation_form)."""
    from .situation import situation_names  # it reads the question from ``agents``, which imports this module
    R = registries
    ent_items, lab_items = [], []
    for c in cases:
        for t in c["triples"]:
            o = t["object"]
            ent_items.append({"name": o["name"], "label": o.get("label", "")})
            lab_items.append(o.get("label") or "Entity")
    with Stage("Normalising entities / labels for the case graph") as st:
        lab_map = R["label"].resolve(lab_items) if lab_items else {}
        st.step(f"labels: {len(set(lab_map.values()))}")
        ent_map = R["entity"].resolve(ent_items) if ent_items else {}
        st.step(f"entities: {len(set(ent_map.values()))}")

    def ent_node(o):
        cid = ent_map[o["name"].strip()]
        lab = R["label"].canonical_name[lab_map[(o.get("label") or "Entity").strip()]]
        return f"E:{cid}", R["entity"].canonical_name[cid], entity_label(lab)

    g = {"nodes": {}, "edges": [], "adjacency": {}, "entity_vecs": {}, "kind": "case_graph", "typed_situations": True}

    def add_node(nid, **attrs):
        n = g["nodes"].setdefault(nid, {})
        for k, v in attrs.items():
            if v is not None and k not in n:
                n[k] = v
        return nid

    def add_edge(u, v, pred, props):
        i = len(g["edges"])
        g["edges"].append({"u": u, "v": v, "predicate": pred, "properties": props})
        g["adjacency"].setdefault(u, []).append(i)
        g["adjacency"].setdefault(v, []).append(i)

    by_company = defaultdict(list)
    for c in cases:
        tk, sd = c["ticker"], as_date(c["situation_date"])
        cu = add_node(f"T:{tk}", name=tk, kind="Company", sector=c.get("sector"))
        if c.get("sector"):
            su = add_node(f"S:{c['sector']}", name=c["sector"], kind="Sector")
            if not any(g["edges"][i]["v"] == su for i in g["adjacency"].get(cu, [])):
                add_edge(cu, su, "IN_SECTOR", {"ticker": tk})
        cid = add_node(case_id(tk, sd), name=f"{tk} {sd}", kind="Case", ticker=tk, situation_date=sd,
                       result_known_date=c.get("result_known_date"), outcome=c.get("result"), sector=c.get("sector"),
                       fiscal=fiscal_label(sd), embedding=c.get("embedding"),
                       target_label=tuple(c["target_label"]) if c.get("target_label") else None,
                       target_quarter=(c["target_label"][1] if c.get("target_label") else None),
                       result_form=c.get("result_form"), situation_form=c.get("situation_form"))
        add_edge(cu, cid, "HAS_CASE", {"ticker": tk, "situation_date": sd})
        by_company[tk].append((sd, cid))
        for name in situation_names(c):
            add_edge(cid, add_node(f"X:{name}", name=name, kind="SituationType"), "SHOWS", {"ticker": tk})
        seen_metric_period = set()
        for t in c["triples"]:
            o = t["object"]
            p = t.get("properties", {})
            role = (p.get("role") or "situation").lower()
            ev, ename, elab = ent_node(o)
            try:
                v = float(p.get("value")) if p.get("value") not in (None, "") else None
            except (TypeError, ValueError):
                v = None
            if role == "action":
                atype = action_type(p.get("action_type"), t["predicate"], o["name"])
                au = add_node(f"A:{atype}", name=atype, kind="ActionType")
                add_edge(cid, au, "TOOK", {"ticker": tk, "description": f"{t['predicate']} {o['name']}", "target": ename,
                                          "target_kind": elab, "date": p.get("file_date"), "original_predicate": t["predicate"]})
                add_node(ev, name=ename, kind=elab)
                add_edge(cid, ev, "ACTS_ON", {"ticker": tk, "action_type": atype})
            elif v is not None:
                add_node(ev, name=ename, kind="Metric" if elab in ("Entity",) else elab)
                key = (role, ev, str(p.get("period_end") or p.get("reference_year")))
                if key in seen_metric_period and p.get("source") != "statement":
                    continue
                seen_metric_period.add(key)
                add_edge(cid, ev, "RESULTED_IN" if role == "result" else "REPORTS",
                         {"ticker": tk, "value": v, "period_end": p.get("period_end"),
                          "reference_year": p.get("reference_year"), "prior_value": p.get("prior_value"),
                          "yoy_pct": p.get("yoy_pct", p.get("change_pct")), "source": p.get("source") or "llm",
                          "known_at": p.get("known_at") or (c.get("result_known_date") if role == "result" else sd),
                          "original_predicate": t["predicate"]})
            else:
                add_node(ev, name=ename, kind=elab)
                add_edge(cid, ev, "CITES", {"ticker": tk, "original_predicate": t["predicate"], "date": p.get("file_date")})
    for tk, lst in by_company.items():
        lst.sort()
        for (d0, c0), (d1, c1) in zip(lst, lst[1:]):
            add_edge(c1, c0, "PRECEDES", {"ticker": tk, "gap_days": (d1 - d0).days})
    ent = R["entity"]
    for cid_ in range(len(ent.names)):
        if ent.canon(cid_) == cid_ and f"E:{cid_}" in g["nodes"]:
            g["entity_vecs"][f"E:{cid_}"] = np.asarray(ent.vecs[cid_], dtype=np.float32)
    return g


def case_view(cg, query_ticker, query_situation_date):
    """Point-in-time view: one rule on the Case node (situation_date <= T-1), plus a per-edge
    transaction-time clamp on ``known_at``. A case's outcome is kept only if public by T-1."""
    qd = as_date(query_situation_date)
    keep_case = {nid for nid, d in cg["nodes"].items() if d.get("kind") == "Case" and as_date(d["situation_date"]) <= qd}
    nodes, edges, adjacency = {}, [], {}
    for e in cg["edges"]:
        cu = e["u"] if cg["nodes"][e["u"]].get("kind") == "Case" else (e["v"] if cg["nodes"][e["v"]].get("kind") == "Case" else None)
        if cu is not None and cu not in keep_case:
            continue
        if e["predicate"] == "PRECEDES" and e["v"] not in keep_case:
            continue
        ka = e["properties"].get("known_at")
        if ka is not None and as_date(ka) > qd:
            continue
        i = len(edges)
        edges.append(e)
        for nid in (e["u"], e["v"]):
            if nid not in nodes:
                d = dict(cg["nodes"][nid])
                if d.get("kind") == "Case":
                    rk = d.get("result_known_date")
                    d["outcome_public"] = rk is not None and as_date(rk) <= qd
                    if not d["outcome_public"]:
                        d.pop("outcome", None)
                    d["is_target"] = d["ticker"] == query_ticker and as_date(d["situation_date"]) == qd
                nodes[nid] = d
            adjacency.setdefault(nid, []).append(i)
    return {"nodes": nodes, "edges": edges, "adjacency": adjacency, "query_ticker": query_ticker, "qd": qd, "kind": "case_view"}


def _yoy_float(p):
    try:
        return float(p.get("yoy_pct")) if p.get("yoy_pct") not in (None, "") else None
    except (TypeError, ValueError):
        return None


def case_profile(cv, cid):
    """Feature bundle of a case: metrics with YoY sign, action types, cites, sector, embedding."""
    d = cv["nodes"][cid]
    prof = {"metrics": {}, "situations": set(), "actions": set(), "sector": d.get("sector"), "emb": d.get("embedding"), "cites": set(),
            "target_quarter": d.get("target_quarter"), "result_form": d.get("result_form")}
    for i in cv["adjacency"].get(cid, []):
        e = cv["edges"][i]
        if e["u"] != cid:
            continue
        p = e["properties"]
        if e["predicate"] == "REPORTS":
            yoy = _yoy_float(p)
            cur = prof["metrics"].get(e["v"])
            if yoy is not None and (cur is None or str(p.get("period_end") or "") > str(cur[1] or "")):
                prof["metrics"][e["v"]] = (1 if yoy > 0 else -1, p.get("period_end"))
        elif e["predicate"] == "RESULTED_IN":
            yoy = _yoy_float(p)
            if yoy is not None:
                prof.setdefault("results", {})[e["v"]] = 1 if yoy > 0 else -1
        elif e["predicate"] == "SHOWS":
            prof["situations"].add(e["v"])
        elif e["predicate"] == "TOOK":
            prof["actions"].add(e["v"])
        elif e["predicate"] == "CITES":
            prof["cites"].add(e["v"])
    return prof


def metapath_precedents(cv, target_cid, k=5, sector=None, include_own=True, weights=None):
    """Score every resolved case by meta-path overlap with the target:
    Case-Metric-Case (same metric, same YoY sign), Case-SituationType-Case, Case-ActionType-Case, Case-Entity-Case,
    Case-Company-Sector-Company-Case, same-period comparability, embedding cosine as tiebreaker."""
    tp = case_profile(cv, target_cid)
    qt = cv["query_ticker"]
    cands = []
    for cid, d in cv["nodes"].items():
        if d.get("kind") != "Case" or cid == target_cid or not d.get("outcome_public"):
            continue
        if not include_own and d["ticker"] == qt:
            continue
        if sector and sector.lower() not in (d.get("sector") or "").lower():
            continue
        pp = case_profile(cv, cid)
        cos = None
        if tp["emb"] is not None and pp["emb"] is not None:
            x = np.asarray(tp["emb"], dtype=np.float32)
            y = np.asarray(pp["emb"], dtype=np.float32)
            cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))
        cands.append((cid, pp, cos))
    return score_metapath(tp, cands, k=k, weights=weights)


def score_metapath(tp, cands, k=5, weights=None):
    """Shared scoring (in-memory and LadybugDB backends). ``tp``/profiles: metrics {id: (sign, period_end)},
    situations, actions, cites, sector, target_quarter, result_form. ``cands``: [(case_id, profile, cosine or None)]."""
    W = weights or META_PATH_WEIGHTS
    out = []
    for cid, pp, cos in cands:
        shared = set(tp["metrics"]) & set(pp["metrics"])
        s_metric = (sum(1 for m in shared if tp["metrics"][m][0] == pp["metrics"][m][0]) / len(tp["metrics"])) if tp["metrics"] else 0.0
        s_situation = len(tp["situations"] & pp["situations"]) / len(tp["situations"]) if tp["situations"] else 0.0
        s_action = (len(tp["actions"] & pp["actions"]) / len(tp["actions"] | pp["actions"])) if (tp["actions"] | pp["actions"]) else 0.0
        s_cites = (len(tp["cites"] & pp["cites"]) / len(tp["cites"] | pp["cites"])) if (tp["cites"] | pp["cites"]) else 0.0
        s_sector = 1.0 if (tp["sector"] and tp["sector"] == pp["sector"]) else 0.0
        s_emb = float(cos) if cos is not None else 0.0
        s_period = 0.0
        if tp.get("target_quarter") is not None and tp["target_quarter"] == pp.get("target_quarter"):
            s_period += 0.5
        if tp.get("result_form") and tp["result_form"] == pp.get("result_form"):
            s_period += 0.5
        score = (W["metric_sign"] * s_metric + W["situation"] * s_situation + W["action_type"] * s_action + W["cites"] * s_cites + W["sector"] * s_sector
                 + W["same_period"] * s_period + W["embedding"] * max(s_emb, 0))
        out.append((score, cid, {"metric": round(s_metric, 2), "action": round(s_action, 2), "cites": round(s_cites, 2),
                                 "sector": s_sector, "period": s_period, "emb": round(s_emb, 2), "shared_metrics": len(shared),
                                 "situations": sorted(x[2:] for x in tp["situations"] & pp["situations"]),
                                 "actions": sorted(x[2:] for x in tp["actions"] & pp["actions"]),
                                 "shared_entities": len(tp["cites"] & pp["cites"])}))
    out.sort(key=lambda x: -x[0])
    return out[:k]


def project_flat(cg):
    """Collapse Case into Company: Ticker -> Entity edges carrying the case's provenance."""
    g = {"nodes": {}, "edges": [], "adjacency": {}, "entity_vecs": dict(cg.get("entity_vecs", {}))}
    case_of = {nid: d for nid, d in cg["nodes"].items() if d.get("kind") == "Case"}
    for nid, d in cg["nodes"].items():
        if d.get("kind") == "Case":
            continue
        g["nodes"][nid] = {"name": d["name"], "kind": "Ticker" if d["kind"] == "Company" else d["kind"],
                           **({"sector": d["sector"]} if d.get("sector") else {})}

    def add(u, v, pred, props):
        i = len(g["edges"])
        g["edges"].append({"u": u, "v": v, "predicate": pred, "properties": props})
        g["adjacency"].setdefault(u, []).append(i)
        g["adjacency"].setdefault(v, []).append(i)

    for e in cg["edges"]:
        if e["predicate"] in ("HAS_CASE", "PRECEDES"):
            continue
        if e["predicate"] == "IN_SECTOR":
            add(e["u"], e["v"], "IN_SECTOR", {**e["properties"], "file_date": None, "role": "situation"})
            continue
        c = case_of.get(e["u"])
        if c is None:
            continue
        is_res = e["predicate"] == "RESULTED_IN"
        p = dict(e["properties"])
        p.update({"file_date": c.get("result_known_date") if is_res else c["situation_date"],
                  "outcome": c.get("outcome"), "result_known_date": c.get("result_known_date"),
                  "role": "result" if is_res else ("action" if e["predicate"] in ("TOOK", "ACTS_ON") else "situation")})
        pred = {"SHOWS": "SHOWS", "REPORTS": p.get("original_predicate") or "REPORTED", "RESULTED_IN": "RESULTED_IN",
                "CITES": p.get("original_predicate") or "CITES",
                "TOOK": p.get("original_predicate") or "TOOK", "ACTS_ON": "ACTS_ON"}[e["predicate"]]
        add(f"T:{c['ticker']}", e["v"], pred, p)
    # sector edges need a file_date for the flat clamp: use the company's earliest case
    first = {}
    for d in case_of.values():
        first[d["ticker"]] = min(first.get(d["ticker"], d["situation_date"]), d["situation_date"])
    for e in g["edges"]:
        if e["predicate"] == "IN_SECTOR":
            e["properties"]["file_date"] = first.get(e["properties"].get("ticker"))
    return g


def case_schema(cg):
    kinds = Counter(d["kind"] for d in cg["nodes"].values())
    rel = Counter((cg["nodes"][e["u"]]["kind"], e["predicate"], cg["nodes"][e["v"]]["kind"]) for e in cg["edges"])
    acts = Counter(cg["nodes"][e["v"]]["name"] for e in cg["edges"] if e["predicate"] == "TOOK")
    return {"node_types": dict(kinds),
            "edge_types": [{"src": s, "predicate": p, "dst": d, "n": n} for (s, p, d), n in rel.most_common()],
            "action_types": dict(acts.most_common())}
