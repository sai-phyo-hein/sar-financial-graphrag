from sar_financial_graphrag.agents.retrieval import retrieve_precedent_cases_memory
from sar_financial_graphrag.graph.case_graph import build_case_graph, case_id, case_view, metapath_precedents, project_flat
from sar_financial_graphrag.graph.flat import largest_component_fraction, point_in_time_view
from sar_financial_graphrag.state import STATE


def _build():
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    return STATE.case_graph


def test_case_graph_schema(world):
    cg = _build()
    kinds = {d["kind"] for d in cg["nodes"].values()}
    assert {"Company", "Case", "Sector", "ActionType", "Metric"} <= kinds
    preds = {e["predicate"] for e in cg["edges"]}
    assert {"HAS_CASE", "REPORTS", "TOOK", "ACTS_ON", "IN_SECTOR", "PRECEDES"} <= preds
    # all companies' "Revenues" resolve to ONE shared metric node
    rev_nodes = {e["v"] for e in cg["edges"] if e["predicate"] == "REPORTS"}
    assert len(rev_nodes) == 1
    assert largest_component_fraction(STATE.unified_graph)["n_components"] == 1


def test_case_view_hides_unpublished_outcomes(world):
    cg = _build()
    cv = case_view(cg, "TGT", world["t1"])
    later = cv["nodes"][case_id("BBB", "2025-06-01")]
    assert later["outcome_public"] is False and "outcome" not in later
    assert cv["nodes"][case_id("AAA", "2024-05-01")]["outcome"] == "yes"
    assert cv["nodes"][case_id("TGT", world["t1"])]["is_target"] is True


def test_metapath_prefers_same_sign_same_action(world):
    cg = _build()
    cv = case_view(cg, "TGT", world["t1"])
    ranked = metapath_precedents(cv, case_id("TGT", world["t1"]), k=5)
    assert [cv["nodes"][cid]["ticker"] for _, cid, _ in ranked][0] == "AAA"
    assert all(cv["nodes"][cid].get("outcome_public") for _, cid, _ in ranked)
    hits = retrieve_precedent_cases_memory("TGT", world["t1"])
    assert hits[0][1]["ticker"] == "AAA" and "_metapath" in hits[0][1]


def test_flat_view_strips_future_outcomes(world):
    _build()
    v = point_in_time_view(STATE.unified_graph, "TGT", world["t1"])
    for e in v["edges"]:
        p = e["properties"]
        if p.get("ticker") == "TGT" and p.get("role") != "result":
            assert "outcome" not in p
    assert any(e["properties"].get("outcome") == "yes" and e["properties"]["ticker"] == "AAA" for e in v["edges"])
