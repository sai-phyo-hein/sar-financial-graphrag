from sar_financial_graphrag.graph.case_graph import build_case_graph, case_id
from sar_financial_graphrag.graph.ladybug_store import (
    connect,
    read_case_graph,
    resolved_precedents,
    shared_metric_sign_matches,
    write_case_graph_file,
)
from sar_financial_graphrag.state import STATE


def test_round_trip_and_point_in_time_queries(world, tmp_path):
    cg = build_case_graph(STATE.case_store, STATE.registries)
    db = str(tmp_path / "g.lbdb")
    counts = write_case_graph_file(cg, db)
    assert counts["SarCase"] == 4 and counts["Company"] == 3

    back = read_case_graph(db)
    assert set(back["nodes"]) == set(cg["nodes"])
    assert len(back["edges"]) == len(cg["edges"])
    assert back["nodes"][case_id("AAA", "2024-05-01")]["kind"] == "Case"

    _, conn = connect(db)
    pool = resolved_precedents(conn, "TGT", world["t1"])
    assert {r["ticker"] for r in pool} == {"AAA", "BBB"} and len(pool) == 2   # later BBB case excluded
    matches = shared_metric_sign_matches(conn, case_id("TGT", world["t1"]), world["t1"])
    assert [m["ticker"] for m in matches] == ["AAA"]                           # same positive YoY sign only
