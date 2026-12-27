from sar_financial_graphrag.agents.analogical import retrieve_analogues, tool_analogues
from sar_financial_graphrag.agents.loop import run_agent
from sar_financial_graphrag.build.steps import build_profiles
from sar_financial_graphrag.extraction.profiles import FACTORS, kl_divergence, outcomes, parse_profile, profile_input

from .test_agent_loop import ScriptedChat


def test_factors_are_eight_of_defines_own():
    define_table1 = {"Economic Health", "Market Sentiment and Investor Psychology", "Political Events and Government Policies",
                     "Natural Disasters and Black Swan Events", "Geopolitical Issues", "Mergers and Major Acquisitions",
                     "Regulatory Changes and Legal Issues", "Financial Health", "Company Growth", "Company Product Launches",
                     "Supply Chain", "Technological Innovation", "Historical Earnings Per Share (EPS)", "Historical Revenue",
                     "Historical Stock Prices"}
    assert len(FACTORS) == 8 and set(FACTORS) <= define_table1
    assert outcomes("Historical Revenue") == ("bullish", "stable", "bearish")
    assert outcomes("Financial Health") == ("positive-outlook", "unknown-or-uncertain")


def test_parse_profile_normalises_and_fills_missing_factors():
    text = ("FACTOR|Economic Health|positive-outlook=very likely|unknown-or-uncertain=very unlikely|grew 12%\n"
            "FACTOR|historical revenue|Bullish=likely|stable=somewhat likely|bearish=unlikely|up three quarters\n"
            "FACTOR|Financial Health|positive-outlook=likely|unknown-or-uncertain=banana|bad phrase\n"
            "noise line")
    p = parse_profile(text)
    assert set(p) == set(FACTORS)
    assert p["Economic Health"]["p"]["positive-outlook"] == 6 / 7 and p["Economic Health"]["summary"] == "grew 12%"
    assert p["Historical Revenue"]["p"] == {"bullish": 5 / 11, "stable": 4 / 11, "bearish": 2 / 11}
    assert p["Financial Health"]["p"]["positive-outlook"] == 1 / 2      # unparseable -> uniform
    assert kl_divergence(p, p) == 0


def test_profile_input_never_contains_result_facts(world):
    tr = world["cases"][0]["triples"] + [{"subject": {"name": "AAA"}, "predicate": "RESULTED_IN",
                                          "object": {"name": "Revenues"}, "properties": {"role": "result", "value": 999}}]
    txt = profile_input(tr)
    assert "999" not in txt and "SITUATION" not in txt and "ACTION" not in txt


def test_analogues_are_point_in_time_and_ranked_by_profile(world):
    build_profiles()
    hits = retrieve_analogues("TGT", world["t1"])
    assert [(c["ticker"], c["result"]) for _, c in hits] == [("AAA", "yes"), ("BBB", "no")]   # later BBB case excluded
    assert hits[0][0] < hits[1][0]
    out = tool_analogues("TGT", world["t1"], include_own=False, sector="chem")
    assert "ANALOGUE AAA" in out and "BBB" not in out


def test_analogical_arm_runs_with_no_graph_and_no_roles(world):
    build_profiles()
    chat = ScriptedChat("DECIDE|yes|TGT revenue 200 YoY +12.0% like AAA which resolved yes")
    d, notes, n = run_agent("analogical", None, "TGT", world["t1"], "test", chat=chat)
    assert d == "yes" and n == 2
    assert "TARGET TGT" in chat.prompts[0][1] and "ANALOGUE AAA" in chat.prompts[1][1]
    for system, user in chat.prompts:
        for word in ("[SITUATION]", "[ACTION]", "role=", "neighbors", "graph"):
            assert word not in system and word not in user, word
