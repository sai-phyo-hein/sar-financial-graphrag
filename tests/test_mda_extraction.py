"""An action must be something the filing says the company did. In the first trials a small model turned
disclaimers, dates and market lists into "EXPANDED_INTO" actions."""
import pytest

from sar_financial_graphrag.extraction import triples as tx
from sar_financial_graphrag.sec.statements import drop_disclaimers

CHUNK = """On November 18, 2024, we acquired Nascent Technology Manufacturing, which designs high-reliability magnetics components.
Net sales decreased 8.8% in the third quarter, driven by a decrease in average transaction value of approximately 6%.
We will close 27 underperforming stores by April 2025. We raised prices on Belbuca in January.
Kohl's Board of Directors declared a quarterly cash dividend on the common stock of $0.50 per share.
We may acquire other businesses in the medical market. We are exposed to the risks associated with foreign cash repatriation.
Statements that are not historical are forward-looking statements. We have five reportable segments: Electronics and Engraving."""


def one(line, chunk=CHUNK, filing_year=2025):
    got = [tx.checked(t, chunk, filing_year)[0] for t in tx.parse_records(line, "SXI", 3)]
    return got[0] if got and got[0] else None


# what the 8B model answered in the 5-firm rebuild: (type claimed, verb, object, quote, type it should get or None)
REBUILD = [
    ("PARTNERSHIP", "ISSUED", "ASU 2023-02", "the FASB issued ASU No. 2023-02 Investments - Equity Method and Joint Ventures (Topic 323)", None),
    ("OTHER_ACTION", "COMPLETED", "American National", "Atlantic Union Bankshares Corp completed our merger with American National", "ACQUISITION"),
    ("OTHER_ACTION", "CONSIDER", "national retail sales", "consider various national economic variables in developing the ALLL, including national retail sales", None),
    ("CAPEX_INVESTMENT", "WILL_ENABLE", "Cash and cash equivalents", "will enable us to fund our capital expenditure requirements with cash", None),
    ("R_AND_D", "REDIRECTED", "Research and Development", "redirected resources from research and development activities", "R_AND_D"),
    ("OTHER_ACTION", "RELATED", "gross-to-net adjustments", "higher gross-to-net adjustments primarily related to provisions for rebates", None),
    ("OTHER_ACTION", "BEGAN_SHIPPING", "Nucynta Products", "began shipping and recognizing product revenue on the Nucynta Products in January 2018", None),
    ("PARTNERSHIP", "ENTERED", "Authorized generic agreement", "have entered into an authorized generic agreement with Hikma Pharmaceuticals USA Inc.", "PARTNERSHIP"),
    ("OTHER_ACTION", "CONTINUED", "outdoor success", "the quarter saw continued success in outdoor", None),
    ("OTHER_ACTION", "OUTLOOK", "2025 Financial and Capital Allocation", "2025 Financial and Capital Allocation Outlook", None),
    ("ACQUISITION", "ENTERED", "definitive agreement", "entered into a definitive agreement to acquire privately-held, Japanese-based Sanyu Switch Co., Ltd.", "ACQUISITION"),
    ("PRODUCT_LAUNCH", "RELEASED", "Teradata ask.ai", "Teradata ask.ai, a new capability that was released for use by select customers", "PRODUCT_LAUNCH"),
    ("OTHER_ACTION", "CALCULATED", "cloud net expansion rate", "The cloud net expansion rate is calculated by taking the average of the quarterly rate", None),
    ("OTHER_ACTION", "EXPOSED", "Foreign currency exchange rates", "we are exposed to fluctuations in foreign currency exchange rates", None)]


@pytest.mark.parametrize("claimed, verb, name, quote, want", REBUILD)
def test_the_models_real_answers_are_sorted_into_actions_and_facts(claimed, verb, name, quote, want):
    t = one(f"A|{claimed}|{verb}|{name}|Thing|{quote}", chunk=quote, filing_year=2024)
    assert (t["properties"].get("action_type") if t else None) == want


def test_changing_a_check_does_not_ask_the_model_again(monkeypatch, tmp_path):
    monkeypatch.setattr(tx.cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tx, "chunk_document_two_stage", lambda text, **k: [{"chunk_id": 1, "content": text}])
    monkeypatch.setattr(tx, "resolve_pronouns", lambda text, *a, **k: text)
    calls = []
    monkeypatch.setattr(tx, "or_chat", lambda *a, **k: calls.append(1) or ("A|ACQUISITION|ACQUIRED|Orbit Labs|Company|we acquired Orbit Labs today", "stop"))
    assert len(tx.extract_filing("we acquired Orbit Labs today", {"ticker": "A"}, cache_key="f")[0]) == 1
    monkeypatch.setattr(tx, "checked", lambda *a: (None, "new rule"))
    kept, _, n = tx.extract_filing("we acquired Orbit Labs today", {"ticker": "A"}, cache_key="f")
    assert not kept and n["new rule"] == 1 and len(calls) == 1


@pytest.mark.parametrize("line, verb, atype", [
    ("A|ACQUISITION|ACQUIRED|Nascent Technology Manufacturing|Company|we acquired Nascent Technology Manufacturing", "ACQUIRED", "ACQUISITION"),
    ("A|MARKET_ENTRY|EXPANDED_INTO|Nascent Technology|Company|we acquired Nascent Technology Manufacturing", "ACQUIRED", "ACQUISITION"),
    ("A|PRICE_INCREASE|RAISED|Belbuca prices|Product|We raised prices on Belbuca in January", "RAISED", "PRICE_INCREASE"),
    ("A|MARKET_ENTRY|CLOSE|underperforming stores|Facility|We will close 27 underperforming stores by April 2025", "CLOSE", "CAPACITY_REDUCTION"),
    ("A|DIVIDEND_CHANGE|DECLARED|quarterly dividend|Dividend|declared a quarterly cash dividend on the common stock", "DECLARED", "OTHER_ACTION")])
def test_an_action_gets_the_verb_and_type_its_quote_supports(line, verb, atype):
    t = one(line)
    assert (t["predicate"], t["properties"]["action_type"], t["properties"]["role"]) == (verb, atype, "action")


@pytest.mark.parametrize("line", [
    "A|MARKET_ENTRY|EXPANDED_INTO|forward-looking statements|Concept|Statements that are not historical are forward-looking statements",
    "A|MARKET_ENTRY|EXPANDED_INTO|November 18, 2024|Date|On November 18, 2024, we acquired Nascent Technology Manufacturing",
    "A|MARKET_ENTRY|EXPANDED_INTO|medical market|Market|We may acquire other businesses in the medical market",
    "A|MARKET_ENTRY|EXPANDED_INTO|foreign cash repatriation|Risk|exposed to the risks associated with foreign cash repatriation",
    "A|ACQUISITION|ACQUIRED|Orbit Labs|Company|we completed the purchase of Orbit Labs",        # the prompt's own example
    "A|ACQUISITION|ACQUIRED|Acme|Company|we acquired Nascent Technology Manufacturing",
    "A|ACQUISITION|ACQUIRED|Nascent|Company|"])
def test_what_the_filing_does_not_say_was_done_is_rejected(line):
    assert one(line) is None


def test_a_result_is_a_situation_fact_and_not_an_action():
    quote = "Net sales decreased 8.8% in the third quarter, driven by a decrease in average transaction value"
    for line in (f"A|OTHER_ACTION|DECREASED|average transaction value|Metric|{quote}",
                 f"F|DRIVER|DECREASED|average transaction value|Driver|{quote}"):
        t = one(line)
        assert t["properties"]["role"] == "situation" and "action_type" not in t["properties"]


def test_disclaimers_are_dropped_and_the_business_text_is_kept():
    text = ("Item 2. Management\u2019s Discussion\n\nThis discussion should be read in conjunction with our statements.\n\n"
            "FORWARD-LOOKING STATEMENTS\n\nCertain statements are \u201cforward-looking statements\u201d. Results may differ, including effects of:\n\n"
            "\u2022  market interest rates;\n \u2500\u2500\u2500\u2500\u2500\n\n-54-\n\n\u2022  the failure to close our merger; and\n\n\u2022  other factors.\n\n"
            "Overview\n\nWe closed the merger with Sandy Spring.\n\n Net sales            $3,507\n \u2500\u2500\u2500\u2500\n Other          203")
    got = drop_disclaimers(text)
    assert got == ("Item 2. Management\u2019s Discussion\n\nOverview\n\nWe closed the merger with Sandy Spring.\n\n"
                   "Net sales  $3,507\n Other  203")
