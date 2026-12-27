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


def one(line):
    got = [tx.checked(t, CHUNK) for t in tx.parse_records(line, "SXI", 3)]
    return got[0] if got and got[0] else None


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
    "A|MARKET_ENTRY|EXPANDED_INTO|Electronics|Segment|We have five reportable segments: Electronics and Engraving",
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
