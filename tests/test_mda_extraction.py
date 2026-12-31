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


def one(line, chunk=CHUNK, filing_year=2025, company="Standex International Corp"):
    got = [tx.checked(t, chunk, filing_year, company)[0] for t in tx.parse_records(line, "SXI", 3)]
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
    ("PRODUCT_LAUNCH", "RELEASED", "CFPB rule", "the Consumer Financial Protection Bureau (CFPB) released a final rule reducing credit card late fees", None),
    ("PRODUCT_LAUNCH", "LAUNCHED", "Nucynta ER", "Hikma launched a generic version of Nucynta ER on March 11", None),
    ("OTHER_ACTION", "IMPLEMENTING", "cloud migration projects", "Some customers implementing cloud migration projects on a staged basis over time", None),
    ("OTHER_ACTION", "CREATE", "shareholder value", "create, improve, and enhance shareholder value", None),
    ("ACQUISITION", "ACQUIRED", "step-up basis in inventory", "The $13.6 million increase was primarily related to the step-up basis in inventory acquired from BDSI", None),
    ("ACQUISITION", "COMPLETED", "Azstarys Acquisition", "Collegium completed the Azstarys Acquisition on May 12, 2024", "ACQUISITION"),
    ("ACQUISITION", "ACQUIRED", "Sensor Solutions", "acquired Sensor Solutions", "ACQUISITION"),
    ("FINANCING", "REDUCED", "Long-term debt", "Long-term debt was reduced by $113 million through the voluntary redemption of the remaining 9.50% notes", "FINANCING"),
    ("CAPACITY_REDUCTION", "ACQUIRED", "Belbuca", "Upon closing of the BDSI Acquisition, we acquired Belbuca", "ACQUISITION"),
    ("OTHER_ACTION", "EXPOSED", "Foreign currency exchange rates", "we are exposed to fluctuations in foreign currency exchange rates", None)]


@pytest.mark.parametrize("claimed, verb, name, quote, want", REBUILD)
def test_the_models_real_answers_are_sorted_into_actions_and_facts(claimed, verb, name, quote, want):
    t = one(f"A|{claimed}|{verb}|{name}|Thing|{quote}", chunk=quote, filing_year=2024, company="Atlantic Union Collegium Teradata Kohl Standex Corp")
    assert (t["properties"].get("action_type") if t else None) == want


def test_changing_a_check_does_not_ask_the_model_again(monkeypatch, tmp_path):
    monkeypatch.setattr(tx.cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tx, "chunk_document_two_stage", lambda text, **k: [{"chunk_id": 1, "content": text}])
    monkeypatch.setattr(tx, "resolve_pronouns", lambda text, *a, **k: text)
    calls = []
    monkeypatch.setattr(tx, "or_chat", lambda *a, **k: calls.append(1) or ("A|ACQUISITION|ACQUIRED|Orbit Labs|Company|we acquired Orbit Labs today.", "stop"))
    assert len(tx.extract_filing("we acquired Orbit Labs today.", {"ticker": "A"}, cache_key="f")[0]) == 1
    monkeypatch.setattr(tx, "checked", lambda *a: (None, "new rule"))
    kept, _, n = tx.extract_filing("we acquired Orbit Labs today.", {"ticker": "A"}, cache_key="f")
    assert not kept and n["new rule"] == 1 and len(calls) == 1


@pytest.mark.parametrize("line, verb, atype", [
    ("A|ACQUISITION|ACQUIRED|Nascent Technology Manufacturing|Company|we acquired Nascent Technology Manufacturing", "ACQUIRED", "ACQUISITION"),
    ("A|MARKET_ENTRY|EXPANDED_INTO|Nascent Technology|Company|we acquired Nascent Technology Manufacturing", "ACQUIRED", "ACQUISITION"),
    ("A|PRICE_INCREASE|RAISED|Belbuca prices|Product|We raised prices on Belbuca in January", "RAISED", "PRICE_INCREASE"),
    ("A|MARKET_ENTRY|CLOSE|underperforming stores|Facility|We will close 27 underperforming stores by April 2025", "CLOSE", "CAPACITY_REDUCTION")])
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


def test_the_date_is_read_from_the_sentence_when_the_quote_leaves_it_out():
    chunk = "We commercially launched Xtampza ER in June 2016. We commercially launched Zurnai in March 2025."
    old = one("A|PRODUCT_LAUNCH|LAUNCHED|Xtampza ER|Product|We commercially launched Xtampza ER", chunk)
    new = one("A|PRODUCT_LAUNCH|LAUNCHED|Zurnai|Product|We commercially launched Zurnai", chunk)
    assert old["properties"]["role"] == "situation" and new["properties"]["role"] == "action"


@pytest.mark.parametrize("chunk, prose", [
    ("Results of Operations", False), ("Results of Operations for the Three Months Ended September 30, 2025", False),
    ("Cost of merchandise sold  2,349  2,541  (192)  6,638\nGross margin  $1,494  $1,511", False),
    ("\u2022 Long-term debt was reduced by $113 million through the redemption of the remaining notes due May 15, 2025.", True),
    ("We closed two plants.", True), ("Net sales\n\nWe acquired McStarlite Co., a maker of formed metal parts for aerospace customers.", True)])
def test_headings_and_tables_are_not_sent_to_the_model(chunk, prose):
    assert tx.has_prose(chunk) is prose


def test_accounting_policies_give_way_to_the_business_text():
    policies = "CRITICAL ACCOUNTING ESTIMATES\n\nWe prepare statements under GAAP.\n\nAllowance for Loan Losses\n\nThe ALLL is an estimate.\n\n"
    business = "We completed our merger with American National. " * 40
    got = drop_disclaimers(policies + "RESULTS OF OPERATIONS\n\n" + business)
    assert "ALLL" not in got and got.count("American National") == 40
    assert "We bought a bank" in drop_disclaimers(policies + "We bought a bank. " * 200)      # no title: nothing is lost


def _role_and_type(verb, name, quote, claimed="OTHER_ACTION"):
    t = {"subject": {"name": "A"}, "predicate": verb, "object": {"name": name, "label": "Thing"},
         "properties": {"role": "action", "category": claimed, "quote": quote, "chunk_id": 1}}
    p = tx.checked(t, quote)[0]["properties"]
    return p.get("action_type") or p["role"]


def test_action_types_of_the_full_mda_trial():
    assert _role_and_type("COMPLETED", "Bearing Insurance", "completed the sale of our equity interest in Bearing Insurance") == "DIVESTITURE"
    assert _role_and_type("ENTERED", "Third Amended & Restated Credit Agreement", "entered into a Third Amended & Restated Credit Agreement") == "FINANCING"
    assert _role_and_type("WIND_DOWN", "China operations", "wind-down of direct operations in China") == "MARKET_EXIT"
    assert _role_and_type("DECLARED", "cash dividend", "declared a quarterly cash dividend") == "situation"         # nothing changed
    assert _role_and_type("COMPLETED", "loans", "completed the sale of residential loans to investors") == "situation"     # no known kind
    assert _role_and_type("ACQUIRED", "BDSI products", "products acquired from BDSI") == "situation"
    assert _role_and_type("ACQUIRED", "Belbuca", "we acquired from BDSI the rights to Belbuca") == "ACQUISITION"


def test_action_types_say_what_the_quote_says():
    """Quotes of the 75-firm build that were OTHER_ACTION or of a wrong type."""
    for verb, name, quote, want in [
        ("ENTERED", "European hydraulics business", "entered into a definitive agreement to sell its European hydraulics business", "DIVESTITURE"),
        ("CLOSED", "Elo7", "we closed the sale of the parent holding company of Elo7", "DIVESTITURE"),
        ("PURCHASED", "Zelman", "the Company purchased the remaining 25% interest in Zelman", "ACQUISITION"),
        ("CLOSED", "GRIID", "we closed on our acquisition of GRIID", "ACQUISITION"),
        ("TERMINATED", "Facility Agreements", "the Company terminated the Facility Agreements", "FINANCING"),
        ("ENTERED", "factoring agreement", "we entered into a factoring agreement with a financial institution", "FINANCING"),
        ("REPURCHASED", "2026 Notes", "we repurchased $80.0 million aggregate principal amount of our 2026 Notes", "FINANCING"),
        ("PURCHASED", "shares", "the Company purchased 111,977 shares of Class A common stock", "BUYBACK"),
        ("APPROVED", "2025 Plan", "our Board of Directors approved a reduction in force plan, or the 2025 Plan", "COST_PROGRAM"),
        ("SUBMITTED", "MAA", "we submitted a marketing authorization application, or MAA, to the EMA", "REGULATORY_FILING"),
        ("CLOSED", "communities", "we closed 47 communities", "CAPACITY_REDUCTION"),
        ("IMPLEMENTED", "opening offers", "we implemented price increases to each of our opening offers", "PRICE_INCREASE"),
    ]:
        assert _role_and_type(verb, name, quote) == want, quote


def test_no_action_is_left_as_other():
    """Quotes of the 75-firm build that no keyword recognised; what names no kind of decision is a situation fact."""
    for verb, name, quote, want in [
        ("INTEGRATED", "aftermarket business", "The aftermarket business was integrated into our Commercial Vehicle segment", "REORGANIZATION"),
        ("INITIATED", "Phase 2 study", "We initiated a Phase 2 study of PTC518 for the treatment of HD", "R_AND_D"),
        ("ANNOUNCED", "Cleveland service", "announced new service to Cleveland", "MARKET_ENTRY"),
        ("ENTERED", "capped call transactions", "we entered into privately negotiated capped call transactions", "FINANCING"),
        ("EXECUTED", "power supply agreements", "executed long-term power supply agreements totaling 285 megawatts", "LICENSE_OR_SUPPLY"),
        ("SIGNED", "New York headquarters", "we signed a 10-year lease for a new corporate headquarters in New York", "LEASE"),
        ("EXPANDED", "sales force", "expanded the size of our sales force", "WORKFORCE_EXPANSION"),
        ("AGREED", "equityholders", "we also agreed to pay the former Mobius equityholders", "situation"),
        ("ADOPTED", "policy limits", "the Company has adopted a policy limit of -10% for a 100 basis point change", "situation"),
    ]:
        assert _role_and_type(verb, name, quote) == want, quote


def test_routine_business_is_no_action():
    for verb, name, quote in [
        ("SELL", "accessories", "we sell hardware tracking devices and accessories"),
        ("INVEST", "money market funds", "We typically invest funds held for clients in money market funds"),
        ("AWARDED", "stock options", "stock options and restricted stock units are awarded to employees"),
        ("DISCONTINUED", "oncology business", "the results of our oncology business have been reflected as discontinued operations"),
        ("ISSUED", "guidance", "the federal banking regulators have issued guidance for those institutions"),
        ("RELEASED", "valuation allowance", "we released $58.7 million of our valuation allowance"),
    ]:
        assert _role_and_type(verb, name, quote) == "situation", quote
    assert _role_and_type("OPEN", "stores", "We plan to open 65 new stores this year") == "CAPACITY_EXPANSION"
    t = {"subject": {"name": "A"}, "predicate": "REPURCHASE", "object": {"name": "common stock", "label": "Thing"},
         "properties": {"role": "action", "category": "BUYBACK", "quote": "whether we repurchase more shares of common stock", "chunk_id": 1}}
    assert tx.checked(t, t["properties"]["quote"]) == (None, "hypothetical")


def test_what_was_not_done_is_no_action():
    for verb, quote in [("REPURCHASED", "we have not repurchased any shares under the 2024 stock repurchase program"),
                        ("DECLARED", "we have never declared or paid dividends")]:
        t = {"subject": {"name": "A"}, "predicate": verb, "object": {"name": "shares or dividends", "label": "Thing"},
             "properties": {"role": "action", "category": "BUYBACK", "quote": quote, "chunk_id": 1}}
        assert tx.checked(t, quote) == (None, "the quote says it was not done")
    assert _role_and_type("REPURCHASED", "shares", "we repurchased shares that were not retired") == "BUYBACK"
