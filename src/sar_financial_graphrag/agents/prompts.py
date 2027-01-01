"""Agent system prompts (final 7d versions). The situation/action vocabulary appears ONLY in the
SAR arm's prompt, so the untyped arm never learns roles exist."""
from __future__ import annotations

from .. import config as cfg

DATA_DESC_PLAINTEXT = (
    "WHAT DATA IS AVAILABLE:\n"
    "- CHUNKS: raw text from 10-Q/10-K filings. Your first two results are ALREADY IN YOUR NOTES:\n"
    "  {TICKER}'s own filing text (outcome hidden), and the RESOLVED cases with the most similar text -- other\n"
    "  companies and {TICKER}'s own earlier years -- each with its OUTCOME (yes/no).\n"
)
DATA_DESC_GRAPH = (
    "WHAT DATA IS AVAILABLE:\n"
    "- A typed graph of filing facts. Your first three results are ALREADY IN YOUR NOTES: a card of\n"
    "  {TICKER}'s current situation (metrics with values and YoY changes; outcome hidden), and\n"
    "  cards of the most similar RESOLVED cases -- other companies and {TICKER}'s own earlier\n"
    "  years -- each with its OUTCOME (yes/no) and the nodes that link it to {TICKER}; and PATHS:\n"
    "  how often cases that share {TICKER}'s nodes, at any company, resolved yes or no.\n"
)
DATA_DESC_ANALOGICAL = (
    "WHAT DATA IS AVAILABLE:\n"
    "- FACTOR PROFILES: each case is summarised as eight factors, each with a direction (positive /\n"
    "  uncertain / negative) and a confidence, plus its revenue figures. Your first two results are\n"
    "  ALREADY IN YOUR NOTES: {TICKER}'s own profile (outcome hidden), and the most analogous\n"
    "  RESOLVED cases by profile -- other companies and {TICKER}'s own earlier years -- each with\n"
    "  its OUTCOME (yes/no).\n"
)
PROTOCOL_ANALOGICAL = (
    "TOOLS (one CALL per line):\n"
    "  CALL|analogues|k=<n>;sector=<substr>;include_own=<yes|no>   re-retrieve analogous cases\n"
    "  CALL|profile   {TICKER}'s own profile again\n"
)
PROTOCOL_PLAINTEXT = (
    "TOOLS (one CALL per line):\n"
    "  CALL|get_chunks|query=<question>;ticker=<ticker>;current=yes|no;k=<n>;offset=<n>   more text (current=yes: {TICKER}'s latest window only)\n"
    "  CALL|precedent_chunks|query=<question>;k=<cases>;per_case=<n>           more text from the precedent cases\n"
)
PROTOCOL_GRAPH = (
    "TOOLS (one CALL per line):\n"
    "  CALL|compare|metric=<metric name from the cards>        target vs each precedent on one metric\n"
    "  CALL|paths|from=<shared node>;through=<shared node>   outcomes of all cases that have both\n"
    "  CALL|precedent_cases|k=<n>;sector=<substr>;include_own=<yes|no>   re-retrieve precedents\n"
    "  CALL|neighbors|entity=<name>;ticker=<t>;year=<y>       every fact on an entity\n"
    "  CALL|precedents|metric=<exact name>   CALL|precedent_metrics|contains=<substr>   CALL|path|from=<a>;to=<b>\n"
)
PROTOCOL_COMMON = (
    "\nAFTER EACH CALL you receive the result ONCE and must write NOTE|<the concrete numbers, YoY\n"
    "changes, tickers and outcomes it contains>. Results are then discarded; NOTES are your memory.\n"
    "A note that repeats an earlier note is refused; an identical call is refused. Up to {maxcalls}\n"
    "calls in total. When ready:\n"
    "  DECIDE|<reason>|yes   or   DECIDE|<reason>|no\n"
    "The reason comes first and is worked out step by step: {TICKER}'s change to beat, its latest reported\n"
    "change, whether that is above or below, and what the cases that looked like it did next. Then yes or\n"
    "no, as it follows from the reason.\n"
    "The reason MUST cite (a) {TICKER}'s own numbers and (b) at least one precedent with its outcome.\n"
    "yes = {TICKER}'s year-over-year revenue change for {PERIOD} will EXCEED the change to beat\n"
    "(drift-adjusted positive); no = it will not. DECIDE|<reason>|abstain only if\n"
    "the precedents genuinely conflict or none exist. Emit exactly ONE line per turn."
)
# Defines the tags and nothing else: advice on HOW to use them would be a second difference between the
# graph arms, and H could no longer be attributed to the typing.
SAR_ROLE_GUIDANCE = (
    "\nFacts are tagged by ROLE: [SITUATION] = a company's state and metrics; [ACTION] = decisions it\n"
    "made; [RESULT] = what a precedent reported in the following period."
)


def period_text(annual, period=None):
    when = f"{period.partition('ending ')[1]}{period.partition('ending ')[2]}, not reported yet" if period else ""
    if annual:
        return f"the target fiscal year ({when + '; ' if when else ''}its 10-K reports the full year, not the last quarter)"
    return "the target quarter" + (f" ({when})" if when else "")


def agent_system_prompt(kind, ticker=None, question=None, annual=False, period=None):
    """kind: plaintext | analogical | simple | sar. With ``ticker`` the {TICKER} placeholder is filled. ``question``: the
    target's question in numbers (``question.question_line``), the same text in every arm. ``annual``: the outcome is a full year.
    ``period``: the one to forecast (``question.outcome_period``)."""
    header = (
        "You are a financial forecasting agent predicting company {TICKER}.\n"
        "QUESTION: will {TICKER}'s revenue for {PERIOD} beat its own recent trend --\n"
        "is the drift-adjusted year-over-year change positive (yes) or not (no)? That is: will its\n"
        "year-over-year change be larger than the change of the same period one year earlier, the\n"
        "CHANGE TO BEAT? The period of the change to beat is already reported; it is NOT the one you forecast.\n"
        + (f"{{TICKER}} {question}\n\n" if question else "\n") +
        "You stand at T-1: everything filed on or before T-1 is visible, nothing after.\n\n"
        "HOW TO WORK:\n"
        "  1. From the notes, state {TICKER}'s change to beat and the changes reported since.\n"
        "  2. For each precedent, note whether its trajectory looked like {TICKER}'s and how it resolved.\n"
        + ("  3. Optionally CALL compare on the 1-2 decisive metrics.\n" if kind in ("simple", "sar") else
           "  3. Optionally CALL a tool for what is still missing.\n") +
        "  4. DECIDE, weighing precedents by similarity; {TICKER}'s own earlier windows count.\n\n")
    proto = {"plaintext": PROTOCOL_PLAINTEXT, "analogical": PROTOCOL_ANALOGICAL}.get(kind, PROTOCOL_GRAPH)
    data_desc = {"plaintext": DATA_DESC_PLAINTEXT, "analogical": DATA_DESC_ANALOGICAL}.get(kind, DATA_DESC_GRAPH)
    if kind == "simple":
        data_desc = data_desc.replace("A typed graph", "A graph")   # the untyped arm is not told edges are typed
    parts = [header, data_desc, "\n", proto, PROTOCOL_COMMON.replace("{maxcalls}", str(cfg.AGENT_MAX_TOOL_CALLS))]
    if kind == "sar":
        parts.append(SAR_ROLE_GUIDANCE)
    out = "".join(parts)
    out = out.replace("{PERIOD}", period_text(annual, period))
    return out.replace("{TICKER}", str(ticker)) if ticker is not None else out


FULLCTX_SYSTEM_PROMPT = (
    "You are a financial forecasting engine. Below are ALL relevant precedent cases from "
    "other, anonymized companies -- each is a past situation with its KNOWN outcome (whether "
    "that company beat its own recent revenue trend: yes/no). Using these precedents, predict "
    "whether the TARGET company will beat its own recent revenue trend for the target quarter. "
    "Reason over the precedents, then end with exactly one line: FINAL: yes  or  FINAL: no."
)
