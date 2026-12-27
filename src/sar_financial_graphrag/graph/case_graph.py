"""Case-centric HIN: Company / Sector / Case / Metric / ActionType / Entity.

A case-based-reasoning case (problem -> solution -> outcome; Aamodt & Plaza, 1994) reified as an
event node (W3C n-ary pattern, EventKG/SEM), with XBRL's fact model for the numeric layer::

    Company --IN_SECTOR--> Sector
    Company --HAS_CASE---> Case {ticker, situation_date, result_known_date, outcome*, fiscal}
    Case ----PRECEDES----> Case          same company, previous window
    Case ----REPORTS-----> Metric        situation: valid time <= anchor quarter
    Case ----RESULTED_IN-> Metric        result: valid time = target quarter, known_at = result filing
    Case ----TOOK--------> ActionType    closed taxonomy
    Case ----ACTS_ON-----> Entity        the action's object
    Case ----CITES-------> Entity        qualitative situation facts
    * outcome visible iff result_known_date <= T-1

SAR is structural: REPORTS/CITES = situation, TOOK/ACTS_ON = action, outcome = result. The flat
Ticker->Entity graph used by the exploration tools is a projection (``project_flat``).
"""
from __future__ import annotations

