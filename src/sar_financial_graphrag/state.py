"""In-memory run state shared by the pipeline stages.

The notebook kept these as module globals (CASE_STORE, CHUNK_STORE, current_cases,
_SECTOR_BY_TICKER, REGISTRIES, CASE_GRAPH, UNIFIED_GRAPH, rows). They now live on one
``RunState`` object, ``STATE``, so a test or a notebook can reset it with ``STATE.reset()``.
"""
from __future__ import annotations

import threading

from .graph.registry import new_registries


class RunState:
    def __init__(self):
        self.reset()

    def reset(self):
        # per case: ticker, case_text, triples, result, situation_date, result_known_date, sector,
        # embedding, and (after populate) result_stmt_text, result_form, situation_form, target_label
        self.case_store: list[dict] = []
        self.case_store_lock = threading.Lock()
        # per chunk: text, vec, ticker, filing_date, chunk_id, result_known_date
        self.chunk_store: list[dict] = []
        self.chunk_store_lock = threading.Lock()
        self.chunk_vecs: dict[str, tuple] = {}    # text -> (text, vec), shared by the chunks of every case with that filing
        # target cases being predicted: "TICKER@T-1" -> {ticker, case_text, sit_tr, act_tr, situation_date, ...}
        self.current_cases: dict[str, dict] = {}
        self.current_cases_lock = threading.Lock()
        self.sector_by_ticker: dict[str, str | None] = {}
        self.cohorts: dict[str, str] = {} # ticker -> sector cohort (study runs)
        self._registries = None
        self.case_graph: dict | None = None # the case-centric HIN under study
        self.unified_graph: dict | None = None # flat Ticker -> Entity projection for the exploration tools
        self.plans: list[dict] = []
        self.rows: list[dict] = []
        self.rows_lock = threading.Lock()
        self.majority_class: str | None = None
        self.base_rate: float | None = None
        self.verify_report: dict | None = None
        self.summary: dict | None = None
        self.artifacts: dict[str, str] = {} # logical name -> local path (picked up by checkpoints)
        self.case_outcome_index: dict | None = None

    @property
    def registries(self):
        if self._registries is None:
            self._registries = new_registries()
        return self._registries


    @registries.setter
    def registries(self, value):
        self._registries = value

STATE = RunState()
