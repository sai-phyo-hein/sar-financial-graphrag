"""Build then measure in one process (what ``sar-graphrage run`` does).

The two halves also run on their own: ``build.run_build`` (``sar-graphrag build``) and
``measure.run_measure`` (``sar-graphrag measure``), which loads the saved build.
"""
from __future__ import annotations

from . import config as cfg
from .build import run_build
from .measure import graph_report, predict, run_measure, verify


def run_all(tickers=None, stop_after=None):
    """``stop_after`` in {plan, populate, graph, predict}."""
    run_build(tickers, stop_after=stop_after if stop_after in ("plan", "populate") else None)
    if stop_after in ("plan", "populate", "graph"):
        return
    if stop_after == "predict":
        graph_report()
        if cfg.RUN_VERIFY:
            verify()
        predict()
        return
    run_measure(load=False)
