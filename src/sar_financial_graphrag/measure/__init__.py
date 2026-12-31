"""Measuring the system, following the revised proposal ("Reasoning by Precedent").

* ``graph_quality``    -- O2 Verify: connectivity and network schema of the built graph
* ``extraction_check`` -- O2 Verify: sampled LLM-judge correctness / coverage of the extracted triples
* ``backtest``         -- O3 / O4: the agent arms forecast each target at T-1 with its result withheld,
                          scored against the drift-adjusted-sign label
* ``evaluation``       -- the pre-registered statistics on those predictions (base rate, Wilson CIs,
                          MCC, balanced accuracy, McNemar, abstention = incorrect)
"""
from .backtest import feasibility_report, predict, run_evaluation
from .extraction_check import verify
from .graph_quality import graph_report

__all__ = ["graph_report", "verify", "predict", "run_evaluation", "feasibility_report", "run_measure"]


def run_measure(run_id=None, verify_extraction=None, load=True, draw=True, trial=None):
    """Measure a built run. With ``load`` the saved build for ``run_id`` is loaded first (default: RUN_ID
    if that run has a saved build, else the most recent saved build); pass ``load=False`` when the
    build is already in memory (``sar-graphrag run``). ``trial``: only try the model on that many targets."""
    from .. import config as cfg
    if load:
        from ..build.bundle import load_build
        load_build(run_id)
    if trial:
        return predict(trial=trial)
    graph_report(draw=draw)
    if verify_extraction if verify_extraction is not None else cfg.RUN_VERIFY:
        verify()
    predict()
    run_evaluation()
    feasibility_report()
