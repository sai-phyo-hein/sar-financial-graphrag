"""Building the system: EDGAR filings -> triples and chunks -> case graph -> LadybugDB."""
from .bundle import load_build, save_build
from .steps import build_graph, plan, pool_diagnostic, populate

__all__ = ["plan", "populate", "build_graph", "pool_diagnostic", "save_build", "load_build", "run_build"]


def run_build(tickers=None, stop_after=None):
    """plan -> populate -> build graph (saves the build for ``measure``). ``stop_after`` in {plan, populate}."""
    from .. import config as cfg
    from ..runtime import say
    say(f"[build] {cfg.RUN_ID} -> {cfg.run_dir()}")
    plan(tickers)
    if stop_after == "plan":
        return
    populate()
    if stop_after == "populate":
        return
    build_graph()
