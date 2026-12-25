"""Command line: ``sar-graphrag <command>`` (also ``uv run sar-graphrag <command>``)."""
from __future__ import annotations

import argparse
import sys

from . import config as cfg
from .build import plan, run_build
from .checkpoint import restore_cache_from_hf
from .graph.ladybug_store import connect, resolved_precedents
from .measure import run_measure
from .pipeline import run_all


def _apply_common(args):
    from .runtime import set_verbose
    if getattr(args, "tickers", None):
        t = args.tickers
        cfg.PILOT_TICKERS = cfg.TICKER_SETS[t] if t in cfg.TICKER_SETS else [x.strip().upper() for x in t.split(",") if x.strip()]
    if getattr(args, "run_id", None):
        cfg.RUN_ID = args.run_id
    if getattr(args, "verbose", False):
        cfg.VERBOSE = True
        set_verbose(True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sar-graphrag", description="Case-centric SAR precendent graph for financial forecasting.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--tickers", help="pilot3 | pilot20 | comma list (default: TICKERS env or pilot20)")
        p.add_argument("--run-id", help="override RUN_ID (artifacts go to OUTPUT_DIR/RUN_ID)")
        p.add_argument("-v", "--verbose", action="store_true", help="enable verbose output")
        return p

    common(sub.add_parser("plan", help="EDGAR coverage plan only (no LLM calls)"))
    p_build = common(sub.add_parser("build", help="build the system: plan -> populate -> graph + LadybugDB; saves the build"))
    p_build.add_argument("--stop-after", choices=["plan", "populate"])
    for sp in (p_build):
        sp.add_argument("--confirmatory", action="store_true",
                        help="the proposal's sampling: 5 sector cohorts x 15 firms, 4 targets and 4 historical windows per firm")
        sp.add_argument("--universe", help="CSV of small-cap firms (ticker[,sector]) to draw cohorts from (COHORT_UNIVERSE)")
    p_meas = common(sub.add_parser("measure", help="measure a saved build: extraction check, backtest, evaluation, report"))
    p_meas.add_argument("--verify", action="store_true", help="run the LLM-as-judge extraction check")
    p_meas.add_argument("--fullctx", action="store_true", help="also run the full-context arm (expensive)")
    p_run = common(sub.add_parser("run", help="build then measure in one go"))
    p_run.add_argument("--stop-after", choices=["plan", "populate", "graph", "predict"])
    p_run.add_argument("--confirmatory", action="store_true", help="as for build")
    p_run.add_argument("--universe", help="as for build")
    p_run.add_argument("--verify", action="store_true", help="run the LLM-as-judge extraction check")
    p_run.add_argument("--fullctx", action="store_true", help="also run the full-context arm (expensive)")
    p_restore = common(sub.add_parser("restore-cache", help="pull a previous run's cache tarball from Hugging Face"))
    p_restore.add_argument("--run-id", help="the run ID whose cache to restore")
    p_lb = sub.add_parser("ladybug-query", help="list the resolved precedent pool for a ticker at T-1 from a LadybugDB file")
    p_lb.add_argument("db_path")
    p_lb.add_argument("ticker")
    p_lb.add_argument("t_minus_1", help="YYYY-MM-DD")

    args = ap.parse_args(argv)
    _apply_common(args)

    if getattr(args, "confirmatory", False):
        cfg.apply_confirmatory()
    if getattr(args, "universe", None):
        cfg.COHORT_UNIVERSE = args.universe
    if getattr(args, "verify", False):
        cfg.RUN_VERIFY = True
    if getattr(args, "fullctx", False):
        cfg.RUN_FULLCTX = True
    if args.cmd == "plan":
        plan()
    elif args.cmd == "build":
        run_build(stop_after=args.stop_after)
    elif args.cmd == "measure":
        run_measure(run_id=args.run_id)
    elif args.cmd == "run":
        run_all(stop_after=args.stop_after)
    elif args.cmd == "restore-cache":
        restore_cache_from_hf(args.run_id)
    elif args.cmd == "ladybug-query":
        _, conn = connect(args.db_path)
        for r in resolved_precedents(conn, args.ticker, args.t_minus_1):
            print(r)
    return 0

if __name__ == "__main__":
    sys.exit(main())
