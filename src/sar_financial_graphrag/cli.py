"""Command line: ``sar-graphrag <command>`` (also ``uv run sar-graphrag <command>``)."""
from __future__ import annotations

import argparse
import sys

from . import config as cfg
from .build import plan, run_build
from .checkpoint import restore_cache_from_hf
from .graph.ladybug_store import connect, resolved_precedents
from .llm import preflight, preflight_judges
from .measure import run_measure
from .pipeline import run_all
from .runtime import StopRun, warn


def _apply_common(args):
    from .runtime import set_verbose
    if getattr(args, "tickers", None):
        cfg.use_pilot(args.tickers)
    if getattr(args, "firms_per_sector", None):
        cfg.FIRMS_PER_COHORT = args.firms_per_sector
    if getattr(args, "run_id", None):
        cfg.RUN_ID = args.run_id
    if getattr(args, "verbose", False):
        cfg.VERBOSE = True
        set_verbose(True)


def _check_settings(cmd):
    """Fail in seconds on anything that would otherwise surface partway through a long run."""
    if cmd != "measure" and "@" not in cfg.EDGAR_IDENTITY:
        raise StopRun("EDGAR_IDENTITY is not set. Put a name and email in .env: EDGAR_IDENTITY=Your Name your@email.com")
    if cfg.AGENT_THINKING not in ("", "low", "medium", "high"):
        raise StopRun(f"AGENT_THINKING is {cfg.AGENT_THINKING!r}: use low, medium or high, or leave it empty")
    if cmd != "plan":
        preflight()


def main(argv=None):
    try:
        return _main(argv)
    except StopRun as e:
        warn(f"STOPPED: {e}")
        return 1


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="sar-graphrag", description="Case-centric SAR precedent graph for financial forecasting.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--tickers", help="code check only: pilot3 | pilot20 | comma list instead of the study firms "
                                         "(default: the study firms in STUDY_FIRMS, data/study_firms.csv)")
        p.add_argument("--study-firms", help="study firm list CSV (default: STUDY_FIRMS, data/study_firms.csv)")
        p.add_argument("--firms-per-sector", type=int, metavar="N",
                       help="plan N study firms per sector instead of FIRMS_PER_COHORT (15); a trial's work is reused by the full run")
        p.add_argument("--run-id", help="override RUN_ID (artifacts go to OUTPUT_DIR/RUN_ID)")
        p.add_argument("-v", "--verbose", action="store_true", help="enable verbose output")
        return p

    common(sub.add_parser("plan", help="EDGAR coverage plan only (no LLM calls)"))
    p_build = common(sub.add_parser("build", help="build the system: plan -> populate -> graph + LadybugDB; saves the build"))
    p_build.add_argument("--stop-after", choices=["plan", "populate"])
    p_build.add_argument("--confirmatory", action="store_true",
                         help="force the proposal's design on the study firms: 5 cohorts x 15 firms, 4 targets and "
                              "4 historical windows per firm (already the default for study runs)")
    p_meas = common(sub.add_parser("measure", help="measure a saved build: extraction check, backtest, evaluation, report"))
    p_meas.add_argument("--verify", action="store_true", help="run the LLM-as-judge extraction check")
    p_meas.add_argument("--fullctx", action="store_true", help="also run the full-context arm (expensive)")
    p_meas.add_argument("--trial", type=int, metavar="N",
                        help="try AGENT_MODEL on N targets: unanswered forecasts, empty answers and cost, no accuracy")
    p_ver = sub.add_parser("verify", help="two AI judges check a sample of the extracted facts of a saved build; no forecast is made or read")
    p_ver.add_argument("--run-id", help="the build to check (default: the newest)")
    p_ver.add_argument("--trial", type=int, metavar="N", help="only N facts of the same sample, to see what the full check costs")
    p_run = common(sub.add_parser("run", help="build then measure in one go"))
    p_run.add_argument("--stop-after", choices=["plan", "populate", "graph", "predict"])
    p_run.add_argument("--confirmatory", action="store_true", help="as for build")
    p_run.add_argument("--verify", action="store_true", help="run the LLM-as-judge extraction check")
    p_run.add_argument("--fullctx", action="store_true", help="also run the full-context arm (expensive)")
    p_view = sub.add_parser("view", help="write one HTML page of what was extracted: Situation, Action, Result and rejected records "
                                         "(only reads saved work; no model calls)")
    p_view.add_argument("--firms", help="comma list of tickers (default: every firm extracted so far)")
    p_view.add_argument("--run-id", help="run to take the figures and results from (default: the newest)")
    p_view.add_argument("--out", default="extraction_view.html", help="page to write (default: extraction_view.html)")
    p_draw = sub.add_parser("draw-study-firms", help="draw the study firm list (primary + reserve firms per sector) from the universe")
    p_draw.add_argument("--universe", help="universe CSV (default: COHORT_UNIVERSE, data/sp600_universe.csv)")
    p_draw.add_argument("--sectors", help="';'-separated sectors (default: STUDY_SECTORS)")
    p_draw.add_argument("--per-cohort", type=int, help="primary firms per sector (default: FIRMS_PER_COHORT)")
    p_draw.add_argument("--seed", type=int, help="random seed (default: RANDOM_SEED)")
    p_draw.add_argument("--exclude-removed", action="store_true",
                        help="drop firms that later left the index (survivorship bias; sensitivity check only)")
    p_draw.add_argument("--out", help="output CSV (default: STUDY_FIRMS, data/study_firms.csv)")
    p_restore = sub.add_parser("restore-cache", help="pull a previous run's cache tarball from Hugging Face")
    p_restore.add_argument("run_id", help="the run ID whose cache to restore")
    p_lb = sub.add_parser("ladybug-query", help="list the resolved precedent pool for a ticker at T-1 from a LadybugDB file")
    p_lb.add_argument("db_path")
    p_lb.add_argument("ticker")
    p_lb.add_argument("t_minus_1", help="YYYY-MM-DD")

    args = ap.parse_args(argv)
    _apply_common(args)

    if getattr(args, "confirmatory", False):
        cfg.apply_confirmatory()
    if getattr(args, "study_firms", None):
        cfg.STUDY_FIRMS = args.study_firms
    if getattr(args, "verify", False):
        cfg.RUN_VERIFY = True
    if getattr(args, "fullctx", False):
        cfg.RUN_FULLCTX = True
    if args.cmd in ("plan", "build", "run", "measure"):
        _check_settings("plan" if getattr(args, "stop_after", None) == "plan" else args.cmd)
    if args.cmd == "plan":
        plan()
    elif args.cmd == "build":
        run_build(stop_after=args.stop_after)
    elif args.cmd == "measure":
        run_measure(run_id=args.run_id, trial=args.trial)
    elif args.cmd == "verify":
        from .build.bundle import load_build
        from .measure import verify
        preflight_judges()
        load_build(args.run_id)
        verify(trial=args.trial)
    elif args.cmd == "run":
        run_all(stop_after=args.stop_after)
    elif args.cmd == "view":
        from .measure.extraction_view import write_extraction_view
        write_extraction_view(args.out, run_id=args.run_id, firms=args.firms.split(",") if args.firms else None)
    elif args.cmd == "draw-study-firms":
        from .build.sampling import draw_study_firms, write_study_firms
        sectors = [x.strip() for x in args.sectors.split(";") if x.strip()] if args.sectors else cfg.STUDY_SECTORS
        rows = draw_study_firms(args.universe or cfg.COHORT_UNIVERSE, sectors, per_cohort=args.per_cohort,
                                seed=args.seed, exclude_removed=args.exclude_removed)
        write_study_firms(args.out or cfg.STUDY_FIRMS, rows)
    elif args.cmd == "restore-cache":
        restore_cache_from_hf(args.run_id)
    elif args.cmd == "ladybug-query":
        _, conn = connect(args.db_path)
        for r in resolved_precedents(conn, args.ticker, args.t_minus_1):
            print(r)
    return 0

if __name__ == "__main__":
    sys.exit(main())
