"""Run configuration.

Every knob from the pilot notebook lives here. Values come from environment variables
(a local ``.env`` file is loaded automatically) so nothing secret is hard-coded. Modules
read settings as ``cfg.NAME`` at call time, so the CLI (or a notebook) can override them
after import, e.g. ``cfg.use_pilot("pilot3")``.
"""
from __future__ import annotations

import datetime as _dt
import os
from datetime import date, timedelta

try:  # optional: python-dotenv is a declared dependency, but stay importable without it
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _env(name: str, default=None):
    v = os.environ.get(name)
    return default if v in (None, "") else v


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return default if v in (None, "") else int(v)


# ---- API / models ---------------------------------------------------------------------
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = _env("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
CHAT_MODEL = _env("CHAT_MODEL", "meta-llama/llama-3.1-8b-instruct")
EMBED_MODEL = _env("EMBED_MODEL", "openai/text-embedding-3-small")
# Provider pin for chat only (embeddings are served by a different provider).
CHAT_PROVIDER = {"only": [p.strip() for p in _env("CHAT_PROVIDER_ONLY", "groq").split(",") if p.strip()],
                 "allow_fallbacks": _env_bool("CHAT_PROVIDER_ALLOW_FALLBACKS", True)}
# The prediction arms all run on this one model; extraction and profiles stay on CHAT_MODEL. The proposal wants a
# larger cutoff-safe model here. PREDICTION_MODEL_CUTOFF below must not be earlier than ITS training cutoff.
AGENT_MODEL = _env("AGENT_MODEL", CHAT_MODEL)
_agent_only = [p.strip() for p in _env("AGENT_PROVIDER_ONLY", "").split(",") if p.strip()]
# strict: a call that no pinned provider can take fails and is retried, it never goes to a dearer one
AGENT_PROVIDER = ({"only": _agent_only, "allow_fallbacks": False} if _agent_only
                  else (CHAT_PROVIDER if AGENT_MODEL == CHAT_MODEL else None))
# A model that thinks first: low | medium | high; empty = no thinking setting is sent. Thinking counts as output, for the price and for the
# limit of a call, so every call of every arm gets AGENT_THINKING_TOKENS on top of what its answer needs.
AGENT_THINKING = _env("AGENT_THINKING", "").strip().lower()
AGENT_THINKING_TOKENS = _env_int("AGENT_THINKING_TOKENS", 4000)
MEASURE_MAX_USD = float(_env("MEASURE_MAX_USD", "10"))   # measure stops here; its answers are kept, so a restart goes on. 0 = no limit
OPENROUTER_REFERER = _env("OPENROUTER_REFERER", "https://example.org/sar-concept-test")
OPENROUTER_TITLE = _env("OPENROUTER_TITLE", "SAR H1 concept test")

# Extraction output budget: split-and-retry on truncation at a fixed per-call budget.
EXTRACT_MAX_TOKENS_START = _env_int("EXTRACT_MAX_TOKENS_START", 4096)
EXTRACT_MAX_TOKENS_CEILING = _env_int("EXTRACT_MAX_TOKENS_CEILING", 32000)

# The two judges of the graph verification: stronger than CHAT_MODEL, and from two makers that made neither the extraction
# model (Meta) nor the agent model (OpenAI), so that no model family grades itself.
JUDGE_MODELS = [m.strip() for m in _env("JUDGE_MODELS", "google/gemini-4-hydrogen,anthropic/claude-sonnet-5.6").split(",") if m.strip()]
JUDGE_THINKING = _env("JUDGE_THINKING", "low").strip().lower()
JUDGE_THINKING_TOKENS = _env_int("JUDGE_THINKING_TOKENS", 4000)
RUN_VERIFY = _env_bool("RUN_VERIFY", False)

# Secondary control arm: the SAR arm with situation/action assigned at random (agents/shuffle.py).
RUN_SHUFFLED_ROLES = _env_bool("RUN_SHUFFLED_ROLES", True)

# Optional "why not a huge window" arm (was ~89% of pilot cost) -- off by default.
RUN_FULLCTX = _env_bool("RUN_FULLCTX", False)
FULLCTX_MODEL = _env("FULLCTX_MODEL", "google/gemini-2.5-pro")
FULLCTX_MAX_INPUT_CHARS = _env_int("FULLCTX_MAX_INPUT_CHARS", 800000)

# ---- Hugging Face checkpoints (skipped when HF_TOKEN or HF_REPO_ID is unset) ------------
HF_TOKEN = _env("HF_TOKEN", "")
HF_REPO_ID = _env("HF_REPO_ID", "")
HF_REPO_TYPE = _env("HF_REPO_TYPE", "dataset")
HF_EXPERIMENT_DIR = _env("HF_EXPERIMENT_DIR", "experiment2")
RUN_ID = _env("RUN_ID", _dt.datetime.now().strftime("run%Y%m%d_%H%M%S"))

# ---- SEC EDGAR ----------------------------------------------------------------------------
# SEC requires a contact identity in the User-Agent ("Name email@example.com").
EDGAR_IDENTITY = _env("EDGAR_IDENTITY", "")

# ---- paths --------------------------------------------------------------------------------
CACHE_DIR = _env("CACHE_DIR", "./concept_cache")
OUTPUT_DIR = _env("OUTPUT_DIR", "./runs")          # per-run artifacts go to OUTPUT_DIR/RUN_ID
# The graph database the agent tools query. Always a file on disk (LadybugDB is required; there is no
# in-memory database and no other backend). Default: OUTPUT_DIR/RUN_ID/case_graph.lbdb.
LADYBUG_DB_PATH = _env("LADYBUG_DB_PATH", "")
DATA_DIR = _env("DATA_DIR", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")))


def run_dir() -> str:
    p = os.path.join(OUTPUT_DIR, RUN_ID)
    os.makedirs(p, exist_ok=True)
    return p


# ---- logging ------------------------------------------------------------------------------
VERBOSE = _env_bool("VERBOSE", False)   # True -> per-chunk / per-triple detail on the console
HEARTBEAT_SECS = _env_int("HEARTBEAT_SECS", 30)

# ---- which firms a run uses ----------------------------------------------------------------
# "study" (default): the full-study firms in STUDY_FIRMS (data/study_firms.csv), drawn once from the
#          S&P SmallCap 600 universe (data/sp600_universe.csv) -- N_COHORTS sectors x FIRMS_PER_COHORT
#          primary firms plus reserves, TARGETS_PER_FIRM targets and N_HISTORICAL_WINDOWS windows per firm.
# "pilot": a hand-picked ticker set (pilot3 / pilot20 / a comma list). Those were the code check and the
#          proof of concept for the proposal; they are not study data. Chosen with --tickers or TICKERS.
TICKER_SETS = {
    # fastest smoke test (graph nearly empty at n=3)
    "pilot3": ["PFS", "FHB", "BOH"],
    # cross-sector 20 (proof of concept for the proposal)
    "pilot20": ["FHB", "SXT", "WDFC", "MATX", "SCL", "HELE", "CBRL", "SJW", "NPO", "UFPT",
                "LMAT", "PRGS", "CSGS", "SXI", "AWR", "JJSF", "SWX", "KWR", "SHOO", "MGEE"],
}


def parse_tickers(spec):
    return TICKER_SETS[spec] if spec in TICKER_SETS else [t.strip().upper() for t in spec.split(",") if t.strip()]


_tickers_env = _env("TICKERS", "")
SAMPLING = _env("SAMPLING", "pilot" if _tickers_env else "study").strip().lower()
if SAMPLING not in ("study", "pilot"):
    raise ValueError(f"SAMPLING must be 'study' or 'pilot', not {SAMPLING!r}")
_STUDY = SAMPLING == "study"
# The run's tickers. Study runs fill this from the study list during planning.
PILOT_TICKERS = parse_tickers(_tickers_env or "pilot20") if not _STUDY else []

# ---- experiment knobs ---------------------------------------------------------------------
N_HISTORICAL_WINDOWS = _env_int("N_HISTORICAL_WINDOWS", 4 if _STUDY else 3)   # must be > 0 or there are no precedents
K_PRECEDENTS = 3

# Conservative cutoff bound for AGENT_MODEL (default llama-3.1-8b: Dec 2023). Every target result must be
# filed after this date + margin, so no arm can have seen the outcome in pre-training.
PREDICTION_MODEL_CUTOFF = date.fromisoformat(_env("PREDICTION_MODEL_CUTOFF", "2025-01-30"))
CUTOFF_SAFETY_MARGIN_DAYS = _env_int("CUTOFF_SAFETY_MARGIN_DAYS", 180)


def min_result_filing_date() -> date:
    return PREDICTION_MODEL_CUTOFF + timedelta(days=CUTOFF_SAFETY_MARGIN_DAYS)


# Data freeze: no target result filed after this date is used (default: today).
DATA_FREEZE_DATE = _env("DATA_FREEZE_DATE", "")


def data_freeze_date() -> date:
    return date.fromisoformat(DATA_FREEZE_DATE) if DATA_FREEZE_DATE else date.today()


# ---- sampling ---------------------------------------------------------------------------------
STUDY_FIRMS = _env("STUDY_FIRMS", os.path.join(DATA_DIR, "study_firms.csv"))
COHORT_UNIVERSE = _env("COHORT_UNIVERSE", os.path.join(DATA_DIR, "sp600_universe.csv"))
# Sectors of the current study_firms.csv draw (PROVISIONAL: redraw with `sar-graphrag draw-study-firms`).
STUDY_SECTORS = [x.strip() for x in _env("STUDY_SECTORS", "Financials;Industrials;Consumer Discretionary;"
                                                          "Health Care;Information Technology").split(";") if x.strip()]
N_COHORTS = _env_int("N_COHORTS", 5)
FIRMS_PER_COHORT = _env_int("FIRMS_PER_COHORT", 15)
TARGETS_PER_FIRM = _env_int("TARGETS_PER_FIRM", 4 if _STUDY else 1)
# Plan-time usability check of every drawn target (statements readable, label computable), so a target
# that would fail in populate is swapped for another quarter or the firm for a reserve before any LLM
# call. Costs extra EDGAR downloads per firm at plan time. Only whether a label exists is checked.
PLAN_CHECK_TARGETS = _env_bool("PLAN_CHECK_TARGETS", True)


def use_pilot(spec):
    """Run on a hand-picked ticker set instead of the study firms (code checks only). Targets and
    windows drop to the pilot defaults unless set in the environment."""
    global SAMPLING, PILOT_TICKERS, TARGETS_PER_FIRM, N_HISTORICAL_WINDOWS
    SAMPLING, PILOT_TICKERS = "pilot", parse_tickers(spec)
    TARGETS_PER_FIRM = _env_int("TARGETS_PER_FIRM", 1)
    N_HISTORICAL_WINDOWS = _env_int("N_HISTORICAL_WINDOWS", 3)


def apply_confirmatory():
    """The proposal's confirmatory design on the study firms: 5 cohorts x 15 firms, 4 targets and 4
    historical windows per firm (the default for study runs; this undoes any pilot override)."""
    global SAMPLING, TARGETS_PER_FIRM, N_HISTORICAL_WINDOWS, N_COHORTS, FIRMS_PER_COHORT
    SAMPLING, TARGETS_PER_FIRM, N_HISTORICAL_WINDOWS, N_COHORTS, FIRMS_PER_COHORT = "study", 4, 4, 5, 15


MAX_CONTEXT_CHARS = 12000      # cap on one embedded text (a case or a chunk) and on the text facts given to the profiler
# How much of each filing is read, for every arm alike. 0 = no limit. The whole MD&A is meant to be used: the limit only
# stops a filing whose section end is not recognised from being read to its last page, and hitting it gives a warning.
MDA_MAX_CHARS = _env_int("MDA_MAX_CHARS", 400000)
STATEMENT_MAX_CHARS = _env_int("STATEMENT_MAX_CHARS", 100000)   # both statements of one filing
EXTRACT_PASSAGE_CHARS = _env_int("EXTRACT_PASSAGE_CHARS", 2000)  # neighbouring chunks share one extraction call up to this size
RANDOM_SEED = _env_int("RANDOM_SEED", 42)

# Build the graph even if cases are missing because the SEC or OpenRouter was down during populate.
ALLOW_INCOMPLETE = _env_bool("ALLOW_INCOMPLETE", False)
MAX_POPULATE_WORKERS = _env_int("MAX_POPULATE_WORKERS", 4)
MAX_PREDICT_WORKERS = _env_int("MAX_PREDICT_WORKERS", 4)
# 429 means "later", not "no": a call waits this long in all before the run stops. Provider-wide refusals can last some minutes.
RATE_LIMIT_PATIENCE_SECS = _env_int("RATE_LIMIT_PATIENCE_SECS", 1800)
MAX_SEC_READERS = _env_int("MAX_SEC_READERS", 2)       # filings downloaded and parsed at once; each can take 1 GB or more
MAX_TEXT_WORKERS = _env_int("MAX_TEXT_WORKERS", 4)     # calls at once within one filing, for each populate worker

# ---- agents (final values from notebook section 7d) -----------------------------------------
K_PRECEDENT_CASES = 5
AGENT_MAX_TOOL_CALLS = 10          # 2 seeded + up to 8 free calls
AGENT_MAX_REPEATS = 2
AGENT_RESULT_MAX_CHARS = 30000      # must hold five precedent cards: a cut falls harder on the SAR arm, whose tags make them longer
CARD_MAX_METRICS = 12
CARD_MAX_TEXT_FACTS = 4            # of the metrics shown, how many may be facts from the text
CARD_MAX_ACTIONS = 12
CHUNKS_PER_PRECEDENT = 2

# ---- evaluation (pre-registered) ------------------------------------------------------------
ABSTAIN_POLICY = "incorrect"       # an abstention counts as a WRONG answer on all N cases
ABSTAIN_RATE_FLAG = 0.20           # an arm abstaining on > 20% of cases flags the comparison
