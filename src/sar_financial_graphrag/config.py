"""Run configuration.

Every knob from the pilot notebook lives here. Values come from environment variables
(a local ``.env`` file is loaded automatically) so nothing secret is hard-coded. Modules
read settings as ``cfg.NAME`` at call time, so the CLI (or a notebook) can override them
after import, e.g. ``cfg.PILOT_TICKERS = ["PFS", "FHB", "BOH"]``.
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
OPENROUTER_REFERER = _env("OPENROUTER_REFERER", "https://example.org/sar-concept-test")
OPENROUTER_TITLE = _env("OPENROUTER_TITLE", "SAR H1 concept test")

# Extraction output budget: split-and-retry on truncation at a fixed per-call budget.
EXTRACT_MAX_TOKENS_START = _env_int("EXTRACT_MAX_TOKENS_START", 4096)
EXTRACT_MAX_TOKENS_CEILING = _env_int("EXTRACT_MAX_TOKENS_CEILING", 32000)

# LLM-as-judge for graph verification: must be stronger than CHAT_MODEL (no self-grading).
JUDGE_MODEL = _env("JUDGE_MODEL", "openai/gpt-5")
RUN_VERIFY = _env_bool("RUN_VERIFY", False)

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
LADYBUG_DB_PATH = _env("LADYBUG_DB_PATH", "")      # default: OUTPUT_DIR/RUN_ID/case_graph.lbdb
# Where the agent tools search: "ladybug" = fixed Cypher queries on the LadybugDB file (default),
# "memory" = the original Python dict walk (kept so the two can be compared on the same cases).
GRAPH_BACKEND = _env("GRAPH_BACKEND", "ladybug").strip().lower()


def run_dir() -> str:
    p = os.path.join(OUTPUT_DIR, RUN_ID)
    os.makedirs(p, exist_ok=True)
    return p


# ---- logging ------------------------------------------------------------------------------
VERBOSE = _env_bool("VERBOSE", False)   # True -> per-chunk / per-triple detail on the console
HEARTBEAT_SECS = _env_int("HEARTBEAT_SECS", 30)

# ---- ticker sets --------------------------------------------------------------------------
TICKER_SETS = {
    # fastest smoke test (graph nearly empty at n=3)
    "pilot3": ["PFS", "FHB", "BOH"],
    # cross-sector 20: spread across industries so outcomes are not one sector's common factor;
    # firms still share generic statement metrics (Revenue, Net Income, Total Assets ...).
    "pilot20": ["FHB", "SXT", "WDFC", "MATX", "SCL", "HELE", "CBRL", "SJW", "NPO", "UFPT",
                "LMAT", "PRGS", "CSGS", "SXI", "AWR", "JJSF", "SWX", "KWR", "SHOO", "MGEE"],
}
_tickers_env = _env("TICKERS", "pilot20")
PILOT_TICKERS = (TICKER_SETS[_tickers_env] if _tickers_env in TICKER_SETS
                 else [t.strip().upper() for t in _tickers_env.split(",") if t.strip()])

# ---- experiment knobs ---------------------------------------------------------------------
N_HISTORICAL_WINDOWS = _env_int("N_HISTORICAL_WINDOWS", 3)   # must be > 0 or there are no precedents
K_PRECEDENTS = 3

# Conservative cutoff bound for CHAT_MODEL (llama-3.1-8b: Dec 2023). Every target result must be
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
# "pilot":   the hand-picked PILOT_TICKERS, TARGETS_PER_FIRM target(s) each (pipeline exercise).
# "cohorts": the confirmatory rule -- N_COHORTS sector cohorts of FIRMS_PER_COHORT firms drawn at
#            random within sector from COHORT_UNIVERSE (a CSV of small-cap firms: ticker[,sector]),
#            TARGETS_PER_FIRM scored target quarters per firm at random post-cutoff dates.
SAMPLING = _env("SAMPLING", "pilot").strip().lower()
COHORT_UNIVERSE = _env("COHORT_UNIVERSE", "")
COHORT_SECTORS = [x.strip() for x in _env("COHORT_SECTORS", "").split(";") if x.strip()]   # optional fixed list
N_COHORTS = _env_int("N_COHORTS", 5)
FIRMS_PER_COHORT = _env_int("FIRMS_PER_COHORT", 15)
TARGETS_PER_FIRM = _env_int("TARGETS_PER_FIRM", 1)


def apply_confirmatory():
    """The proposal's confirmatory design: 5 cohorts x 15 firms, 4 targets and 4 historical windows per firm."""
    global SAMPLING, TARGETS_PER_FIRM, N_HISTORICAL_WINDOWS, N_COHORTS, FIRMS_PER_COHORT
    SAMPLING, TARGETS_PER_FIRM, N_HISTORICAL_WINDOWS, N_COHORTS, FIRMS_PER_COHORT = "cohorts", 4, 4, 5, 15


MAX_CONTEXT_CHARS = 12000      # cap per text stream fed to the model
RANDOM_SEED = _env_int("RANDOM_SEED", 42)

MAX_POPULATE_WORKERS = _env_int("MAX_POPULATE_WORKERS", 4)
MAX_PREDICT_WORKERS = _env_int("MAX_PREDICT_WORKERS", 4)

# ---- agents (final values from notebook section 7d) -----------------------------------------
K_PRECEDENT_CASES = 5
AGENT_MAX_TOOL_CALLS = 10          # 2 seeded + up to 8 free calls
AGENT_MAX_REPEATS = 2
AGENT_RESULT_MAX_CHARS = 14000
CARD_MAX_METRICS = 12
CARD_MAX_ACTIONS = 6
CHUNKS_PER_PRECEDENT = 2

# ---- evaluation (pre-registered) ------------------------------------------------------------
ABSTAIN_POLICY = "incorrect"       # an abstention counts as a WRONG answer on all N cases
ABSTAIN_RATE_FLAG = 0.20           # an arm abstaining on > 20% of cases flags the comparison
