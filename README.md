# sar-financial-graphrag

**Reasoning by precedent.** A case-centric Situation–Action–Result (SAR) knowledge graph built from SEC
10-Q/10-K filings, explored by LLM agents to forecast revenue acceleration under strict point-in-time rules.

This repo is the package form of the pilot notebook
[`notebooks/pilot_case_centric.ipynb`](notebooks/pilot_case_centric.ipynb). The notebook stays as the reference;
the code under `src/` is the same pipeline, with the notebook's override cells (7c, 7d, 7e) resolved into their final
versions.

## The task

For a firm standing at T−1, predict whether its next same-quarter YoY revenue change will exceed its own prior-year
YoY change: the sign of the drift-adjusted change Δ = (T − S) − (S − N), with S = T−4 and N = T−8 quarters.

## The graph

An event-centric heterogeneous graph with a case node (a CBR case reified as an event):

```
Company -IN_SECTOR-> Sector
Company -HAS_CASE->  Case {situation_date, result_known_date, outcome*}
Case    -PRECEDES->  Case          same company, previous window
Case    -REPORTS->   Metric        situation facts (value, period_end, yoy_pct, known_at)
Case    -RESULTED_IN-> Metric      result facts (known_at = result filing)
Case    -TOOK->      ActionType    closed taxonomy
Case    -ACTS_ON->   Entity        the action's object
Case    -CITES->     Entity        qualitative situation facts
* outcome visible only if result_known_date <= T-1
```

The graph lives in memory for the agents and is written to **LadybugDB** (the embedded Cypher graph DB installed by
`uv add ladybug`) at `runs/<RUN_ID>/case_graph.lbdb`. `Case` is a reserved word in Cypher, so the node table is
called `SarCase`.

## Three agent arms (H1 / H2)

All three get identical retrieval: the target's own situation plus the K most similar resolved cases, found by a
meta-path query (Case–Metric–Case with the same YoY sign, Case–ActionType–Case, Case–Entity–Case,
Case–Company–Sector–Company–Case, same-period comparability, embedding as a tiebreaker).

| arm | sees |
| --- | --- |
| `plaintext` | filing text chunks only |
| `simple_graph` | graph tools, role-blind (never told situation/action exist) |
| `sar_graph` | graph tools with `[SITUATION]` / `[ACTION]` / `[RESULT]` roles |

## Setup

```bash
uv sync
cp .env.example .env      # set OPENROUTER_API_KEY and EDGAR_IDENTITY
```

## Run

```bash
uv run sar-graphrag plan --tickers pilot3          # EDGAR coverage table only, no LLM calls
uv run sar-graphrag run --tickers pilot3           # full pipeline, quick smoke test
uv run sar-graphrag run                            # the 20-ticker cross-sector pilot
uv run sar-graphrag run --stop-after graph         # build the graph, skip the agents
uv run sar-graphrag run --verify                   # add the LLM-as-judge graph check
uv run sar-graphrag restore-cache run20260919_183419   # reuse a previous run's extraction cache from HF
uv run sar-graphrag ladybug-query runs/<RUN_ID>/case_graph.lbdb MGEE 2025-08-01
```

Everything expensive (extraction, chunk layouts, embeddings, the case store) is cached in `concept_cache/`, so a
re-run after a crash only pays for what's missing. Each stage writes a snapshot to `runs/<RUN_ID>/checkpoints/<stage>/`
and, when `HF_TOKEN` and `HF_REPO_ID` are set, pushes it to Hugging Face as one commit.

From Python or a notebook:

```python
from sar_financial_graphrag import config as cfg, pipeline
from sar_financial_graphrag.state import STATE

cfg.PILOT_TICKERS = ["PFS", "FHB", "BOH"]
pipeline.plan(); pipeline.populate(); pipeline.build_graph()
rows = pipeline.predict(); pipeline.run_evaluation()
STATE.case_graph      # the case-centric HIN (dict form)
```

Querying the LadybugDB copy directly:

```python
from sar_financial_graphrag.graph.ladybug_store import connect, resolved_precedents
_, conn = connect("runs/<RUN_ID>/case_graph.lbdb")
resolved_precedents(conn, "MGEE", "2025-08-01")
conn.execute("MATCH (c:SarCase)-[r:REPORTS]->(m:Entity) RETURN m.name, count(*) ORDER BY count(*) DESC LIMIT 10")
```

## Layout

| module | notebook section |
| --- | --- |
| `config.py` | §1 config (now from env / `.env` instead of Kaggle secrets) |
| `runtime.py`, `cache.py` | §1 logging, progress, usage tracking, disk cache |
| `checkpoint.py` | §1b HF checkpoints |
| `llm.py` | §2 OpenRouter client |
| `sec/filings.py`, `sec/statements.py` | §3 EDGAR filing selection, §4 statements and SAR text |
| `extraction/` | §5 pronoun resolution, two-stage chunking, triple extraction |
| `graph/registry.py` | §6d entity / predicate / label registries |
| `graph/quant.py` | §6e deterministic statement facts |
| `graph/case_graph.py`, `graph/taxonomy.py` | §6f case-centric HIN, action taxonomy, meta-path retrieval |
| `graph/flat.py`, `graph/plots.py` | §6a/6b flat projection, point-in-time view, connectivity, schema figures |
| `graph/ladybug_store.py` | new: LadybugDB persistence and Cypher point-in-time queries |
| `store.py`, `state.py` | §6 case store and chunk store; the notebook's globals now live on `STATE` |
| `verify.py` | §6c LLM-as-judge verification |
| `agents/` | §7a–7e tools, case cards, retrieval, prompts, agent loop, full-context arm |
| `pipeline.py` | §8 populate, build, predict, feasibility report |
| `evaluation.py` | §8b pre-registered evaluation |
| `cli.py` | new: `sar-graphrag` command |

## Changes from the notebook

Behaviour is kept, including all prompts (checked byte-for-byte against the notebook). The differences:

- **Secrets and config** come from environment variables / `.env`, not `kaggle_secrets`; nothing personal is
  hard-coded (the EDGAR identity and HF repo are now settings).
- **Artifacts** go to `runs/<RUN_ID>/` and are snapshotted locally at every stage; the HF push is optional.
- **Bug fix, verification:** the judge check was `"SUPPORTED" in answer`, which is also true for `"UNSUPPORTED"`,
  so every triple counted as supported. It now rejects `UNSUPPORTED`.
- **Bug fix, decision grounding:** when a decision cited figures that weren't in the notes, the rejection message
  listed those figures, and the agent then summarised that message into a note, which made the made-up figure look
  grounded on the next try. The message no longer repeats them.
- **Dead code removed:** the superseded definitions from §6a/6b/7a/7b that the later patch cells overrode
  (the single-registry `EntityResolver`, the first `build_unified_graph`s, the original tools and agent loop,
  `retrieve_precedents`, the legacy 3-way `direction()`).

## Tests

```bash
uv run pytest        # offline: synthetic cases, fake embeddings, scripted model; no API key or network
uv run ruff check src tests
```
