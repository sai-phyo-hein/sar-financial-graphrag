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
Case    -SHOWS->     SituationType closed types computed from the statements (growth against the bar, profit, cash ...)
Case    -TOOK->      ActionType    closed taxonomy
Case    -ACTS_ON->   Entity        the action's object
Case    -CITES->     Entity        qualitative situation facts
* outcome visible only if result_known_date <= T-1
```

The graph is assembled in Python, then written to **LadybugDB** (the embedded Cypher graph DB installed by
`uv add ladybug`) as a file on disk, `runs/<RUN_ID>/case_graph.lbdb` (or `LADYBUG_DB_PATH`). LadybugDB is required:
the build stops if the file can't be written, `measure` refuses a build without it, and an empty path or
`:memory:` is rejected, so the database is never held in memory. `Case` is a reserved word in Cypher, so the node table is
called `SarCase`. The file holds three things: the case graph above, the flat `(FlatNode)-[:FACT]->(FlatNode)`
projection the exploration tools walk, and the text chunks with their embeddings (`Chunk`).

### Where the agent tools search

The agent tools are answered by **fixed Cypher queries** on that file
(`agents/explore_ladybug.py`). Tool names, arguments and output text are unchanged, so prompts are unchanged:

| tool | what the database does |
| --- | --- |
| `scan_entities`, `precedent_metrics` | one aggregation query each |
| `neighbors`, `precedents` | the node's incident `FACT` edges |
| `path` | built-in `SHORTEST` path, with the T-1 filter applied to every hop |
| `get_chunks`, `precedent_chunks` | `array_cosine_similarity` over stored chunk vectors, `ORDER BY` similarity |
| meta-path precedent retrieval | metric / action / cites matches from the case tables plus built-in cosine; the scoring formula is shared with the in-memory version |

Every query applies the point-in-time rule itself: a fact is visible only if `file_date <= T-1`, and its outcome
is returned only if `result_known_date <= T-1`. The role-blind arm still never sees roles (the shared output code
drops them). The agents never write their own Cypher, so they can't query past the cutoff.

There is no other backend. The original Python versions of the tools are kept only as a test reference:
`tests/test_ladybug_tools.py` checks that the Cypher tools print identical text to them for every tool (for `path`, the same hop
count: when two shortest routes tie, the database may pick the other one). Chunk ranking uses cosine in the
database and dot product in memory; they agree because the embeddings are unit-length.

## Agent arms

The revised proposal has one hypothesis, H: SAR typing improves zero-shot forecasting beyond untyped graph structure,
tested as `sar_graph` vs `simple_graph`. The other three arms are baselines, read as a ladder: plain text (floor) ->
analogical (published baseline) -> untyped graph -> SAR graph. `summary.json` and the evaluation report each step.

Every arm starts from the target's own situation and K = 5 resolved cases, and finds those cases in its own way:

- *Plain text:* the cases whose filing text is most similar to the target's (embedding similarity). No graph, no computed figures on the
  precedents. This differs from the revised proposal, where the text arm gets the graph arms' cases as passages. `plaintext` against
  `simple_graph` therefore compares two complete systems, retrieval included, and not the same cases in two forms.
- *Both graph arms:* the same meta-path query (Case–SituationType–Case, Case–ActionType–Case, Case–Metric–Case with the same YoY sign,
  Case–Entity–Case, Case–Company–Sector–Company–Case, same-period comparability, embedding as a tiebreaker). Each card names the nodes that link
  it to the target, and the tool `paths` counts how the cases that share those nodes, at any company, resolved. H compares these two arms only,
  and their output is the same apart from the tags.

| arm | sees |
| --- | --- |
| `plaintext` | filing text chunks only (`get_chunks`, `precedent_chunks`; no graph tools) |
| `analogical` | DeFine-style factor profiles (`profile`, `analogues`): no graph, no roles; its own retrieval by profile similarity |
| `simple_graph` | graph tools, role-blind: no role labels, `ActionType` and `SituationType` shown as `Entity`, schema relation names (`SHOWS`, `TOOK`, `ACTS_ON`, `RESULTED_IN`, `REPORTS`/`REPORTED`, `CITES`) shown as `RELATED_TO` |
| `sar_graph` | graph tools with `[SITUATION]` / `[ACTION]` / `[RESULT]` roles |
| `shuffled_graph` (secondary control) | the `sar_graph` arm with situation and action assigned at random |

**Shuffled-role control** (`agents/shuffle.py`). It is not one of the four arms and does not enter H. It uses the SAR arm's
prompt, tools, headings and `role=` tags on the same facts, so `sar_graph` vs `shuffled_graph` asks whether the *meaning*
of the roles helps or only the formatting. Each fact gets one random role per ticker and name, fixed by `RANDOM_SEED`, and
the share called action matches the share on the SAR cards. Results keep their tag, because every graph arm already sees
them apart. Two things necessarily differ from the SAR arm: facts move to the heading they are assigned to, and
`ActionType` is shown as `Entity` because it would give the true role away. It adds one agent run per target; turn it off
with `RUN_SHUFFLED_ROLES=false`.

Predicates extracted from the filing text (for example `EXPANDED_INTO`) are disclosure content, so the untyped arm
still sees them; only the schema's own relation names, which give the role away, are hidden.

**Analogical arm** (`extraction/profiles.py`, `agents/analogical.py`) reproduces DeFine: Y. Hu, X. Wang, W. Yao,
Y. Lu, D. Zhang, H. Foroosh, D. Yu and F. Liu, "DeFine: Decision-making with analogical reasoning over factor
profiles," *Findings of ACL 2025*, pp. 4587–4603, [doi:10.18653/v1/2025.findings-acl.238](https://doi.org/10.18653/v1/2025.findings-acl.238)
([arXiv:2410.01772](https://arxiv.org/abs/2410.01772)). Every case is summarised at build time into a profile over
factors; for each factor the model rates each outcome with the paper's verbal scale (very unlikely … very likely →
1–6), normalised per factor. Outcome sets follow the paper: company and macro factors have *positive-outlook* /
*unknown-or-uncertain*, historical metrics have *bullish* / *stable* / *bearish*. Analogues are the K = 5 resolved
cases with the least KL divergence from the target's profile, under the same T-1 rule as every arm.

The proposal uses eight factors, so these are eight of the paper's fifteen (its Table 1), under the paper's names,
chosen because a 10-Q / 10-K can support them: Economic Health; Mergers and Major Acquisitions; Regulatory Changes and
Legal Issues; Financial Health; Company Growth; Company Product Launches; Supply Chain; Historical Revenue. Dropped:
Market Sentiment and Investor Psychology and Historical Stock Prices (investor and share-price data that the filings
and this pipeline don't carry); Political Events and Government Policies, Natural Disasters and Black Swan Events, and
Geopolitical Issues (macro events that filings seldom discuss firm-specifically; what they do say falls under
Economic Health or Regulatory Changes); Technological Innovation (largely overlaps Company Product Launches in small-cap
filings); Historical EPS (the target is revenue). Adaptations: the input is the case's pre-T facts (never result
facts) instead of an earnings-call transcript, and the output is one line per factor instead of JSON.

## Sampling

Two files in `data/`:

- `sp600_universe.csv`: the S&P SmallCap 600 universe (598 firms; ticker, GICS sector and sub-industry, company,
  CIK, how the sector was sourced, and whether the firm has since left the index).
- `study_firms.csv`: **the firms the study runs on.** 5 sectors x 15 `primary` firms drawn at random within sector
  from the universe (seed `RANDOM_SEED`=42), followed in each sector by every other firm of that sector as a
  `reserve`, in random order (`draw_rank`). Firms that left the index after the forecast dates are kept in the draw:
  dropping them would use later information (survivorship bias). One that can't supply its targets is replaced by
  a reserve like any other.

The sectors of the current draw are **provisional**: Financials, Industrials, Consumer Discretionary, Health Care
and Information Technology (the five largest in the universe). To change them, redraw the file:

```bash
uv run sar-graphrag draw-study-firms --sectors "Financials;Industrials;Consumer Discretionary;Health Care;Information Technology"
```

A study run (the default) plans the firms sector by sector in `draw_rank` order. Each firm needs 4 target quarters
whose result was filed between cutoff + margin and `DATA_FREEZE_DATE`, drawn at random so targets are scattered in
calendar time, plus 4 historical windows. A primary firm that can't supply 4 complete targets is replaced by the
next reserve of its sector. Whether a firm has enough targets is only known once EDGAR is queried, so the replacements
happen at plan time; `runs/<RUN_ID>/sampling.json` lists the cohorts, the replaced firms and the targets per
calendar quarter.

```bash
uv run sar-graphrag build                          # the study firms in data/study_firms.csv
```

`pilot3` and `pilot20` were the code check and the proof of concept for the proposal, not study data. They run
only when asked for, with `--tickers pilot3|pilot20|A,B,C` (or `TICKERS=`), and then default to 1 target and 3
historical windows per firm.

A firm's earlier targets are valid own-history precedents for its later targets once their results are public.

With several targets per firm the cases aren't independent. Each paired difference therefore also has a firm-clustered
interval and p-value; the Wilson intervals and McNemar's test treat every target as independent and are too optimistic.

## Setup

```bash
uv sync
cp .env.example .env      # set OPENROUTER_API_KEY and EDGAR_IDENTITY
```

## Run

First time, in this order:

```bash
uv run pytest -q                                   # offline, about a minute
uv run sar-graphrag plan --firms-per-sector 1      # free: one firm per sector, 5 firms and 20 targets
uv run sar-graphrag build --firms-per-sector 1     # the trial build
uv run sar-graphrag measure                        # the arms on that build
uv run sar-graphrag plan                           # free: check every sector has 15 firms with 4 targets
uv run sar-graphrag build                          # the study; reuses the trial's extractions
```

Set `DATA_FREEZE_DATE` in `.env` first and leave it, together with the models, unchanged from the trial to the study.

`build` and `measure` first make one tiny call to every model, so a wrong key, an empty account or a retired model shows up
in seconds. If the account runs out of credit, a model disappears or the SEC can't be reached, the run stops with the reason.
If a service was down for only some cases, `build` finishes the others, lists what is missing in
`runs/<RUN_ID>/populate.json` and stops before the graph. In every case run the same command again: finished work is
in `concept_cache/`, so don't delete that folder. A filing that can't be read is listed as missing and does not stop the run.

The repo has two halves that run separately. They follow the objectives of the revised proposal:

- **build** (`build/`), objective O1 Construct: EDGAR filings -> SAR texts -> triples and chunks -> case graph ->
  LadybugDB. It ends by saving the build to `runs/<RUN_ID>/build_state.pkl`, next to `case_graph.lbdb`.
- **measure** (`measure/`), loads a saved build and runs:
  - O2 Verify: the graph quality report (connectivity, schema) and, with `--verify`, the LLM-judge extraction check;
  - O3 / O4: the forecasting test (the arms predict each target at T-1 with its result withheld), the pre-registered
    statistics, and the feasibility report.

The agents (`agents/`) are part of the system, the forecaster under test. The point-in-time clamp, the leakage audit
and the grounding check (O5 and hallucination control) run inside the agent loop on every call, so they come with the
system rather than being a separate measurement. The step that runs the agents over the targets and scores them is
measurement. You build once, which is the expensive part, and can measure as often as you like, for example after
changing a prompt.

```bash
uv run sar-graphrag plan --tickers pilot3          # EDGAR coverage table only, no LLM calls
uv run sar-graphrag build --tickers pilot3         # build only; prints the RUN_ID it saved
uv run sar-graphrag measure                        # measure the most recent saved build
uv run sar-graphrag measure --run-id <RUN_ID> --verify   # a specific build, plus the extraction check
uv run sar-graphrag view                           # extraction_view.html: what went to Situation, Action, Result, or was rejected
uv run sar-graphrag run                            # build then measure the study firms in one go
uv run sar-graphrag restore-cache run20260919_183419   # reuse a previous run's extraction cache from HF
uv run sar-graphrag ladybug-query runs/<RUN_ID>/case_graph.lbdb MGEE 2025-08-01
```

`measure` writes its results (`results.json`, `summary.json`, `feasibility_report.json`, checkpoints) into the same
`runs/<RUN_ID>/` as the build it measured. Measuring again overwrites them. The saved build is a pickle, so only load
builds you made yourself.

Everything expensive (extraction, chunk layouts, embeddings, merge decisions, factor profiles) is cached in `concept_cache/`, so a
re-run after a crash only pays for what's missing. Each stage writes a snapshot to `runs/<RUN_ID>/checkpoints/<stage>/`
and, when `HF_TOKEN` and `HF_REPO_ID` are set, pushes it to Hugging Face as one commit.

`view` only reads the cache and the run snapshots and makes no model or SEC call, so it also works while a build is
running (it then shows the filings finished so far). `--firms AUB,SXI` limits it to some firms. It applies the checks in
the code as it is now, so a changed check can be seen before the next `build`.

From Python or a notebook:

```python
from sar_financial_graphrag import build, measure, config as cfg
from sar_financial_graphrag.state import STATE

cfg.use_pilot("pilot3")          # a code check; leave it out for the study firms
build.plan(); build.populate(); build.build_graph()      # saves the build

# later, maybe in another session:
build.load_build("<RUN_ID>")
rows = measure.predict(); measure.run_evaluation()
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
| `graph/ladybug_store.py` | new: LadybugDB schema and bulk loading (case graph, flat graph, chunks) |
| `store.py`, `state.py` | §6 case store and chunk store; the notebook's globals now live on `STATE` |
| `agents/` | §7a–7e tools, case cards, retrieval, prompts, agent loop, full-context arm |
| `agents/explore_ladybug.py` | new: the same exploration tools and meta-path retrieval as Cypher queries on LadybugDB |
| `build/steps.py` | §8 plan, populate, build graph (and the precedent-pool check) (O1) |
| `build/bundle.py` | new: saves / loads a build so measurement can run in a separate process |
| `measure/graph_quality.py` | §6a/6f connectivity and schema report (O2) |
| `measure/extraction_check.py` | §6c LLM-as-judge verification of the extracted triples (O2) |
| `measure/extraction_view.py` | new: `view`, one HTML page of the extracted and rejected records beside the filing text |
| `measure/backtest.py` | §8 forecasting test (predict), evaluation step, feasibility report (O3 / O4) |
| `measure/evaluation.py` | §8b pre-registered evaluation statistics |
| `pipeline.py` | `run_all`: build then measure in one process |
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
- **Bug fixes from the December 2026 audit.** Results from the pilot notebook are not comparable with runs after these:
  - *Statement layer:* edgartools names duration columns `2025-06-30 (Q2)`; the parser only accepted a bare date, so
    income-statement facts, their YoY and every result fact were missing from the graph (the pilot log shows
    `result facts added: 0; 0 with YoY`).
  - *Case window:* the 12,000-character cap applied to T-4..T-1 joined oldest first, so T-1 was cut. It is now per filing.
  - *Past cases:* they are built from the four quarters before their result, exactly like targets. They used to have one
    filing, from a year before the result.
  - *Label:* revenue is the filing's own period, never cost of revenue or a segment, and the same concept and period
    length across N, S and T. Fiscal quarters are right for 52/53-week filers and leap-day year ends; amendments are ignored.
  - *Grounding:* figures and precedents are checked against tool output instead of the agent's notes, and a decision that
    fails becomes an abstention. A rationale citing a precedent that "resolved no" is no longer read as "no data".
  - *Graph arms:* they now get the same facts in the same order and the same instructions; only the role tags, edge labels
    and node types differ. Before, the SAR prompt also told the agent how to match precedents, the untyped card was sorted
    differently, untyped headers mentioned actions and a role column, and SAR `neighbors` omitted result facts.
  - *Extraction check:* triples are judged against the filing text they came from, not against the case text, which is a
    list of the same triples. *Summary:* "supported" now requires McNemar p < 0.05.
  - *Cache:* entries are keyed by model and text version, so a pilot cache is not reused and extraction is paid again.
- **Actions (December 2026, second trial).** Half of the extracted "actions" were `EXPANDED_INTO`, on things like
  "forward-looking statements" and dates, because the prompt's only example was a metric. Fixed before any confirmatory run:
  - *Disclaimers* (forward-looking statements and their list of risks, page numbers, ruled lines) are dropped before the
    8,000-character cut. They filled the whole budget of some filings.
  - *Two kinds of record:* what the company did (action), and drivers, segments, markets and products (situation, `CITES`).
  - *Every record quotes the filing* and code checks the quote, the verb, the object and the action type. What may happen is no
    action; a change in sales is no action.
  - *An action needs a decision verb* ("acquired", "closed", "launched"). Other records, and company history dated two or more
    years before the filing, stay in the graph as situation facts.
  - *The model's answers are cached before the checks run*, so changing a check does not mean paying for extraction again.
  - *Headings and tables are not sent to the model.* In the third trial 56% of all records quoted text that is not in the filing;
    nearly all came from chunks without a sentence, where the 8B model invents sales figures (up to 195 records for one heading).
- **The whole MD&A (December 2026, before any confirmatory run).** Until now only the first 8,000 characters of each MD&A were
  read, a limit inherited from the notebook. The same text goes to every arm, so the change is the same for all of them:
  - *`MDA_MAX_CHARS`* is now 400,000, a safety limit that gives a warning when it is hit (0 = no limit, 8000 = as before). The section
    ends at the next item's heading; a sentence that only mentions "Item 8. Financial Statements" no longer ends it.
  - *`STATEMENT_MAX_CHARS`* is 100,000. It was 12,000 per filing, which cut off part or all of the balance sheet of banks.
  - *Coreference* is resolved in blocks of 8,000 characters, and *extraction* reads passages of up to `EXTRACT_PASSAGE_CHARS` (2,000):
    every action, and at most 8 other facts per passage.
  - *Cards* show up to 12 actions (was 6), newest filing first (was oldest first), and at most 4 of the 12 metrics are facts from the text.
  - *`get_chunks`* shows a passage once. It was repeated for every case that holds the filing, which could fill the whole answer.
  - *A plain rise* in borrowings, loans or deposits is a result, not a financing decision.
  - `MAX_TEXT_WORKERS` (4) sets how many calls run at once within one filing, for each of the `MAX_POPULATE_WORKERS` firms.
  - *The period to forecast (setup 4, January 2027, after the development run on the first 75 firms).* The question named the quarter to beat but not
    the one to forecast. In 8% of the forecasts, in all arms, the model compared the quarter to beat with itself ("exactly the change to beat, so not
    larger"). Every arm is now told both periods, and the cases of the text arm say which period their outcome is about. `measure --trial` counts
    this misreading. It was found by reading reasons of all arms, and the difference between the arms played no part.
  - *Fewer unanswered forecasts (setup 4).* An answer that is neither a call nor a decision is answered with what was wrong with it; before, the same
    prompt brought the same line until the loop ended (13 of the 27 unanswered forecasts of the development run). A decision refused when no call is left
    can be rewritten as well, up to three refusals in all. An empty sector filter no longer reads as "no cases exist". An agent can still give no answer:
    when its reason fails the grounding check three times or it abstains. Such a forecast counts as wrong, in every arm.
  - *Two judges:* `sar-graphrag verify` lets two AI models from different makers check the same sample of extracted facts against the filing text:
    is the fact there, is its role and action type right, and how much of a chunk was captured. It reports each judge, their raw agreement and Cohen's
    kappa, and writes `verification.json` and every verdict to `verification_items.json`. Run it before reading any forecast; `--trial 20` shows
    the price. The earlier single judge, GPT-5, is retired on February 9, 2027, and Gemini 2.5 Pro is no longer served.
  - *Rate limits:* a call refused with 429 is asked again for up to `RATE_LIMIT_PATIENCE_SECS` (1800) before the run stops, and the log says who
    refused it. `MAX_PREDICT_WORKERS` sets how many targets are forecast at once; it changes neither the prompts nor the price.
- **Action types after the full build (December 2026, before any confirmatory run).** 47% of the 4,759 different actions of the 75-firm build
  were `OTHER_ACTION`. Only the extracted quotes were looked at, no outcomes and no forecasts:
  - *Said outright:* "agreement to sell", "purchased the remaining 25% interest in" or "closed the sale of" decide the type before the keywords do.
    Notes, facilities, factoring and preferred stock are `FINANCING`, not `BUYBACK`, `LITIGATION` or `PARTNERSHIP`.
  - *Not an action:* what a company does all the time ("sell tracking devices", "typically invest"), reserves, pay, paperwork, what regulators or
    plaintiffs did, and a declared dividend that did not change. They stay in the graph as situation facts.
  - *Not done:* "we have not repurchased any shares" was a `BUYBACK`; such a record is now rejected.
  - The rules were written on the quotes of about half of the firms and then checked on the other firms.
  - The support test runs on the cached answers, so a rebuild extracts nothing again.
- **Cost of `measure` (December 2026).** The first run over the 300 targets was stopped after about 25 because of its cost, not its results,
  and is not used. Without `AGENT_PROVIDER_ONLY`, OpenRouter may send each call to a different provider, and prices for one model differ
  up to seven times. Pin one provider, so that all arms also run on the same version of the model. Every answer of the agents is now
  kept in `CACHE_DIR`, so a stopped `measure` goes on where it was. Prompts and tools are unchanged. `measure` refuses to start without a
  pinned provider, never falls back to another one, prints who served the first call and at what price, and stops at `MEASURE_MAX_USD` (10).
- **Grounding check (December 2026, before the run that counts).** In the stopped run the text arm lost 7 of 26 decisions to this check, mostly
  for changes that it had worked out correctly from two figures it was shown. The graph and profile arms are shown such changes ready-made.
  A change now also counts if the agent's own notes work it out from two figures of the evidence, and "9 months" or "September 30" is not a figure.
  A wrong calculation is still rejected. The rule is the same for every arm; only the reasons for rejections were looked at, no outcomes.
- **Second setup (December 2026, AFTER the results of the first full run were read).** The first run (`run20261230_170634`, setup 1) is the
  first trial of the full pipeline on the development firms. A check of its setup then found the faults below. Runs with setups 1 and 2 are
  development runs, not results: the final test uses firms that no run has seen. The corrections follow from the definition of the label and from
  what the tools printed. Labels, targets, extracted facts, graph, precedent retrieval of the text and graph arms, and model are unchanged.
  - *The question in numbers* (`agents/question.py`): no card or profile showed the change to beat (T-4 against T-8), only the latest change
    and the one before it. Every arm now gets the same line for the target, in the prompt, and for each precedent: the revenue line that is
    scored, the change to beat, and the changes reported since. For a bank without a total line it says that net interest (or interest) income is used.
  - *Q4 targets* are scored on the full year of the 10-K; the prompt called it a quarter.
  - *Graph cards* show the scored line first and no longer print the difference between two successive changes as "accel". Securities
    "available for sale" and cost of revenue are not sales.
  - *Precedent cards were cut* at 14,000 characters, about where the fifth card ends. The role tags make the SAR cards longer, so that arm lost more
    of it than the untyped one. The limit is 30,000 (`AGENT_RESULT_MAX_CHARS`), which holds all five.
  - *Analogical arm:* it was shown cost of revenue for some firms. Many profiles are identical, and such ties were ordered by date and name, which gave
    about half of the targets the same five companies; ties are now ordered by the similarity of the case texts.
  - *Grounding check:* "$273.0M" is supported by a table in millions that shows 273.0, and "9M 2025" is nine months. The same rule holds for every arm.
  - *`compare`* understands names such as `Revenues_YoY_change`, and lists the shared metrics when it finds nothing.
  - *Baselines without a model:* "always yes", and the trend rule: yes if the latest reported year-over-year growth is above the growth to beat.
  - Measuring a build again keeps the earlier `results.json`, `summary.json` and `feasibility_report.json` under their date. `summary.json` names the setup.
- **Proper types (December 2026, after the second run; used by the path check and by the next build, by no result so far).** About a third of the
  actions were `OTHER_ACTION`, which can be a precedent for nothing. Only quotes were read, no outcomes:
  - *Actions:* a decision that the keywords miss is typed from its own quote (`finer_type`), with four new types: `REORGANIZATION`,
    `LICENSE_OR_SUPPLY`, `LEASE`, `WORKFORCE_EXPANSION`. If the quote doesn't say what kind of decision it is, the record is a situation fact.
    The first rules were written on 38 firms; on the other 37, about three quarters of the types they gave were right, and the rules were then corrected there too.
  - *Situations* (`graph/situation.py`): six closed types computed from the statements (growth against the bar, revenue, profit, earnings, cash, leverage).
  - The extraction prompt is unchanged, so a rebuild extracts nothing again.
- **Third setup (December 2026; no run so far).** `measure` refuses a build made before it: run `build` once more (the extraction is saved).
  - *Situation types are nodes* (`Case -SHOWS-> SituationType`), so cases of different companies meet in a shared situation as they do in a shared
    action. Retrieval weights, set by judgement and not tuned on any outcome: situation, action, metric direction and same period 0.20 each, sector 0.10,
    entities and embedding 0.05 each.
  - *`paths`*, seeded in every graph arm: shared situation -> shared action -> outcomes, with counts, the same without the action, and the closest cases.
  - *Plain text* finds its cases by text similarity (see "Agent arms").
  - *Actions:* a second reading of the leftover quotes of all 75 development firms, with a new type `CONTRACT_CHANGE`. Of 3,006 distinct actions, those
    without a type went from 929 (31%) to 435 (14%); nearly all of these are not decisions (accounting, regulation, routine sales), and they are
    stored as situation facts. The rules were read on the same firms, so expect a larger share on new ones.
  - *Wrongly typed actions:* of 300 typed actions read at random, about 15% were only mentioned ("facilities acquired during the prior year", "stores
    opened for less than 14 months", "consolidated statement of operations") or of another type. `corrected_type` removes or retypes them. In 200 others,
    read after the correction, about 8% were still wrong, and most of those are corrected too. Only quotes were read, no outcomes.
  - *Thinking models:* `AGENT_THINKING=low|medium|high` with room to think in every call (`AGENT_THINKING_TOKENS`), the same for every arm.
    `sar-graphrag measure --trial 40` tries `AGENT_MODEL` on 40 targets, the same ones for every model, and reports unanswered forecasts, empty
    answers, decisions sent back and cost over all arms together. It shows no accuracy: a model must not be chosen by which arm it helps.
  - *Grounding check, after the first trial of a thinking model:* answers are read in plain characters (typographic hyphens and spaces, bold protocol
    words); the share of yes or no in a shown count, and a shown percentage rounded further, count as grounded. The same rule holds for every arm.
    So do correct running totals of shown amounts ("Q1 to Q3 sum to $43.68 M, $11.55 M short of the bar") and the change between two statement lines,
    which the graph arms are shown and the text arm has to work out. Of 2,800 totals changed at random, 11 passed. A refused decision is told which
    figure was the reason, outside the notes, and the third refusal is an abstention.
  - *`DECIDE|<reason>|yes/no`:* the reason comes before the answer, in every arm. A difference between two shown percentages counts as grounded.
  - *Analogical arm:* a profile with blank factors is asked for once more (`PROFILE_VERSION` 5, so all profiles are written again).
- **Memory while reading filings (December 2026).** A parsed filing holds its whole submission, all XBRL facts and the page, and the
  last 24 were kept: the full build ran out of memory on an 11 GB machine at the fifth firm. Now only the two statements and the
  text are kept, `MAX_SEC_READERS` (2) filings are parsed at once, and what was read is stored in `concept_cache/filings/`, so a
  restarted build does not download and parse it again.
  - *Accounting policies* are dropped before the cut, like the disclaimers. Together they were everything that was read of AUB.
  - What a regulator, a customer or a rival did, standing aims and explanations of a result are situation facts, not actions.
  - `build_quality.json` lists why records were rejected, the action types and 20 sample actions with their quotes. The build warns if one type dominates.
- **Repeated coreference edits (December 2026).** The model can list the same edit many times. Each was applied to the result of the
  one before, so an edit whose new text contains the old one twice could double a line dozens of times. This filled the memory of
  an 11 GB machine and stopped the full build. All edits of a line are now made in one pass, each once.
- **Entity labels (December 2026).** The model labels entities freely, and "Company", "Sector" or "Case" are also this graph's own
  node types. An acquired company was then stored as a study firm and lost its `ACTS_ON` edge, and one entity labelled "Case" stopped
  the full build. Such entities now get another label ("Organization", "Industry", "Entity"), and the build warns if any edge of the
  case graph does not reach the database.
- **Case counts in the graph tools (December 2026, before measuring).** `precedents` and `precedent_metrics` told cases apart by the day
  a fact was filed. A case's result is filed on the day its firm's next case begins, so many cases counted twice and some facts were
  shown under the neighbouring case's outcome, in both graph arms. A case is now identified by the day its outcome became public.
- **Token use (December 2026).** The build costs a fraction of what it did, with the same facts in the graph:
  - *Statements* no longer go through the extractor. They are parsed exactly, as the proposal says; the model's copy only
    duplicated them. The numeric silver standard therefore has nothing left to compare and reads n/a.
  - *Filings* are chunked, resolved and extracted once each. Cases of one firm share most of their quarters.
  - *Factor profiles* get the same facts on one line per metric.
  - `build` ends with the tokens and cost per step; they are also in `checkpoints/graph/stage_graph.json`.
- **After the first trial (December 2026).**
  - *Grounding check:* a percentage now counts, for every arm, if it is correct arithmetic on shown figures. This rescues few
    of the text arm's 16 abstentions: most of the rejected answers cited figures that no filing supports, because the 8B model
    invented year-over-year changes. The evaluation prints why an arm gave no answer.
  - *MD&A of Atlantic Union (AUB)* was the table-of-contents row in every filing. A contents row can no longer be taken for
    the section, and the build warns when a filing has under 1,500 characters of MD&A.
- **Third audit (December 2026): running the build.** Nothing here changes a label or fact, but two things change which
  cases are used:
  - *Targets* are now drawn with one random generator per firm, so a firm's targets are the same in a trial and in the study.
  - *Past windows* without a computable label are replaced by the next older one instead of leaving the firm short.
  - *Downloads and memory:* listing a firm's filings downloaded every full submission just to read its period, and kept it.
    The period now comes from the filing list, and only the filings that are used are downloaded.
  - *Speed:* the whole case store was rewritten to disk twice per case. It is no longer written at all: its parts were already
    cached. The entity registry no longer copies all its vectors for every name.
  - *Failures* stop the run or are listed, never skipped quietly (see "Run"). An SEC outage while planning no longer swaps a firm
    for a reserve, and an outage no longer stores unresolved or unsplit text in the cache.
  - *Firms* are looked up by CIK, because a ticker can be dropped or reused after a delisting.
  - *Disk:* local snapshots no longer hold a copy of the cache (Hugging Face uploads still do).
- **Second audit (December 2026).** Changes that alter labels, facts or scoring:
  - *Bank revenue:* the label used a bank's fee income (`RevenueFromContractWithCustomer...`) as its revenue. Order now: a
    total line (`Revenues`, ...), then contract revenue, and for banks net interest income. Figures of different kinds
    are never subtracted from each other.
  - *Segment rows* are left out of the statement text: they carried the same name as the company total.
  - *Pronouns* are replaced on whole words only ("it" was also replaced inside "profit").
  - *MD&A* is taken from its heading, not from the last place its title is mentioned.
  - *Actions:* only the closed taxonomy's types become nodes, and keywords match whole words (a share repurchase was typed
    as an acquisition, anything "industrial" as R&D).
  - *Support test* at extraction: a fact whose entity or figure does not occur in its source chunk is rejected.
    `build_quality.json` reports the rejection rate, extracted figures against the statements, missing revenue lines and
    windows, and the OTHER_ACTION share.
  - *Entities:* two different `us-gaap` tags are never merged. Cases are ordered before merging, so a rebuild is repeatable.
  - *Grounding:* the target's own ticker no longer counts as a cited precedent unless the reason says it is an earlier
    window; every precedent a tool has shown may be cited, not only the last set; tickers must be in capitals.
  - *Statistics:* every paired difference also has a firm-clustered interval and p-value, and H is shown per sector.
  - *Models:* `AGENT_MODEL` sets the arms' model separately from the extraction model. `measure` uses the build's embedding model.
  - *Failures:* an OpenRouter error inside a 200 response is retried, and an interrupted prediction run saves its finished rows.
- **Dead code removed:** the superseded definitions from §6a/6b/7a/7b that the later patch cells overrode
  (the single-registry `EntityResolver`, the first `build_unified_graph`s, the original tools and agent loop,
  `retrieve_precedents`, the legacy 3-way `direction()`).

## Tests

```bash
uv run pytest        # offline: synthetic cases, fake embeddings, scripted model; no API key or network
uv run ruff check src tests
```
