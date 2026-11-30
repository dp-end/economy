# BIST 100 Agentic Analytics Harness — CSE-481 Engineering Economics Project

An educational research system for 30 BIST 100 stocks (Nov 2021 – Nov 2026). It builds point-in-time datasets
(prices, quarterly fundamentals, macro, KAP news, central-bank speeches), runs event studies and backtests, and
wraps the deterministic tools in an **MCP server** and a **stateful agent harness**. In the harness, rules choose one
of 8 analytical labels, a **local LLM** (Qwen3-4B, 4-bit, with our fine-tuned LoRA adapter v4; no cloud API) only
explains the committed evidence, and a human accepts, modifies or rejects the result. In **question mode** the same
model answers a free Turkish question by calling the MCP tools, and the harness checks the answer. Every run is
logged for replay.

> **Not investment advice.** The system returns an evidence-backed *analytical state*, never a buy/sell order.
> There is no broker connection. Returns are nominal TRY unless stated otherwise.

Project brief: *Engineering Economics Project 2026, CSE-481* (Dr. Alper Özcan).

---

## 1. Quick start (about 10 minutes, no API key or model needed)

```bash
# 1) Python 3.12 and ffmpeg (ffmpeg only for re-transcribing speech audio)
python3.12 --version
brew install ffmpeg            # macOS; Linux: apt install ffmpeg

# 2) Code and environment
git clone https://github.com/dp-end/economy.git
cd economy
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3) Data cache (delivered separately as economy_data_2026-11-06.zip, ~10 MB)
unzip /path/to/economy_data_2026-11-06.zip      # creates ./data/

# 4) Check
pytest -q                                       # expected: all tests pass (≈ 1 minute)
cp .env.example .env                            # only EVDS_API_KEY, optional, see section 4
```

Then try the demos in section 3. Runs with the real model need the setup in section 4.

## 2. What is where

```
config/universe.csv        30 study stocks + 4 extra peers, sector and peer-group map (Step 1)
config/bist100_membership.csv  BIST 100 membership of the 34 stocks per index period, with the official source
config/policy_meetings.csv     TCMB and Fed rate-decision dates (holds included), with the official source
src/data/                  data loaders with on-disk caches: prices, fundamentals, KAP dates, macro, news, speech
src/indicators/            technical indicators, support/resistance, sector-relative features
src/events/                event studies: technical reversals, sector catch-up, calendar, earnings, news
src/backtest/              backtest engine (signal shift, costs, XU100 / equal-weight / sector-neutral benchmarks, trade log), strategy variants A–E, rolling windows, walk-forward
src/mcp_server/            MCP server with 15 deterministic tools + stdio client demo
src/harness/               evidence bundle, quality gate, decision log + replay, state machine, scan, question mode,
                           experiments
src/agents/                local-model client (mlx_lm.server, OpenAI-compatible), prompts, number/date/advice
                           validator, mock LLM
src/finetune/              fine-tuning data (v1–v4), Kaggle training notebook, PEFT -> MLX conversion, evaluation
src/submission/            knowledge-base file (RAG) and submission manifest + package
src/reports/               research reports, data dictionary, PDF builder
reports/                   committed outputs (event tables, summaries, backtests, decision logs, experiments)
reports/research/          final research reports (Markdown + PDF) and their interpretation notes
reports/local_llm/         dataset cards, training logs, base / v1 / v3 / v4 evaluations
models/                    model weights and adapters, NOT in git (see section 4)
tests/                     pytest suite (offline; uses the data cache)
data/                      cache, NOT in git (see section 5)
```

Main documents:

- `reports/research/final_report.pdf`: the final technical report.
- `reports/research/research_reports.pdf`: data dictionary, the five research reports and the system report
  (Report 6: backtests, harness, experiments A–E, decision log).
- `reports/research/00_data_dictionary.md`: every structured and unstructured field.
- `reports/research/01_…05_*.md`: technical reversals, sector catch-up, weekday patterns, earnings reaction,
  macro/news/speech context.

## Brief §32 function names

Every function name suggested in the brief can be imported from `src/spec_functions.py`. 16 existed under the same
name; the other 12 were built under a different name and are thin wrappers there (no new calculation).

| brief name | where it is done |
|---|---|
| `load_universe` | src/data/universe.py: load_universe |
| `get_stock_history` | src/data/prices.py: get_stock_history |
| `get_index_history` | src/data/prices.py: get_index_history |
| `build_sector_peer_groups` | src/data/universe.py: build_sector_peer_groups |
| `calculate_indicators` | src/mcp_server/tools.py: calculate_indicators (src/indicators/technical.py: add_all) |
| `calculate_bollinger_events` | src/events/technical_events.py: detect_events (Bollinger types) |
| `calculate_kama_state` | src/events/technical_events.py: states (kama_state, kama_turn) |
| `calculate_supertrend_state` | src/events/technical_events.py: states (st_state) |
| `calculate_ichimoku_state` | src/events/technical_events.py: states (cloud_pos); src/indicators/technical.py: ichimoku |
| `find_support_resistance` | src/mcp_server/tools.py: find_support_resistance (src/indicators/support_resistance.py) |
| `calculate_reversal_strength` | src/events/technical_events.py: event_table (direction-adjusted forward returns) |
| `rank_sector_laggards` | src/mcp_server/tools.py: rank_sector_relative_strength (every peer group) |
| `test_weekday_pattern` | src/mcp_server/tools.py: test_weekday_pattern |
| `detect_multiday_patterns` | src/events/calendar_patterns.py: pattern_table |
| `get_fundamental_metrics` | src/mcp_server/tools.py: get_fundamental_metrics (src/data/pit_fundamentals.py) |
| `calculate_quarterly_changes` | src/mcp_server/tools.py: calculate_fundamental_change |
| `align_financial_disclosure_dates` | src/data/kap_dates.py: load_kap_table / visible_asof_kap |
| `get_macro_context` | src/mcp_server/tools.py: get_macro_context (src/data/macro.py) |
| `extract_news_events` | src/data/news_tags.py: get_news_events |
| `transcribe_finance_video_segment` | src/data/speech.py: transcribe (+ merge_to_sentences) |
| `extract_speech_features` | src/data/speech_features.py: segment_features / get_speech_features |
| `build_evidence_bundle` | src/harness/evidence.py: build_evidence_bundle |
| `generate_strategy_variants` | src/backtest/strategies.py: generate_strategy_variants |
| `run_backtest` | src/backtest/engine.py: run_backtest (MCP: src/mcp_server/tools.py: run_backtest) |
| `calculate_performance` | src/backtest/engine.py: calculate_performance |
| `check_data_quality` | src/harness/quality_gate.py: check_data_quality |
| `log_decision` | src/harness/decision_log.py: log_decision |
| `replay_analysis` | src/harness/decision_log.py: replay_analysis |

## 3. Demos (no API key)

```bash
# Full harness on one case with the mock LLM. Writes only to reports/decision_log_demo.sqlite.
python -m src.harness.state_machine ASELS 2026-11-06 --mock --review ACCEPT --reason "demo"

# Safe-failure cases
python -m src.harness.state_machine ASELS 2023-02-15 --mock --review ACCEPT --reason "earthquake"   # ANALYSIS_UNSAFE
python -m src.harness.state_machine YOKBOYLE 2026-11-06 --mock --review ACCEPT --reason "unknown"   # HARD_BLOCK

# Universe scan (spec §33): rule layer on all 30 stocks, no LLM; then the top 3 catch-up candidates
# through the full harness with the mock LLM. Writes to reports/decision_log_demo.sqlite and reports/scans/.
python -m src.harness.scan 2026-11-06 --demo-db                                  # no candidates that day
python -m src.harness.scan 2026-01-09 --run --mock --review ACCEPT --reason "demo"  # 4 candidates, 3 analysed
python -m src.harness.scan --replay <scan_id> --demo-db
# other questions: --action TECHNICAL_REVERSAL_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE

# Decision log, replay and episodic memory (demo database)
python -m src.harness.decision_log

# Question mode (local model, no cloud API): free-form question -> model calls MCP tools -> harness checks
#   1) start the local model server (separate venv-llm, offline) WITHOUT --adapter-path: the client sends the
#      LoRA adapter with every request (mlx_lm.server applies --adapter-path only to model 'default_model' and
#      silently serves the base model for a real model path):
#      HF_HUB_OFFLINE=1 venv-llm/bin/mlx_lm.server --model models/Qwen3-4B-Instruct-2507-4bit --port 8080 --prompt-cache-size 0
#      (--prompt-cache-size 0: with the cache on, an answer depended on the previous question; ~50% slower)
#   2) ask (analysis-date ceiling, max 6 tool calls, log reports/question_log.sqlite; fine-tuned adapter
#      models/adapters/bist-qwen3-4b-v4 by default, temperature 0, seed 42 (--seed)).
#      Checks: blocking = numbers/dates not in the tool outputs, wrong explicit sign, advice/target price, label not
#      allowed or not the rule label (src/harness/action_rules.py); one correction request, critical problems first,
#      then the answer is withheld (ANALYSIS_UNSAFE). Audit notes = rule-line yes/no items, "bilinmiyor" for a value
#      the tool returned, mis-copied warning, number under the wrong label, "sektör güçlü/zayıf" against the sign of
#      the sector median, an "unfinished events" line when the tool has none (src/harness/semantic_checks.py): shown
#      under the answer as "Denetim notu (harness ...)". A weekday description, technical condition or period start
#      that contradicts the question is refused before the call (no date in the question -> start 2024-01-01). If a
#      catch-up answer lacks the lagging stock's fundamentals (and the stock has them), the harness reminds once. test_weekday_pattern also accepts a Turkish description
#      ("Pazartesi ve Salı yükseliş, ardından Çarşamba Perşembe Cuma düşüş" -> week:UU-DDD, src/mcp_server/pattern_tr.py).
#      Full trace per question in reports/traces/<qid>.json: code commit, model + base revision + adapter SHA-256,
#      system and user prompt, tool definitions, every model/tool step with timestamps, tool params + date ranges,
#      model-seen and full tool outputs, harness messages, checks, final answer and audit notes.
#   Scenario traces for the presentation (5 scenarios, 74 runs, main = round 10): reports/traces/INDEX.md
#   (python -m src.submission.trace_index rebuilds the index).
python -m src.harness.question_mode --asof 2026-09-10 "Perakende sektöründe (BIMAS, MGROS, MAVI) ..."
python -m src.harness.question_mode --adapter none --asof 2026-09-10 "..."   # base model, for the comparison
python -m src.harness.question_mode --replay <qid>     # re-run the logged tool calls, compare outputs

# MCP: start the server as a subprocess (stdio), list the 15 tools, call each once
python -m src.mcp_server.client_demo
# Analysis-date ceiling: no tool shows data after this day; later end/asof/date requests are clamped and
# reported in 'date_warnings' (in code: with data_ceiling("2026-09-10"): ...)
BIST_DATA_CEILING=2026-09-10 python -m src.mcp_server.server
# Sector laggard for any ticker list (Turkish sector names also work, e.g. 'perakende') and the catch-up history:
#   rank_sector_relative_strength(tickers=["BIMAS","MGROS","MAVI"], horizon=20)
#   run_backtest(strategy="catch_up", tickers=[...], start="2024-01-01")  -> 5/10/20-day hit rate, full-close rate,
#   false positives; threshold = the stock's current lag unless given; open windows are excluded and counted
# Weekly sequences with an in-sample / out-of-sample split and a rule-based stability verdict:
#   test_weekday_pattern(ticker="THYAO", pattern="week:DDD-UU", start="2024-01-01", oos_start="2026-01-01")
#   (D down, U up, . any; the dash splits condition days from outcome days; stable = IS p<0.05 AND same sign OOS AND n>=10)
# Band touches and condition comparison (single vs combined states at the event):
#   detect_reversal_events(ticker="ASELS", event="bb_lower_touch", start="2024-01-01",
#                          conditions=["rsi_dip+hacim_yuksek", "st_asagi+bulut_alti"])
#   (touch = intraday Low <= lower band, first day of a run, 5 days apart; computed per call, not in R1's table)
# Quarterly changes for every statement disclosed in a period + 1/5/20-day reaction vs XU100 and the peer basket:
#   calculate_fundamental_change(ticker="TUPRS", start="2024-01-01", end="2026-09-10")
#   (selected by KAP reaction day; windows not closed by the analysis date stay empty; improving = R4 §8 measures)
# Macro period summary (FX, TCMB decisions, CPI, Fed) + a stock's historical USD/TRY relation:
#   get_macro_context(start="2024-01-01", end="2026-09-10", ticker="EREGL")
#   (month-end rows above 60 trading days; daily HAC beta as in R5 + fast-FX months vs other months)

# Rebuild the research reports and the PDF (needs Google Chrome for the PDF step)
python -m src.reports.build_reports
python -m src.reports.pdf
```

The 8 actions: `HOLD`, `WATCH`, `INVESTIGATE`, `POTENTIAL_CATCH_UP_CANDIDATE`, `TECHNICAL_REVERSAL_CANDIDATE`,
`FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, `REJECT_SIGNAL`, `ANALYSIS_UNSAFE`.

## 4. Runs with the local model

There is no cloud LLM: every LLM call goes to a local `mlx_lm.server` (Apple Silicon Mac, MLX). The only key is
`EVDS_API_KEY` in `.env` (copy `.env.example`; `.env` is git-ignored, never commit it), needed only to re-download
the TCMB macro series (Step 8).

**Setup (once).**

```bash
# 1) Separate environment for the model server
python3.12 -m venv venv-llm
venv-llm/bin/pip install mlx-lm==0.32.2

# 2) Base weights: Qwen3-4B-Instruct-2507, 4-bit MLX, pinned revision (~2.1 GB)
venv-llm/bin/hf download mlx-community/Qwen3-4B-Instruct-2507-4bit \
    --revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b --local-dir models/Qwen3-4B-Instruct-2507-4bit

# 3) Fine-tuned adapter v4 (56 MB, delivered in the submission package): copy adapters.safetensors and
#    adapter_config.json from submission/adapter/mlx/ to models/adapters/bist-qwen3-4b-v4/

# 4) Start the server in its own terminal and keep it running. Do NOT pass --adapter-path: the client sends the
#    adapter with every request (see section 3, question mode).
HF_HUB_OFFLINE=1 venv-llm/bin/mlx_lm.server --model models/Qwen3-4B-Instruct-2507-4bit --port 8080 --prompt-cache-size 0

# 5) Check (prints whether the local model answers)
python check_env.py
```

**Real runs** (temperature 0, seed 42; `LOCAL_ADAPTER=none` for the base model, question mode also has
`--adapter none`):

```bash
# Full harness on one case; asks for a human review in the terminal; writes to reports/decision_log.sqlite
python -m src.harness.state_machine ASELS 2026-11-06

# Universe scan with the full harness for the selected candidates (one human review per candidate)
python -m src.harness.scan 2026-01-09 --run

# Harness experiments A–E (6 cases × 2 runs, about 2–3 hours on the laptop, resumable;
# caffeinate keeps the Mac awake).
# Results are already committed in reports/experiments/ and reports/harness_experiments.csv.
caffeinate -i python -m src.harness.experiments
python -m src.harness.experiments --rescore-text     # date and advice check on stored texts, no model call
```

> **Warning:** `python -m src.harness.experiments --fresh` deletes the committed experiment results. `--mock`
> appends to the same `raw.jsonl`. Use both only in a copy of the repository.

The experiments in the reports were run on 28–29 November 2026 with
`models/Qwen3-4B-Instruct-2507-4bit` + `models/adapters/bist-qwen3-4b-v4`.

**Fine-tuning, evaluation and the submission package.**

```bash
python -m src.finetune.dataset_v4                    # training data -> data/finetune_v4/ (about a minute)
venv-llm/bin/python -m src.finetune.train_gpu prepare --data data/finetune_v4 --out dist/kaggle_v4 \
    --notebook src/finetune/kaggle_train_v4.ipynb    # package for the Kaggle T4 notebook (training runs there)
venv-llm/bin/python -m src.finetune.peft_to_mlx models/adapters/bist-qwen3-4b-v4-peft \
    models/adapters/bist-qwen3-4b-v4                 # Kaggle (PEFT) adapter -> MLX adapter
python -m src.finetune.evaluate --out reports/local_llm/eval_v4     # base / v1 / v4 on 60 held-out questions
python -m src.submission.knowledge_base             # RAG file: KAP, RSS, speeches, rules, tools, dictionary
python -m src.submission.manifest                   # submission/ + dist/submission_<commit>.zip (needs a clean tree)
```

## 5. Data: archive or rebuild from sources

`data/` is not in git. It contains third-party data (KAP, İş Yatırım, Fintables, TCMB) that is shared only for
course evaluation. There are two options:

**A. Archive (recommended).** Unzip `economy_data_2026-11-06.zip` in the repository root. The maintainer creates it
with `python -m src.data.pack_data` (raw speech audio is excluded; transcripts and official texts are included).

**B. Rebuild from the original sources** (≈ 1 hour; run from the repository root, in this order):

| Step | Command | Source / note |
|---|---|---|
| 2 | `python -m src.data.prices` | İş Yatırım daily prices (public endpoint), quality report → `reports/price_quality.csv` |
| 2 | `python -m src.data.yahoo_prices` | Yahoo Finance, validation only |
| 2 | *manual* | Fintables quarterly statements: download `<TICKER> (TRY).xlsx` for the 30 stocks into `data/fintables/` (needs Fintables access); check with `python -m src.data.fundamentals` |
| 7 | `python -m src.data.disclosure_dates` then `python -m src.data.kap_dates` | legal filing windows, then real KAP publication times (public KAP API, polite 4 s pauses) |
| 8 | `python -m src.data.macro` | TCMB EVDS (needs `EVDS_API_KEY`); Fed table is in the code |
| 10 | `python -m src.data.kap_news` | KAP material-event disclosures 2021–2026 (~630 requests, ~45 min) |
| 10 | `python -m src.data.rss_news` | AA / BloombergHT / TRT RSS; archive grows from the day you start |
| 10 | `python -m src.data.news_tags` | keyword tagging → `reports/news_events.parquet` |
| 10B | `python -m src.data.speech` then `python -m src.data.speech_features` | Fed audio + Whisper (needs ffmpeg), TCMB official text; claim verification |
| 1d | `python -m src.data.market_cap` | İş Yatırım daily market capitalisation (150 requests); checks and aligns capital changes |

Then rebuild the research outputs:

```bash
python -m src.events.technical_events      # Step 4
python -m src.events.sector_catchup        # Step 5
python -m src.events.calendar_patterns     # Step 6
python -m src.events.earnings_reaction     # Step 7C (point-in-time fundamentals, src/data/pit_fundamentals.py)
python -m src.data.valuation               # daily P/E, P/B, EV/EBITDA -> reports/valuation_daily.parquet
python -m src.events.news_reaction         # Step 10C
python -m src.backtest.engine              # Step 9: engine checks (look-ahead test, costs)
python -m src.backtest.strategies          # Step 9–10: variants A–E vs benchmarks, trades, rolling windows, walk-forward
python -m src.reports.build_reports && python -m src.reports.pdf
```

Prices end on **2026-11-06**. Later data would change the numbers in the reports. Re-running the downloads on
another day gives a longer sample.

## 6. Point-in-time rules (no look-ahead)

- **Fundamentals:** usable only from the KAP **event day**, the first trading day after the real publication time
  (88% of filings are published after 18:00). Legal deadlines are not used.
- **Fundamental versions and units** (`src/data/pit_fundamentals.py`): Fintables keeps the latest version of each
  figure. For the 24 companies that apply inflation accounting (TMS 29) it shows the 2022Q4 – 2023Q3 restatements,
  which were published a year later, and re-expresses later figures in the money of the latest balance sheet
  (checked against 20 published figures; `python -m src.data.pit_fundamentals` prints the evidence). A figure is
  used only from the day its version was published, comparisons stay within one unit, and amounts are shown in the
  money of their report.
- **Earnings thirds:** a company's third is decided against the previous quarter's cut-offs, using only figures
  already published on its event day.
- **Valuation:** market capitalisation at that day's close and the latest statement public that day;
  inflation-accounting earnings, EBITDA and equity are moved to the money of the latest CPI published that day.
- **Macro:** CPI from the 3rd of the following month; Fed decisions from the first BIST day after the
  announcement; FX and policy rate at that day's close.
- **News and speeches:** usable from their event day. A speech published after the close is not part of that day's
  analysis.
- **Technical events:** use only past closes. Historical hit rates use only events whose forward window had closed
  before the analysis date.
- **Backtests:** shift signals by one day and charge 0.15% one-way costs.
- **Quality gate:** checks every source date against the analysis date and blocks the analysis if any is later.

The tests enforce these rules: `tests/test_harness.py`, `tests/test_strategies.py`, `tests/test_kap_dates.py`,
`tests/test_pit_fundamentals.py`, `tests/test_earnings.py` and others.

## 7. Tests

```bash
pytest -q            # whole suite, offline, uses data/ and reports/
pytest -q tests/test_harness.py tests/test_state_machine.py tests/test_mcp.py   # harness only
```

No test needs a key or the model server. LLM behaviour is tested with `MockLLM`.

## 8. Known limitations

- **Sample:** 30 stocks, five years, nominal TRY. Survivorship: the 2026 index list is used for the whole period.
  Index membership is checked at the start of every harness run and scan (`config/bist100_membership.csv`): all 34
  stocks are BIST 100 members in the current period (1 Oct – 31 Dec 2026, Borsa İstanbul / KAP 21 Sep 2026); a
  stock listed as a non-member gets a gate warning. Earlier periods are not recorded, so historical runs show
  membership as "not verified" without a warning.
- **Fundamentals data:** around the inflation-accounting switch (2022Q4 – 2024Q1) earnings cannot be ranked,
  because the restated figures were published a year later. EBITDA, leverage, liquidity, cash-flow and return
  ratios are computed (`src/data/pit_fundamentals.py`; EBITDA, operating cash flow and net debt checked against
  published company figures) and daily valuation ratios (P/E, P/B, EV/EBITDA) are computed. Report 4 tests four
  of them as hypotheses written before testing (EBITDA growth, EBITDA-margin change, deleveraging, cash conversion;
  only the margin change is confirmed); liquidity ratios and EV/EBITDA are not tested. P/E cannot be computed for the 24 inflation-accounting companies from
  about May 2023 to March 2024, because the unrestated profits the market saw then are not in Fintables. Fintables
  keeps only the latest version of each figure, so later corrections are carried back into earlier periods (one
  small case found).
- **News:** RSS has no history, so news statistics rely on KAP. Categories come from keyword rules.
- **Speeches:** only two official speeches (no instructor-approved list arrived). The TCMB YouTube video required a
  bot sign-in that we did not bypass, so the official text was used instead.
- **Validator:** the number, date and advice checks catch invented numbers and dates and advice phrases, but not
  wrong interpretations (for example a wrong evidence id).
- **Local model:** 68% correct labels on 60 unseen questions (base model 23%); weekday-pattern questions are weak
  (4 of 10). In the harness the rules choose the label, so this affects question mode, not versions D/E.
  Model runs need an Apple Silicon Mac (MLX).

See section "Limitations" in each research report.
