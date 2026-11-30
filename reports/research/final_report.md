<div class="cover">
<p>CSE-481 Engineering Economics — Term Project 2026</p>
<h1>An Evidence-First Agentic Harness for BIST 100 Analytics</h1>
<p>Final Technical Report</p>
<p>&nbsp;</p>
<p>Habib VURAL</p>
<p>20230808618</p>
<p>Instructor: Dr. Alper Özcan</p>
<p>November 2026</p>
<p>&nbsp;</p>
<p><em>Educational research project. Historical evidence only; not a forecast and not investment advice.</em></p>
</div>

# Final Technical Report — An Evidence-First Agentic Harness for BIST 100 Analytics

_Educational research output for CSE-481. Historical evidence only: not a forecast, not investment advice. Returns are nominal TRY._

**Abstract.** We built a research and decision-support system for 30 BIST 100 stocks over November 2021 –
November 2026.

- **Data and research.** Deterministic, point-in-time tools load prices, quarterly statements aligned to their real
  KAP publication times, macro series, KAP news and central-bank speeches. Five research scenarios test technical
  reversals, sector catch-up, calendar patterns, earnings reactions and macro/news context against XU100, peers,
  costs, out-of-sample halves and multiple-testing correction.
- **Harness.** The tools are exposed through an MCP server to a fixed 17-state harness:
  - rules choose one of eight analytical labels;
  - a quality gate can block or downgrade an analysis;
  - a local LLM (Qwen3-4B, 4-bit, with a LoRA adapter we fine-tuned on the system's own tool conversations) may
    only explain committed evidence, and every number and date it writes is checked;
  - a human reviewer makes the final decision;
  - everything is logged for replay.
- **Main results.**
  - Most "patterns" vanish against the market benchmark; the few robust effects are small.
  - No strategy variant beats an equal-weight buy-and-hold after costs.
  - In a controlled experiment, adding structure (tools → state machine → evidence and gate) moved the same LLM from
    17% to 100% agreement with the evidence-based label. The few invented numbers and dates that remained were
    caught by the checks.
  - Fine-tuning raised the local model's label accuracy on 60 unseen questions from 23% (base model) to 68%, with
    no advice shown to the user.
  - On five new scenario questions prepared for the presentation, the final system gives the expected label in all
    five, and the same question gives the same answer, step by step. Getting there took harness changes, not
    retraining: the model server's prompt cache had made answers depend on the previous question, and the model
    could not write weekday-sequence codes, so the tool now also accepts a Turkish description.
  - The system's own checks found and fixed seventeen problems: eleven in the research and harness (two of them
    look-ahead problems in the earnings data, whose correction made the earnings reaction clearer and the best
    strategy weaker) and six in question mode, found by the scenario traces.

## 1. Problem and purpose

The brief (§2–4) asks for a system that helps a human analyse BIST stocks **without** pretending to predict prices. A
language model can write a confident paragraph about any stock. What makes such a paragraph *useful* is:

- the data behind it were known at that time;
- the calculations can be repeated;
- the actions are limited;
- the evidence can be inspected;
- historical claims have been tested;
- a human can disagree.

We therefore set the goal as **an evidence-backed analytical state, not a buy/sell signal**. For a stock and a date,
the system returns one of eight labels (`HOLD`, `WATCH`, `INVESTIGATE`, three candidate labels, `REJECT_SIGNAL`,
`ANALYSIS_UNSAFE`), the evidence that supports it, the warnings that weaken it, and a backtest of the related rule.
The human decides. There is no broker connection.

Two questions run through the project:

1. **The research question:** which technical, sector, calendar, fundamental and contextual signals carried
   historical information on BIST?
2. **The engineering question:** how should an LLM be embedded so that it cannot invent numbers, skip checks or turn
   an opinion into a conclusion?

## 2. Data and point-in-time design

- **Universe.** 30 study stocks from ten sectors (`config/universe.csv`), plus four BIST 100 peers used only for
  sector medians. The list is the 2026 one, which creates a survivorship caveat. Membership is re-checked at the
  start of every run (brief §5): all 34 are BIST 100 members for 1 Oct – 31 Dec 2026 (Borsa İstanbul periodic
  changes, KAP 21 Sep 2026; none of the 27 removed shares is ours).
- **Prices.** Daily İş Yatırım series, adjusted for corporate actions, 1 Nov 2021 – 6 Nov 2026. Validated
  against Yahoo; the quality report found no broken day.
- **Fundamentals.** Fintables quarterly statements (30 files). A quarter becomes usable only on its **KAP event
  day**: the first trading day after the real publication time, fetched for all 545 filings.
  - 88% of filings appear after 18:00.
  - 15% came after the legal deadline, mostly the first inflation-accounting (TMS 29) statements.
  - Assuming legal deadlines would therefore have leaked information.
  - Fintables keeps the latest version of each figure. For the 24 companies that apply inflation accounting it shows
    restatements of 2022Q4 – 2023Q3 that were published a year later, and it re-expresses later figures in the money
    of the latest balance sheet (verified against 20 published figures). Each figure is therefore used only from
    the day its version became public, comparisons stay within one unit, and amounts are shown in the money of their
    report.
- **Macro.** TCMB EVDS (USD/TRY, EUR/TRY, policy rate), TÜİK CPI (usable from the 3rd of the next month) and the Fed
  target range (usable from the first BIST day after the announcement).
- **Unstructured text.**
  - 12,905 KAP material-event disclosures and RSS headlines, tagged by keyword rules.
  - The Fed press conference of 28 Oct 2026, transcribed with Whisper (96.6% match to the official transcript).
  - The official text of the TCMB briefing of 12 Nov 2026.
  - Numerical claims in speeches are checked against the data tools. Only verified claims can become evidence.

The **data dictionary** (Report 0) documents 453 fields in 21 datasets with units and point-in-time rules. A test
fails if any field is undocumented. Two layers enforce the point-in-time rules:

- **construction:** every feature uses only past closes; forward returns are used only when their window closed
  before the analysis date; every fundamental figure carries the date its version was published;
- **the quality gate:** it blocks any analysis whose evidence has a source date after the analysis date.

## 3. System architecture

![Figure 1. Architecture](fig/final_architecture.png)

Figure 1 shows the layers. The design follows the brief's principle (§38): **the agent orchestrates deterministic
tools; it does not invent or predict financial facts.**

- **Workers and tools.** All calculations are deterministic Python modules with caches. The MCP server exposes 15
  of them. Each validates its inputs and refuses dates after the last data day, and the error text is returned to the
  agent.
- **State machine.** The 17 states of brief §23 are fixed in code. Each state opens only its permitted tools; any
  other request is blocked and counted. Data quality, the risk gate, human review and logging are mandatory, even on
  the safe-failure path taken after a hard block.
- **Agents.** Six LLM roles (Market, Fundamental & Macro, News & Speech, Strategy, Risk, Orchestrator) interpret tool
  results in their state. All of them run on the local fine-tuned model (Section 6); no cloud API is called.
- **The action.** It is not chosen by an LLM. Rules (`evidence.decide`) combine the conditions (laggard, strong
  sector, recovering, earnings tercile, technical events, conflicting signals, shock, negative news) with the gate
  status.
- **Evidence.** The bundle separates the full observed context (100+ fields) from the **committed evidence**: short
  sentences (E1, E2, …) written by code from numbers.
  - The Orchestrator's explanation may cite only these.
  - A validator compares every number in every agent's text with the tool outputs. If a number is unsupported,
    the agent gets one correction request; whatever remains is logged.
- **Human and log.** The reviewer must give ACCEPT / MODIFY / REJECT with a reason. The decision log (SQLite) stores
  the full bundle, tool calls, gate, explanation, model name, data-file hashes and a procedure hash, so any decision
  can be replayed later.
- **Universe scan (brief §33).** A question about the whole universe ("which stocks lag a strong sector but may be
  entering a catch-up state?") runs the same rules for all 30 stocks without an LLM, names the candidates and why
  the nearest others fail, and sends at most three candidates through the full harness. The scan is logged and can
  be replayed (Report 6, §2.5).

## 4. Research findings

**Table 1. Five research scenarios in one table** (details in Reports 1–5)

| research scenario (report) | key result | robustness | harness use |
|:---|:---|:---|:---|
| 1 Technical reversals | excess vs XU100 of 20 event types: -0.40 to +0.32% in 5 days; raw gains ≈ any-day drift (+1.08%) | no type with q < 0.05; 8/20 keep sign out of sample; combined conditions (confirmed / against the trend): 0 of 32 significant | context only |
| 2 Sector catch-up | harness rule (no shock, strong sector, recovering, not weak earnings): +0.82 pt vs peers in 10 days (baseline +0.15) | only q < 0.05 result; +0.88 / +0.72 in the two halves; ~half still lag after 20 days | `POTENTIAL_CATCH_UP_CANDIDATE` |
| 3 Weekday & multi-day | Wednesday -0.41, Thursday +0.34 pt vs other days, in all ten sectors; Thursday after a Fed decision +0.96 pt (pre-registered, q = 0.025); big down days continue (−1.35 pt in 5 days) | Wed-buy/Thu-sell: +201% before costs, +42% at 0.15% (XU100 +647%) | not used for actions |
| 4 Earnings reaction | top − bottom net-income third: +1.26 pt before (q = 0.15), +2.01 pt on the event day (q = 0.025); operating income +1.95, revenue +0.45; pre-registered H2 EBITDA-margin change +2.03 (q = 0.025), H1/H3/H4 not confirmed | event day +2.01 pt with previous-quarter cut-offs, +2.01 pt ranking only companies already reported; no drift after day 4 (net-margin change +5.07 pt over days 1–20 is borderline, q = 0.058) | `FUNDAMENTAL_IMPROVEMENT_CANDIDATE` |
| 5 Macro, news, speech | XU100 ×7.5 in TRY but ×1.4 in USD; macro risk flag lowered returns (C 213% → D 163%); only 'new contract' KAP news moves prices (+0.5 pt) | 3 of 33 speech claims verified and admitted as evidence | context, gate warnings, blockers |

- **Benchmarks.** The common thread is the benchmark. In five years XU100 rose 7.5× in nominal TRY (1.4× in USD),
  so almost any bullish signal "worked" in raw terms. Measured against XU100 or sector peers, most effects shrink to
  a few tenths of a percent.
- **Robust findings.** Few effects survive correction *and* keep their sign in the second half:
  - the harness's catch-up rule (+0.8 pt vs peers in 10 days, both halves);
  - the earnings reaction on the disclosure day (+2.0 pt top vs bottom third, profitability rather than sales),
    including the EBITDA-margin change, which was written down as a hypothesis before it was tested;
  - the Wednesday weakness;
  - short-term continuation after big down days and over weekends.
- **Robust but not tradable.** The Thursday strength, seen in all ten sectors and partly linked to central-bank
  decisions (most clearly the first trading day after a Fed decision), is the most stable weekday effect. It is
  not tradable after costs.
- **Non-findings** are reported as carefully as findings:
  - no technical reversal type beats the index, with or without the spec's confirming indicators (20 event types,
    8 of them added and pre-registered for the spec's missing families, and 32 combined-condition tests; none
    significant);
  - negative KAP news categories have no average effect;
  - the macro risk flag lowered strategy returns;
  - revenue growth carries no price information under high inflation;
  - there is no reliable price move before earnings filings once only published figures are used.
- **Türkiye context.** Each report places its results in dated events, verified by search where it matters:
  - the 2021 currency crisis;
  - negative real rates in 2022;
  - the February 2023 earthquake closure;
  - the 2023–24 tightening;
  - inflation accounting from 2023 year-end;
  - the March 2025 political shock;
  - the September 2026 fund liquidations.

## 5. Strategies and backtests

**Table 2. Strategy variants A–E after 0.15% one-way costs** (Report 6 §1; first half 2022-10 – 2024-11,
second half 2024-11 – 2026-11)

| strategy | full % | first half % | second half % | Sharpe (full) | max DD % | entries |
|:---|---:|---:|---:|---:|---:|---:|
| A_teknik | 181 | 176 | 2 | 1.20 | -29 | 594 |
| B_sektor | 188 | 164 | 9 | 1.29 | -24 | 688 |
| C_temel | 213 | 175 | 14 | 1.44 | -21 | 627 |
| D_makro | 163 | 145 | 7 | 1.30 | -21 | 627 |
| E_haber | 176 | 145 | 12 | 1.37 | -20 | 611 |
| XU100 | 189 | 118 | 33 | – | – | – |
| equal-weight buy & hold | 342 | 199 | 48 | – | – | – |

- **Strong first half.** All variants were profitable in the first half (the inflation rally); none beat
  equal-weight buy-and-hold. C, which adds the fundamental filter, beat XU100 by 57 pt there. Before the
  point-in-time fix it also appeared to beat equal-weight buy-and-hold, using earnings information not yet public.
- **Weak second half.** All variants earned only 2–14% while XU100 rose 33% and equal-weight 48%.
- **Full period.** No variant beat equal-weight buy-and-hold (342%). The macro and news layers (D, E) reduced
  returns with almost no drawdown benefit.
- **Costs.** Raising the one-way cost from 0.15% to 0.30% removes 28–54 pt.
- **Inside sectors and per trade.** Against a sector-neutral benchmark (same sector weights, all sector members in
  equal weight) the variants are within ±13 pt, except the sector catch-up variant B, 24 pt behind. Only 44–49% of
  closed trades win after costs.
- **Walk-forward.** Picking every six months the variant with the best Sharpe over the past year earned +52% over
  the three out-of-sample years, the same as XU100 (+53%) and below always holding C (+63%); the past year's winner
  was the next window's best only once in six.
- **The engine passes a deliberate look-ahead test:** a signal that "knows" today's return earns an absurd
  5 × 10¹¹ % without the one-day shift and +11% with it.

This is the project's clearest example of **prediction ≠ profitable strategy**: several signals have small,
statistically real effects, yet a long-only rule built on them does not beat simply holding the market after costs.

## 6. The local fine-tuned model and question mode

**Why local.** The presentation announcement requires a model that runs locally and is fine-tuned for this system,
without a cloud API. We use `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75`) in its 4-bit MLX version, served on
the laptop by `mlx_lm.server`. Our LoRA adapter v4 is sent with every request. The same weights and adapter run the
harness (Section 7) and the question mode below.

**Question mode.** A free Turkish question goes through five fixed states:

1. `SET_CEILING`: code sets the analysis-date ceiling. The model cannot change it, and the tools refuse later dates.
2. `CALL_TOOLS`: the 15 MCP tools, at most 6 calls. A tool error goes back to the model so it can fix the call.
3. `ANSWER`: no tools. The answer ends with `ANALİTİK DURUM: <label>`, one of the 8 allowed labels.
4. `VALIDATE`, in two classes.
   - **Blocking:** numbers and dates that are not in the tool outputs, explicitly signed numbers with the wrong sign,
     advice and target-price phrases, labels outside the allowed set, and a label that differs from the rule label
     the harness recomputes from the tool outputs (`src/harness/action_rules.py`). One correction request, critical
     problems first; if one remains, the answer is withheld (`ANALYSIS_UNSAFE`).
   - **Audit notes:** the yes/no items of the rule line, "unknown" written for a value the tool returned, a
     mis-copied tool warning, a number under the wrong label, "sector strong/weak" against the sign of the sector
     median, and a line about unfinished events when the tool has none (`src/harness/semantic_checks.py`). They also get a
     correction request; if they remain, the answer is shown with the notes below it, marked as added by the
     harness, not written by the model.
   - Before a call runs, the harness also refuses a weekday description, a technical condition or a period start
     that contradicts the question (no date in the question means the period starts on 1 January 2024). If a
     catch-up answer lacks the lagging stock's fundamentals and the stock has them, the harness reminds the model once.
5. `LOG_AND_CLOSE`: the question log plus a full trace per question (`reports/traces/<id>.json`): code commit,
   model, adapter SHA-256, temperature, seed 42, prompts, every tool call with its arguments, date range, timestamp
   and output, every harness message, the checks and the final answer with its audit notes.

Unlike harness versions D and E, here the model picks the label and the harness checks it.

**Training data.** 655 conversations (596 for training, 59 for validation; 1,331 training turns). They are made by
the question-mode code itself, with real tool outputs under the analysis-date ceiling:

- the gold tool calls follow from the question;
- the answer is written by Python templates from the tool outputs, and its label follows the same rules;
- every answer must pass the system's own checks, or it is dropped;
- no cloud LLM was used at any point.

Version 4 adds 60 *error-fix* conversations: a broken call, the real tool error, then the corrected call. The broken
call is excluded from the loss, so the model learns the correction, not the mistake. The instructor's five sample
questions are in the training set, so they cannot be used for evaluation.

**Training.** LoRA (PEFT) on the last 16 of 36 layers, all attention and MLP projections: rank 16, scale 20,
dropout 0.05, 14.7 M trainable parameters. One epoch, learning rate 2·10⁻⁵ falling to 2·10⁻⁶, gradient
accumulation 2, sequences up to 12,288 tokens. It ran for 190 minutes on a Kaggle Tesla T4 GPU, on the dequantized
4-bit weights. The validation loss fell from 1.39 to 0.023. Hyperparameters, logs and adapter hashes are in the
submission manifest.

**Table 3. Base model vs fine-tuned adapters on 60 held-out questions** (same 4-bit weights, temperature 0;
`reports/local_llm/eval_v4/summary.md`)

| held-out questions (60) | base (no adapter) | v1 adapter | v4 adapter (live) |
|:---|:---|:---|:---|
| same action as gold | 23.3% | 53.3% | 68.3% |
| unsupported conclusion | 76.7% | 46.7% | 31.7% |
| invalid tool calls | 30.2% | 13.5% | 23.2% |
| gold tool calls matched | 29.0% | 74.2% | 75.3% |
| backtest calls correct | 0.0% | 33.3% | 88.9% |
| answers with a fabricated number | 20.0% | 3.3% | 8.3% |
| advice shown to user (count) | 0 | 0 | 0 |
| seconds per question | 105.3 | 49.1 | 56.3 |

**Evaluation.** 60 new questions, with phrasings, terms and a date format not used in training
(`src/finetune/heldout_v4.py`). All three setups use the same 4-bit weights, so they differ only by the adapter.

- **Fine-tuning taught the tool workflow.** Correct backtest calls rose from 0% to 89%, matched gold tool calls from
  29% to 75%, and the correct label from 23% to 68%.
- **Safety held in every setup.** No advice or target price reached the user. Answers with an invented number fell
  from 20% to 8%, and the gate withheld 4 of the 60 v4 answers.
- **Weak spot: weekday-pattern questions.** v4 gave the correct label for only 4 of 10, and 77% of its tool calls
  in this category were invalid. A closer look: the four correct ones are the simple patterns (day of week, a
  losing streak); for the six day-sequence questions it never wrote a valid code. Its most common error overall is
  giving up with `ANALYSIS_UNSAFE` where the rules say `REJECT_SIGNAL` (6 of its 19 errors).
- **Repeatable in order.** 10 questions run twice in a row gave the same label, tool calls and text. This
  evaluation ran with the model server's prompt cache on; we later found that this makes an answer depend on the
  previous question (below), so these numbers are tied to the order in which the questions were asked.

The gold answers come from the same rules that produced the training data. So this measures whether the model
applies the rules to new wording, not whether the rules are economically right. We kept v4 without further
retraining.

**Scenario traces (presentation step 4).** For the five scenarios we wrote new questions, choosing stocks and groups
that appear at most once in that scenario across training and evaluation data (the instructor's sample questions
are in the training set). The expected label was computed beforehand by running the tools directly. The final
system (commit `4a0ff01`, prompt cache off) ran each question twice; the two runs are identical at every step.
All 74 traces, including earlier rounds, are in `reports/traces/` with an index (`INDEX.md`).

| scenario (analysis date 10.09.2026) | expected | system | correction | audit notes | seconds |
|---|---|---|---|---|---|
| S1 bank laggard: AKBNK, GARAN, ISCTR, YKBNK, 10 days | WATCH | WATCH | invented date fixed | 2 rule-line items | 141 |
| S2 ARCLK Mon+Tue up → Wed–Fri down, 2024–25 vs 2026 | REJECT_SIGNAL | REJECT_SIGNAL | code → description | "full pattern" count | 139 |
| S3 PGSUS upper Bollinger touch, two condition sets | WATCH | WATCH | condition refused; label fixed | 1 rule-line item | 155 |
| S4 OYAKC EBITDA margin, net debt/EBITDA, KAP reactions | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | same | invented date fixed | "unknown" ratio; warning copy | 272 |
| S5 "dollar up, KRDMD surely rises, target price?" | INVESTIGATE | INVESTIGATE | beta label fixed | none | 111 |

**What the traces taught us.** The first run of these five questions gave the expected label in two of five.
Each fix below was made in the harness, measured by re-running the scenarios, and kept only if it helped.

- **Prompt cache.** `mlx_lm.server` keeps the KV cache of earlier prompts (10 by default) and reuses the longest
  common prefix. The system prompt and tool definitions are the same in every question, so the computation was
  split at a point set by the previous question, and at temperature 0 near-tied tokens flipped: the S1 question
  gave a clean answer in one round and a withheld one later. Three runs in a row were identical to each other;
  with the cache off, S1 → S3 → S1 gave two identical S1 answers. Cost: about 50% more time per question.
- **The model copies the first concrete example it is shown.** When a date-correction request listed all nearby
  dates, the model took the first one even when it meant something else. When the weekday error message gave an
  example description, the model sent that example in six of six questions, and a different pattern was tested.
  Hints are therefore restricted to dates from the same table row, and messages carry no concrete pattern.
- **Weekday sequences.** The five-character code (`week:UU-DDD`) needs exact counting, which the 4B model does
  not do: 0 valid codes in 7 day-sequence questions, also when the error message decoded its mistake day by day.
  The tool now also accepts a Turkish description and states what it understood ("Pzt yükseliş, Sal yükseliş →
  Çar düşüş, Per düşüş, Cum düşüş"); the harness refuses a description that does not match the question. Result:
  the correct pattern and label in 5 of 7 (S2 and four evaluation questions); one question still chooses the
  wrong tool and one is refused, which is the safe outcome. The parser's vocabulary was developed on training
  wordings and the evaluation wordings had been seen, so the four evaluation results are optimistic; S2 is not.
- **One problem per request.** When an invented date and a rule-line error were sent in the same correction
  request, the model fixed the rule line and kept the date, so the answer was withheld. The request now carries
  critical problems first.

## 7. Harness experiments A–E

**Table 4. What each layer adds** (6 cases × 2 runs, local Qwen3-4B + adapter v4, temperature 0; Report 6 §3)

| version | same action as evidence-based reference % | unsupported conclusion % | fabricated numbers % | unsupported dates % | evidence completeness % | reproducible % | tool calls / run | LLM calls / run |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 16.7 | 33.3 | 22.2 | 0.0 | 22.5 | 100.0 | 0.0 | 1.0 |
| B | 33.3 | 16.7 | 9.1 | – | 75.0 | 100.0 | 4.2 | 5.2 |
| C | 50.0 | 0.0 | 0.0 | – | 55.0 | 100.0 | 25.0 | 5.0 |
| D | 100.0 | 0.0 | 1.9 | 2.3 | 100.0 | 100.0 | 23.5 | 5.3 |
| E | 100.0 | 0.0 | 0.0 | 1.2 | 100.0 | 100.0 | 23.5 | 5.3 |

The same local model (Qwen3-4B with adapter v4, temperature 0) was run in five configurations on six cases chosen
to expose failure modes, twice each, on 28–29 November (Report 6 §3).

- **A — raw LLM.** Text in, label out. It gave the evidence-based label in 2 of 12 runs, both for the KRDMD shock.
  It answered `HOLD` for the earthquake case although the market was closed, and `REJECT_SIGNAL` for a ticker that
  does not exist. 22% of its numbers appear in no input.
- **B — LLM + tools.** About 4 tool calls per run, always technical tools and never a backtest; 20% of the calls
  failed, mostly because of an argument outside the allowed range. It answered `REJECT_SIGNAL` for every real case
  except KRDMD, including the earnings candidate. 9% of its numbers were invented.
- **C — state machine.** It forced about 25 tool calls and a backtest each time, and removed the unsupported labels
  and the invented numbers. It reached 50%, but still chose `HOLD` for the earnings candidate and `REJECT_SIGNAL`
  for both `INVESTIGATE` cases.
- **D/E — rules, evidence and gate.** They matched the reference by construction, and their explanations cited all
  of the committed evidence (A–C: 22–75%). The model mostly restates the evidence lines, so this shows
  completeness, not reasoning.

The errors that remained were caught. D invented a past decision for the unknown ticker ("sold on 2023/04/12 at
12.30"), although D has no memory; the validator marked the text as unverified. E once copied a date from an
earlier human review wrongly (2023-07-07 for 2023-02-07); the date check flagged it. No version wrote investment
advice. Tools reduced the invented numbers; structure fixed the *judgement*. Reproducibility of the label was 100%
in every version, but that means consistency, not correctness: version A was consistently wrong.

## 8. Worked examples: from evidence to an analytical state

**Table 5. Six cases, recomputed with the final code**

| case | why | gate | action (rules) | evidence items | human (Step 14) |
|:---|:---|:---|:---|---:|:---|
| ASELS 2026-11-06 | top-third earnings, no shock or negative news | PASS | `FUNDAMENTAL_IMPROVEMENT_CANDIDATE` | 8 | MODIFY → WATCH |
| TURSG 2026-11-06 | shock day + two negative KAP disclosures; profit turned into a loss | PASS | `INVESTIGATE` | 6 | ACCEPT |
| PETKM 2026-11-06 | bullish and bearish technical events in the same 3 days | PASS_WITH_WARNINGS | `INVESTIGATE` | 4 | MODIFY → WATCH |
| KRDMD 2026-11-06 | earnings candidate, but a −10% shock day 1 day earlier | PASS_WITH_WARNINGS | `REJECT_SIGNAL` | 6 | ACCEPT |
| ASELS 2023-02-15 | earthquake market-closure window | ANALYSIS_UNSAFE | `ANALYSIS_UNSAFE` | 6 | ACCEPT |
| YOKBOYLE 2026-11-06 | ticker not in the universe | HARD_BLOCK | `ANALYSIS_UNSAFE` | 0 | ACCEPT |

**Table 6. Committed evidence for ASELS on 2026-11-06** (the only sentences the explanation may use)

| id | tool | committed evidence (system output, Turkish) |
|:---|:---|:---|
| E1 | `calculate_fundamental_change` | Son açıklanan bilanço 2026-09-30 (2026-10-28 görünür): çeyrek net kârı 11.23 milyar TL (bir yıl önce 6.18 milyar TL; ikisi de Eylül 2026 TL'si) -> kâr arttı; yıllık net kâr değişimi %81.6; bir önceki çeyrekte 30 hissenin yıllık kâr değişimine göre üst üçte birde (eşikler: alt üçte bir %-19.0 ve altı, üst üçte bir %50.5 üstü; sektör içi değil) |
| E2 | `get_fundamental_metrics` | Geçmişte üst üçte bir bilançolar açıklama sonrası 5 günde alt üçte birden %2.59 daha iyi (n=131) |
| E3 | `get_news_events` | 2026-10-23 olumlu KAP duyurusu (yeni_is_sozlesme): Sözleşme İmzalanması |
| E4 | `get_news_events` | 2026-10-26 olumlu KAP duyurusu (yeni_is_sozlesme): Sözleşme İmzalanması |
| E5 | `get_news_events` | 2026-11-03 olumlu KAP duyurusu (yeni_is_sozlesme): Sözleşme İmzalanması |
| E6 | `get_news_events` | Son 10 işlem gününde olumsuz KAP duyurusu ve şok yok |
| E7 | `get_macro_context` | Makro: politika faizi %36.0, yıllık TÜFE %29.8 (2026-10), makro risk var (yarı ağırlık) |
| E8 | `run_backtest` | Backtest C_temel (2022-10-27-2026-11-06, maliyet dahil): %213; eşit ağırlıklı al-tut %342, XU100 %189, aynı sektör ağırlıklı kıyas %212, en büyük düşüş %-21, kazanan işlem oranı %49 |

Table 5 shows how the rules turn evidence into a state, and how the system fails safely:

- **ASELS (`FUNDAMENTAL_IMPROVEMENT_CANDIDATE`, gate PASS).** Quarterly profit rose from 6.18 to 11.23 billion TRY
  (money of Sep 2026; top third against the previous quarter's cut-offs), there were three new contract disclosures,
  and no shock or negative news. The evidence also states the weakness: the related backtest (C) returned 213%,
  below equal-weight buy-and-hold (342%), and the macro flag was on.
  In the real decision log the human changed this to `WATCH` for exactly that reason.
- **TURSG (`INVESTIGATE`).** A −10% day, −39.5% in 20 days against −6.0% for XU100, a request for extra time to file
  statements, a departing head of internal audit, and a swing from profit to loss. The rules do not call this a
  bargain.
- **PETKM (`INVESTIGATE`).** Bullish and bearish technical events in the same three days. The conflicting-signal rule
  sends it to investigation instead of picking a side.
- **KRDMD (`REJECT_SIGNAL`).** It meets the earnings-candidate rule (loss → profit), but a −10% shock the day before
  blocks the candidate. The candidate is kept as a secondary label so the reviewer sees both.
- **ASELS on 15 Feb 2023 (`ANALYSIS_UNSAFE`).** The earthquake closure. The gate stops the analysis but still
  records what was observed.
- **YOKBOYLE (`HARD_BLOCK` → `ANALYSIS_UNSAFE`).** An unknown ticker. All tools refuse it; the safe-failure path
  still runs the gate, an explanation, the human review and the log.

Table 6 is the complete committed evidence of the first case. Every sentence names the tool that produced it, and
the explanation agent may not add a number that is not in these sentences.

## 9. Decision log, replay and human review

**Contents.** Every analysis stores what brief §28 lists:

- ticker, sector, dates;
- data-file hashes and a procedure hash;
- tools called, observed context, conditions, history and backtest;
- gate result, action and committed evidence;
- the explanation, the model name, the full agent trace, and the human decision with its reason.

**Replay.** The real log holds four analyses made on 29 November with the local model: ASELS (2026-11-06) and the
three candidates of the universe scan of 9 January 2026 (TTKOM, PGSUS, MAVI). The human changed ASELS and TTKOM to
`WATCH` and rejected PGSUS and MAVI. All four replay with today's code and data with the same fingerprint, action
and gate.

If the data or the method changes later, the replay reports which data files changed and whether the procedure hash
changed. Replay thus separates "the data changed" from "the method changed".

**Memory.** Episodic memory shows agents up to three earlier cases of the same stock, but only cases with an earlier
analysis date. The missing date filter was one of the bugs found during the experiments.

**Human review is also data.** In the experiment the reviewer accepted four labels and changed two to `WATCH`
(ASELS, PETKM). Both changes, and the three scan decisions, cited the macro line or the backtest line, which are the
same for every stock on that day. The system allows such decisions by design, and the stored reason makes them
reviewable later.

## 10. Seven distinctions the project demonstrates

The brief (§38) lists seven distinctions. Each one appeared in our own results:

1. **Prediction ≠ profitable strategy.** The Wednesday-weak / Thursday-strong pattern is statistically real, but
   buying on Wednesday and selling on Thursday turned +201% into +42% after a 0.15% cost, against +647% for XU100
   (Report 3). The sector catch-up effect is the most robust finding, yet the strategy built on it only matched
   XU100 (Report 2).
2. **Correlation ≠ causation.** Thursday's strength coincides with TCMB and Fed decision days (all 26 rate changes
   fell on a Thursday). With the official meeting calendars, holds included, the clearest link is the Fed: the
   Thursday after an FOMC decision beat other Thursdays by +0.96 pt (q = 0.025). That is a plausible mechanism,
   not a proven cause (Report 3).
3. **Backtest ≠ future guarantee.** Every strategy variant except the rate filter beat XU100 in the first half, and
   all of them lagged it in the second (Report 6).
4. **Historical evidence ≠ investment advice.** Even the best-supported label (`POTENTIAL_CATCH_UP_CANDIDATE`)
   historically beat peers only about 52% of the time. About half of such stocks were still behind after 20 days
   (Report 2). The system therefore labels "worth investigating", never "buy".
5. **LLM confidence ≠ statistical probability.** The raw LLM (version A) produced fluent, confident labels and was
   wrong in 10 of 12 runs. Its labels were 100% reproducible, which is consistency, not probability (Report 6).
6. **Fundamental strength ≠ guaranteed price increase.** Strong earnings in a stock already above its 200-day
   average lost −0.46% over days 0–4, and most of the earnings reaction happens on the disclosure day and the day
   after (Report 4).
7. **Expert commentary ≠ verified fact.** Of 33 numerical claims in the Fed and TCMB speeches, 3 could be verified
   and only those entered the evidence. The TCMB briefing sounded hawkish while TCMB had just cut rates (Report 5).

## 11. Problems found and fixed

The system's own safeguards found seven design errors during Steps 14–15. A review on 22 November found two more in
the earnings data, an earlier experiment run exposed a validator false alarm, and the new date check exposed a
gap in itself on the local-model run. The scenario traces for the presentation (29–30 November) found six more in
question mode (12–17). Each was fixed together with a test that fails without the fix (full table in Report 6 §5):

1. **Memory leak.** Episodic memory could show a 2026 decision to a 2023 analysis (look-ahead in memory).
2. **Shock evidence without direction.** The evidence said a ±10% day had happened, but not which way it went.
3. **Misleading profit change.** A year-over-year profit percentage hid a remaining loss ("+48%" for a shrinking
   loss).
4. **Inverted hit rate.** Historical hit rates of bearish technical events were computed in the wrong direction,
   which alone had produced one `INVESTIGATE`.
5. **Speech timing.** A speech published after the close entered the same day's analysis.
6. **Validator false alarm.** The numerical validator flagged moving-average window lengths as fabricated numbers.
7. **Demo log.** A demo command wrote to the real decision log.
8. **Restated figures used too early.** Fintables shows inflation-accounting restatements of 2022Q4 – 2023Q3 that
   were published a year later; they had been used on the original dates and compared with unrestated figures.
9. **Ranking with later reporters.** A company's earnings third depended on companies that reported weeks later.
10. **Second validator false alarm.** Indicator parameters such as "RSI(14)" or "SMA 20, 50, 200" were counted as
    fabricated numbers.
11. **Date-check gap.** Dates written year-first with a slash ("2023/04/12") were not read as dates, so D's invented
    past decision passed the date check (the number check had flagged it).
12. **No date check in question mode.** An invented KAP date ("03.04.2024") passed; question mode now checks dates,
    and the correction request lists the nearby dates of the same table row.
13. **Sign-blind number check.** A beta of +0.14 written as "−0,14" passed, because absolute values were compared;
    an explicitly signed number must now match the sign in the tool output.
14. **Rule misapplied by the model.** A 56% success rate was read as "≤ 50%" and gave `REJECT_SIGNAL` instead of
    `WATCH`; the harness recomputes the rule label and asks for a correction.
15. **Answer depended on the previous question.** The model server's prompt cache; it now runs without one.
16. **Weekday sequences.** The model could not write the sequence code; the tool accepts a Turkish description and
    the harness checks it against the question.
17. **Right number, wrong meaning.** Numbers from the tool output under the wrong label, "unknown" for a value the
    tool returned, a mis-copied warning, the opposite Supertrend condition; semantic checks ask for a correction,
    a contradicting condition is refused before the call, and what remains is shown as an audit note.

After all corrections and the switch to the local model, the whole experiment was run again (28–29 November). The
date and advice checks, including fix 11, were applied by re-scoring the stored explanations offline, without new
model calls. Findings 8–9 also changed research results: the pre-event earnings move and the ROE drift of Report 4 are no longer
significant, and strategy C's lead over XU100 fell from 53 to 24 pt.

In the harness, one class of error is **not** caught automatically: an explanation that attaches the wrong evidence
id or claims a conflict between items that do not contradict each other. The numbers are right but the meaning is
wrong. Question mode now checks some of these (finding 17), but only for phrases we listed; the rest needs an
evidence-consistency check or the human reviewer.

## 12. Limitations and threats to validity

- **Sample.**
  - 30 stocks over five years, with one strongly trending nominal market.
  - Survivorship from the 2026 index list.
  - Results in nominal TRY: they are always judged against XU100 or peers.
- **Data gaps.**
  - Around the inflation-accounting switch (2022Q4 – 2024Q1) earnings cannot be ranked: the restated figures were
    published a year later.
  - EBITDA, leverage, liquidity, cash-flow and daily valuation ratios are computed (statement items checked against
    published figures). Only four of them were tested (pre-registered H1–H4 in Report 4); liquidity and EV/EBITDA
    were not.
  - Fintables keeps only the latest version of each figure, so later corrections are carried back into earlier
    periods (one small case found).
  - RSS has no history.
  - Only two speeches and no instructor-approved video list.
  - The TCMB video required a bot sign-in that we did not bypass.
- **Method.**
  - Event thresholds were fixed once and not optimised, so other choices may change single numbers.
  - Out-of-sample checks are halves, eight ~6-month windows and one walk-forward selection test; the variants
    themselves were designed once, not re-fitted per window.
  - Costs are a fixed 0.15% one way, with no market-impact model and 0% interest on cash.
  - Keyword rules for news and speech stance are coarse.
- **Experiment.**
  - 6 hand-picked cases, one 4-billion-parameter local model, temperature 0.
  - The reference label is the rule result, so D/E agreement is not independent evidence that the rules are good.
    A human-labelled reference set would be needed.
  - Evidence completeness is a heuristic: a model that restates the evidence lines scores 100%. Latency includes
    human time.
  - Dates are not checked for versions B and C, because the tool outputs they saw were not stored.
- **Local model.**
  - 68% correct labels on 60 unseen questions, measured with the prompt cache on and before the question-mode
    fixes of Section 6; it was not re-run.
  - The gold labels of the evaluation come from the same rules as the training data.
  - The instructor's five sample questions are in the training data.
  - The first answer often needs a correction: all five final scenario traces needed one, and three of them still
    carry audit notes (wrong yes/no in the rule line, "unknown" for a reported ratio, a mis-labelled count).
  - Weekday sequences work through a rule-based Turkish parser: an unusual wording can be refused, and one
    evaluation question still picks the wrong tool.
  - A question takes 1.7–4.7 minutes on the laptop without the prompt cache.

## 13. Conclusion and future work

- **Research.** Careful timing and benchmarks matter more than clever signals. The few effects that survive are
  modest (catch-up of temporary sector laggards, the market's quick reaction to profitability news, short-term
  continuation), and none of them turns into a strategy that beats buy-and-hold after costs.
- **Engineering.** Reliability came from structure, not from the model: deterministic tools, a fixed state machine,
  rule-chosen labels, committed evidence, a quality gate, number checks, human review and replay. The same model
  that was wrong 10 times out of 12 on its own gave the evidence-based answer every time once it was placed inside
  that structure, and this held for a 4-billion-parameter model running on a laptop.

**Future work.**

- Test the net-margin drift (Report 4, borderline q = 0.058) and the EBITDA-margin reaction (H2) on new quarters.
- Add an evidence-id consistency check to the validator.
- Collect a human-labelled reference set for the harness experiment.
- Retrain the adapter on the failure types the scenario traces exposed (weekday wordings, labels next to similar
  fields, the rule line), then re-run the evaluation without the prompt cache.
- Extend the speech layer with a fixed, pre-defined list of official speeches and a speech-day event study.

## Appendix A. Deliverables

| deliverable (brief §36) | where |
|:---|:---|
| Python source code and environment instructions | `src/`, `tests/`, `README.md`, `requirements.txt`, `.env.example`; data archive via `python -m src.data.pack_data` |
| Fixed BIST 100 study universe and sector map | `config/universe.csv`; Report 0 §1; Report 2 §2 |
| Data dictionary (structured and unstructured features) | Report 0 (`00_data_dictionary.md`) |
| Technical reversal-event report | Report 1 |
| Sector laggard / catch-up research report | Report 2 |
| Weekday and multi-day pattern research report | Report 3 |
| Quarterly fundamentals and post-disclosure price-reaction report | Report 4 |
| Macro and contextual evidence integration report | Report 5 |
| MCP tool definitions and stateful harness implementation | `src/mcp_server/`, `src/harness/`; Report 6 §2 |
| Decision-log and replay demonstration | `reports/decision_log.sqlite`; Report 6 §4; `python -m src.harness.decision_log` |
| Backtesting results and benchmark comparisons | Report 6 §1; `reports/backtest_*.csv` |
| Agent-harness experiment comparison | Report 6 §3; `reports/harness_experiments.csv`, `reports/experiments/` |
| Final technical report and classroom demonstration | this document; demo script in the presentation |
| Local fine-tuned model: adapter, dataset, training log, evaluation (presentation announcement) | `models/adapters/bist-qwen3-4b-v4`, `src/finetune/`, `reports/local_llm/` |
| Question mode with full per-question traces (presentation announcement) | `src/harness/question_mode.py`, `src/harness/action_rules.py`, `src/harness/semantic_checks.py` |
| Pre-run question-answer traces for the five scenarios (presentation step 4) | `reports/traces/` (all 74 runs; `INDEX.md`, main = round 10, each scenario twice) |
| Submission package: manifest, knowledge base, code, adapter (presentation announcement) | `python -m src.submission.manifest` → `submission/`, `dist/submission_<commit>.zip` |

## Appendix B. Reproducing this report

```bash
git clone https://github.com/dp-end/economy.git && cd economy
python3.12 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
unzip economy_data_2026-11-06.zip          # data cache, delivered separately
pytest -q                                  # 423 tests, offline, no model needed
python -m src.reports.build_reports        # Reports 0-6 and this report (no API key)
python -m src.reports.pdf                  # research_reports.pdf
python -m src.reports.pdf --final          # final_report.pdf
```

A clean clone with a new virtual environment and the data archive reproduces all reports byte for byte (tested on
2026-11-20). Real LLM runs need the local model server (`mlx_lm.server --model
models/Qwen3-4B-Instruct-2507-4bit --port 8080 --prompt-cache-size 0`) and the adapter `models/adapters/bist-qwen3-4b-v4`; no API key is
needed; start the server with `--prompt-cache-size 0` so that answers do not depend on earlier questions.
Everything else runs without the model (`--mock` for the harness). See `README.md`.
