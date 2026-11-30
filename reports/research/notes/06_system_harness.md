# Interpretation notes for Report 6 (edited by hand; the build script inserts each block by its key)

<!-- summary -->
**Short answer.**

- **Backtests.** No rule-based strategy variant beat a simple equal-weight buy-and-hold of the 30 stocks after
  costs. The best variant (C, fundamental filter) beat XU100 over the full period (+24 pt), but every variant lagged
  XU100 in the second half. The macro and news layers (D, E) lowered returns. The backtest engine passes its own
  look-ahead self-test.
- **Harness.** 15 deterministic MCP tools sit under a fixed 17-state machine with per-state tool permissions,
  a rule-based action, a quality gate, human review and a SQLite decision log.
- **Experiments.** All five versions use the same local model (Qwen3-4B-Instruct, 4-bit, with our fine-tuned
  adapter v4, temperature 0). The version comparison shows what each layer adds:
  - **Tools alone** (B) raise agreement with the evidence-based reference from 17% to 33% and cut invented numbers
    from 22% to 9%, but leave unsupported labels.
  - **The state machine** (C) removes the unsupported labels and the invented numbers, forces backtests and
    reaches 50%.
  - **The evidence bundle and gate** (D, E) give the reference action with explanations that cover all committed
    evidence.
- **Numbers and dates.** The raw model (A) invented 22% of its numbers. With all layers, two problems remain and
  both are caught: D invented a past decision for the unknown ticker (flagged as unverified), and E once copied a
  date wrongly from an earlier human review (caught by the date check). No version wrote investment advice.
- **Replay.** The real decision log holds four analyses made on 29 November with the local model. Replaying them
  with today's code and data gives the same fingerprint, action and gate for all four.

<!-- backtest -->
**Reading Tables 1–4 and Figure 1.**

- **Strong first half, weak second half.**
  - First half (2022-10 – 2024-11, the inflation rally): every variant except the rate filter beat XU100 by
    27–58 pt (the rate filter: −22 pt), but none beat equal-weight buy-and-hold.
  - Second half: every variant earned only +2% to +14% while XU100 rose 33% and equal-weight 48%.
  - A trend-following, long-only rule set that worked in a strong nominal bull market did not survive the
    tight-money period. This is the most important out-of-sample result of the project.
- **Layers do not add return.** Fundamentals (C vs B) helped: +25 pt, with a higher Sharpe (1.44 vs 1.29) and a
  smaller drawdown (−21% vs −24%). Before the point-in-time fix of 22 November (findings 8 and 9) this gain looked
  twice as large (+53 pt): part of it came from earnings information that was not yet public. Macro (D) and news
  (E) cut returns by 37–50 pt. The rate filter cut 103 pt and did not improve the drawdown. The only material
  benefit of D/E is a slightly lower volatility (about 20% vs 21%; the rate filter 17%).
- **Costs matter.** With about 600–700 position entries, cumulative costs are 15–21% of capital. Doubling the cost
  to 0.30% one-way removes 28–54 pt.
- **The engine is honest.**
  - A deliberately impossible "buy today's winners" signal returns an absurd 5 × 10¹¹ % when the one-day shift is
    removed. With the shift it returns +11%.
  - The shift is what prevents look-ahead, and a test (`tests/test_strategies.py`) enforces it.
  - Without costs, the shifted signal earns +1,075%. Yesterday's winners kept winning the next day, the same
    short-term continuation found in Report 3, but the daily turnover makes it worthless after costs.
- **Picking stocks inside sectors adds little (Table 3b).**
  - Against the sector-neutral benchmark (same sector weights, all sector members in equal weight), most variants
    are within ±13 pt over four years.
  - The sector catch-up variant B is **24 pt behind** it. Its laggards did not beat their own sectors over the
    holding period; whatever B earned came from the sectors it was in, not from the laggard choice. This fits
    Report 2: the harness rule's +0.8 pt edge is a 10-day effect, smaller than one round trip of costs, and B
    holds a stock for about 11 days.
- **Trades: fewer than half win (Table 3b).**
  - 44–49% of closed trades are positive after costs and the median trade loses 0.1–1.2%; only 39–47% beat XU100
    over the same days. The total return comes from a minority of large winners and from being invested in a
    rising market.
  - In the second half the winning share falls to 39–43%.
  - C, D and its two variants share the same trades: the macro filter only halves position sizes, which a trade's
    return does not see.
- **Rolling windows (Table 3c).** Each variant beat XU100 in 3–4 of the eight ~6-month windows and equal-weight
  buy-and-hold in only 2. The gap to XU100 swings from about −40 to +23 pt between windows.
- **Walk-forward selection does not help (Tables 3d, 3e).**
  - Choosing, every six months, the variant with the best Sharpe over the past year earned +52% over the
    three-year out-of-sample period, the same as XU100 (+53%) and below always holding C (+63%) or equal-weight
    buy-and-hold (+88%).
  - The past year's winner was the best variant of the next window only once in six. In May 2024 the rule picked
    the rate-filter variant, the weakest over the full period.
  - Its advantage over XU100 is a smaller drawdown (−20% vs −29%), not a higher return.
- **Spec checklist (§18).**
  - Done: signal shifting, publication dates, buy-and-hold, XU100 and sector-neutral benchmarks, return / Sharpe /
    drawdown / win rate (days and trades) / benchmark difference, costs, signal counts (no variant had fewer than
    30 entries), in-sample/out-of-sample halves, rolling windows and a walk-forward selection test.
  - Not done: the optional ML layer (§19).

<!-- harness -->
**Design choices, and why.**

1. **Tools compute, agents interpret.** Everything numerical (prices, indicators, events, statements, backtests,
   the gate) is a deterministic MCP tool with point-in-time inputs. Agents read tool results; they never compute.
2. **Fixed workflow.** The state order is code, not an LLM decision. A state can call only its listed tools. A
   blocked request is counted, not executed. Quality checks, the risk gate, human review and logging are mandatory,
   even on the safe-failure path (unknown ticker, earthquake closure).
3. **Rules choose, the LLM explains.** The action comes from `evidence.decide` over the 8 allowed labels and the gate
   status. The Orchestrator may only explain the **committed evidence** (E1, E2, …): sentences generated by code
   from numbers.
   - Every number in every agent's text is checked against the tool outputs.
   - An unsupported number triggers one correction request.
   - What remains is logged.
4. **Humans decide.** Nothing is ever turned into an order. The reviewer's decision and mandatory reason are stored
   next to the AI result, never merged into it.
5. **Memory is dated.** Episodic memory shows an agent at most three earlier cases of the same stock, and only cases
   whose analysis date is earlier than the current one.

<!-- scan -->
- **The scan answers "none" when that is the answer.** On the last data day (6 Nov 2026), during the fund-crisis
  sell-off, no stock is a catch-up candidate. Five stocks lag a strong sector, and the table says which condition
  stops each of them. For ECILC and EKGYO the only obstacle is a latest statement in the bottom third.
- **On 9 Jan 2026 there are four candidates.** The three with the largest sector lag (TTKOM, PGSUS, MAVI) went
  through the full harness with the local model on 29 November 2026. The scan and the three analyses are
  in the real decision log (Table 12). `replay_scan` recomputed the same 30 rows and the same candidates, and each
  analysis replays with the same fingerprint (Table 13). The mock-model version of this scan stays in the demo log
  for the live demo.
- **The reviewer accepted none of the three.** TTKOM was changed to `WATCH`; PGSUS and MAVI were rejected. The
  reasons cite two items:
  - the historical edge of the rule is small: lagging stocks without a shock beat their peers over the next 10
    days in 51% of cases (n = 907, mean gap +0.59 pt; Report 2);
  - the sector strategy B lagged its benchmarks: 200% against 207% for XU100, 210% for the sector benchmark and
    354% for equal-weight buy-and-hold.

  For PGSUS the reviewer added that no earnings result supports the move; for MAVI, that its `resistance_break`
  event beat XU100 in only 49% of past cases.

  This matches Report 2: the catch-up state is a weak tendency, not a strong signal. The system labels the state;
  the human decides how much weight it deserves.
- **ARCLK on 9 Jan 2026** meets every catch-up condition but has bullish and bearish technical events in the same
  three days, so the rules say `INVESTIGATE`. The scan lists it as "secondary" with that reason instead of hiding it.
- **The scan adds no new decision rule.** Every row is exactly the rule layer's result for that stock and day (a
  test checks this), so the scan inherits the point-in-time guarantees and the evidence of Reports 1–5.

<!-- experiments -->
**When it ran.** The run took place on 28–29 November 2026 on a laptop, with the local model
`Qwen3-4B-Instruct-2507` (4-bit MLX weights) plus our fine-tuned adapter v4, at temperature 0, for every row. A–D
ran first (48 rows); E ran last, because its run 1 asks the human reviewer. The local model keeps no answer cache,
so run 2 asks the model again. Dates and advice phrases were checked afterwards on the stored explanations
(`--rescore-text`, no new model calls). This check found one gap in the date check, fixed as finding 11.

**What each layer added** (Tables 7–9b, Figure 2).

- **A — raw LLM.**
  - **Action:** correct in only 2 of 12 runs, both for the KRDMD shock rejection. It answered `REJECT_SIGNAL` for
    TURSG, PETKM and the unknown ticker, and `HOLD` for both ASELS cases.
  - **Context it missed:** `HOLD` for ASELS in February 2023, although the market was closed after the earthquake,
    and `REJECT_SIGNAL` for a ticker that does not exist. Both are *unsupported* labels (4 of 12 runs).
  - **Numbers:** 6 of 27 numbers (22%) appear in no input. For example, it gave ASELS a net profit of "1122
    million"; the statement shows 11.23 billion TL. Two more numbers were wrongly rounded.
- **B — LLM + tools (free use).**
  - **Tool use:** about 4 calls per run, always the same technical tools (price history, indicators, reversal
    events, support/resistance). It never asked for fundamentals, news, macro data or a backtest.
  - **Errors:** 20% of its tool calls failed (5 of 25 per run). In 4 of the 6 cases the model gave
    `find_support_resistance` a `tolerance` outside the allowed 0.001–0.1 range and then retried. The fifth error
    was the unknown ticker, where it is the *intended* behaviour.
  - **Action:** right in 4 of 12 runs (KRDMD and the unknown ticker). It answered `REJECT_SIGNAL` for every other
    case, including the ASELS earnings candidate and the 2023 earthquake window (unsupported, 2 of 12).
  - **Numbers:** 3 of 33 invented (9%) and 1 rounding error. Tools reduced invented numbers but did not fix the
    *judgement*.
- **C — state machine.**
  - **Tool use:** forced to visit every state, it made about 25 tool calls and ran a backtest every time.
  - **Action:** right in 6 of 12 runs (KRDMD and both unsafe cases), with no unsupported conclusions. But it chose
    `HOLD` for the ASELS earnings candidate and `REJECT_SIGNAL` for both `INVESTIGATE` cases.
  - **Errors:** 6.7% of its tool calls failed, all on the unknown ticker (intended).
  - **Numbers:** none invented. The PETKM explanation contained no numbers at all (evidence completeness 0).
- **D and E — evidence, gate, memory, human review.**
  - **Action:** 100% agreement with the reference. This is **by construction**: the reference is the rule result
    that D and E use. It shows the harness cannot drift from its rules, not that the rules are right (Reports 1–5
    discuss that).
  - **Explanations:** they cover all committed evidence (100%, against 22–75% for A–C). The fine-tuned model mostly
    restates each evidence line with its id. That makes the explanation complete and checkable, but it is a
    summary of the evidence, not an independent argument.
  - **Invented memory in D.** For the unknown ticker, D wrote in both runs "(Geçmiş karar) 2023/04/12. YOKBOYLE
    satıldı, fiyat 12,30" (a past decision: sold at 12.30), although D has no memory and the stock does not exist.
    The text also contains a broken token (`YOKือ`). The validator flagged the numbers and marked the text as
    unverified (Table 9); since finding 11 it flags the date too (Table 9b). E, which sees the real (empty)
    memory, wrote "geçmiş insan kararı: yok" (no past human decision).
  - **A copied date in E.** In E run 2, quoting the earlier review of ASELS 2023, the model wrote the shock day as
    2023-07-07 instead of 2023-02-07. The date check caught it (Table 9b).
  - **Advice:** no explanation in any version contains an investment-advice phrase.
- **Reproducibility** is 100% for the action in every version: at temperature 0 the same model chose the same
  action twice. The texts are not always identical. One number in A's ASELS text differs between the runs. E's
  run 2 for ASELS 2026 also saw the human review entered during run 1 for ASELS 2023, so its input was different.
  Same action is consistency, not correctness: A was consistently wrong.
- **Cost.** D needs about 5 LLM calls and 23 tool calls per analysis, about 3 minutes on the laptop. There are no
  network waits with a local model. For E run 1 the time also includes the human's reading and typing.
- **Human review (Table 10).** The reviewer accepted 4 cases, modified 2 and rejected none.
  - **Accepted:** TURSG `INVESTIGATE`, the KRDMD shock rejection and both unsafe cases.
  - **ASELS** `FUNDAMENTAL_IMPROVEMENT_CANDIDATE` → `WATCH`, citing the backtest lag behind buy-and-hold (E8) and
    the macro rate environment (E7). E8 also shows that strategy C beat XU100 (213% vs 189%) and matched the sector
    benchmark (212%); it lagged only equal-weight buy-and-hold (342%).
  - **PETKM** `INVESTIGATE` → `WATCH`, citing the coin-flip hit rates of the conflicting technical signals.
  - **The pattern:** both changes, and the three scan decisions (Section 2.5), point to the macro line or the
    backtest line. These are the same for every stock on that day, not stock-specific. The log makes this visible.
    It is also why the log must store the reviewer's reasoning, not only the final label: human judgement is
    fallible and must be reviewable.

<!-- replay -->
**What the real log contains** (Table 12). Four analyses made on 29 November 2026 with the local model:

- **ASELS, 2026-11-06** (single-stock run). The rules gave `FUNDAMENTAL_IMPROVEMENT_CANDIDATE`; the human changed it
  to `WATCH` (backtest lag behind buy-and-hold, macro rates).
- **Three from the scan of 9 January 2026** (TTKOM, PGSUS, MAVI). The rules gave `POTENTIAL_CATCH_UP_CANDIDATE`;
  the human changed TTKOM to `WATCH` and rejected PGSUS and MAVI (Section 2.5).

**What the replay shows (Table 13).** Replaying every record today gives the **same fingerprint, action and gate**
for all four, with no changed data file and an unchanged procedure. That is expected, because they were made with
today's code and data. If the data or the method changes later, the replay reports which data files changed and
whether the procedure changed. A replay separates "the data
changed" from "our method changed". That is the purpose of storing data hashes and a procedure hash with every
decision.

<!-- findings -->
The checks built into the system (point-in-time gate, replay, numerical validator, tests) and the experiments
found problems 1–7 during Steps 14–15. Problems 8–9 were found on 22 November, while checking the project brief's
fundamental-analysis requirements against the data, problem 10 during an earlier experiment run of 22–23 November,
and problem 11 on 29 November, when the new date check was applied to the local-model run. Problems 12–17 were
found on 29–30 November by the five scenario traces prepared for the presentation; they are in question mode (the
local model answering free questions with the MCP tools), and each was fixed in the harness and checked by re-running
the five scenarios (final report §6; `reports/traces/INDEX.md`). Each was fixed with a test that fails without the
fix:

| # | Problem | How it showed up | Fix | Effect on results |
|---|---|---|---|---|
| 1 | Episodic memory had no date filter | version E's 2023 case cited a decision made in 2026 | memory only shows cases with an earlier analysis date | ASELS 2023 E rows re-run |
| 2 | Shock evidence had no direction | explanations could not say whether a −10% or +10% day happened | evidence states day, signed move, 20-day stock vs XU100 | D/E re-run for 3 cases |
| 3 | YoY profit % hid sign changes | PETKM "+48%" read as growth although still a loss | `profit_direction` words + both amounts | wording only, not re-run |
| 4 | Technical hit rate ignored direction for bearish events | `kama_turn_down` shown as 49% instead of 51%; PETKM's INVESTIGATE came from the bug | direction-adjusted rate; new conflicting-signal rule | PETKM/KRDMD D/E re-run |
| 5 | A speech published after the close entered that day's analysis | found while writing the data dictionary | speeches selected by event day | none (no case affected) |
| 6 | Validator flagged window lengths ("20, 50 and 200-day") as fabricated | B's "9.4% hallucination" was 6 such numbers | window/horizon lengths excluded like dates | stored explanations re-scored offline: hallucination 0% for all versions |
| 7 | `--mock` demo wrote to the real decision log | found while writing the README | mock runs use the demo database | none |
| 8 | Fintables stores inflation-accounting restatements and re-expressed figures, not the figures published at the time | 2023Q1–Q2 median profit growth was +178% and +209% for the 24 restating companies against +58% and +105% for the other six: restated figures, published a year later, were compared with original ones | point-in-time fundamentals layer: a figure is used only after the version we hold was published, comparisons only within one unit, amounts in the report's money; checked against 20 published figures | 2023Q1–Q3 no longer ranked; with row 9: Report 4's pre-event result and ROE drift no longer significant, C backtest 241% → 213% |
| 9 | Earnings thirds used companies that reported later | an early reporter's third depended on results published weeks later, and on 11 companies that reported after the data end | thirds from the previous quarter's cut-offs, using only figures already published; same-quarter ranking kept as a robustness check (Report 4) | C/D/E backtests, Reports 2 and 4, experiment evidence (Section 3) |
| 10 | Validator flagged indicator parameters ("RSI(14)", "SMA 20, 50, 200") as fabricated | in an earlier experiment run, B's 6.7% hallucination was 2 such numbers | indicator parameters excluded like window lengths; a Turkish decimal such as "RSI (37,99)" is still checked | stored explanations re-scored offline: hallucination 0% for all versions |
| 11 | The date check did not read year-first dates with a slash or dot ("2023/04/12") | D's unknown-ticker explanation invented a past decision dated 2023/04/12; the number check flagged it, the date check did not | year-first dates with `/` or `.` read as dates (the same separator twice) | stored explanations re-scored offline: D's date error 0% → 2.3% |
| 12 | Question mode had no date check (only the harness had one) | S4 OYAKC: an invented KAP date "03.04.2024" passed | dates checked against the tool outputs; the correction request lists the nearby dates of the same table row ("04.03.2024 = event_day, row 2023-12-31") | S4 shown with the correct label |
| 13 | The number check compared absolute values | S5 KRDMD: beta +0.14 written as "−0,14" passed | an explicitly signed number ("−0,14", "−%1,58") must match the sign in the tool output; unsigned numbers unchanged | no false alarm on 655 training answers or 36 experiment texts |
| 14 | The model applied the label rule wrongly | S3 PGSUS: success 56% read as "≤ 50%", `REJECT_SIGNAL` instead of `WATCH` | the harness recomputes the rule label from the tool outputs (`action_rules.py`) and asks for a correction | agrees with the training labels in 508 of 508 conversations |
| 15 | The same question gave different answers | S1 gave a clean answer in one round and a withheld one later, at temperature 0 and seed 42 | `mlx_lm.server` reused the KV cache of the previous prompt; the server now runs with `--prompt-cache-size 0` | each scenario run twice is identical at every step; ~50% slower |
| 16 | The model could not write weekday-sequence codes | 0 valid codes in 7 day-sequence questions; a diagnostic error message did not help; an example in the message was copied verbatim | the tool also accepts a Turkish description and states what it understood; the harness refuses a description that does not match the question | correct pattern and label in 5 of 7 |
| 17 | Right number, wrong meaning | raw beta labelled as excess beta, "Net Borç/FAVÖK bilinmiyor" with values present, a warning copied with "6" for "4", wrong yes/no in the rule line, the opposite Supertrend condition | semantic checks (`semantic_checks.py`): correction request; a contradicting condition is refused before the call; what remains is shown as a harness audit note | no false alarm on 655 training answers |

**Not caught automatically.** Some explanations attach the wrong evidence id or claim a conflict that is not
there. In D, the ASELS explanation ends "(Geçmiş karar) yok (E8)", attaching E8 (the backtest) to the memory line.
The KRDMD explanation reports a "Kanıt çelişkisi" (conflict) between profit growth (E1) and the backtest drawdown
(E6), which do not contradict each other. The validator checks numbers, dates and advice phrases, not meaning.
Catching such errors needs a second check (evidence-id consistency) or the human reviewer.

<!-- limitations -->
- **Small experiment.** 6 cases × 2 runs with one model at temperature 0, a 4-billion-parameter local model
  fine-tuned on this project's own answer format. The cases were chosen to cover failure modes, not sampled
  randomly, so the percentages describe these cases, not general accuracy.
- **Circular reference.** The reference action is the rule result, so D/E agreement is guaranteed. A
  human-labelled reference set would measure whether the *rules* are good.
- **Heuristic completeness.** Evidence completeness counts an evidence id cited, a number from the evidence, or a
  topic keyword. A model that restates the evidence lines scores 100% without adding reasoning.
- **Partial date check.** Dates are checked for A, D and E. B and C are not checked, because the tool outputs they
  saw were not stored.
- **Backtest simplifications.** Halves instead of walk-forward, a fixed 0.15% cost instead of a slippage model, 0%
  interest on cash, weekly rebalancing only, no ML layer.
- **Short decision log.** It holds four real records, all made on one day. A longer history would make episodic
  memory meaningful.
- **Question-mode checks are phrase lists.** The semantic checks of finding 17 cover the phrases and fields we
  listed from the scenario traces; another mislabel can pass. The weekday parser of finding 16 is rule-based, and
  its vocabulary was developed on training wordings.

<!-- conclusion -->
The system does what the project brief asks of an analytical harness:

- calculations are deterministic and point-in-time;
- the workflow and tool use are constrained;
- every conclusion is tied to committed evidence;
- numbers in explanations are checked;
- unsafe cases fail safely;
- humans decide;
- everything can be replayed.

The experiments show that the safety comes from the **structure** (state machine, rules, evidence, gate), not from
the model. The same LLM went from 17% to 100% agreement with the evidence-based answer as layers were added. The
backtests show the other half of the lesson: a careful, honest process mostly reports that the tested strategies do
**not** beat buy-and-hold after costs. The harness is built to report exactly that kind of result.
