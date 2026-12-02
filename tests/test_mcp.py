import asyncio
import json
import re

import pandas as pd
from mcp import Client

from src.data.prices import get_index_history, get_stock_history
from src.harness.evidence import run_analysis
from src.mcp_server.client_demo import DEMO_CALLS
from src.mcp_server.server import build_server
from src.mcp_server import tools as T
from src.mcp_server.tools import CEILING_ENV, data_ceiling

SPEC_TOOLS = {"get_stock_history", "get_index_history", "calculate_indicators", "detect_reversal_events",
              "find_support_resistance", "rank_sector_relative_strength", "test_weekday_pattern",
              "get_fundamental_metrics", "calculate_fundamental_change", "get_macro_context", "get_news_events",
              "get_speech_features", "run_backtest", "check_data_quality", "build_evidence_bundle"}
EXTRA_TOOLS = {"find_indicator_events", "find_rsi_divergence",      # 1 Aralık 2026: hocanın haftalık soruları
               "analyze_price_move"}                              # 2 Aralık 2026: pencere hareketi + akran/endeks


def run(coro):
    return asyncio.run(coro)


async def _session(fn):
    async with Client(build_server()) as c:
        return await fn(c)


def call(name, args):
    async def go(c):
        r = await c.call_tool(name, args)
        text = "".join(getattr(x, "text", "") for x in r.content)
        return r.is_error, text
    return run(_session(go))


def test_lists_the_15_spec_tools_plus_extra():
    tools = run(_session(lambda c: c.list_tools())).tools
    assert {t.name for t in tools} == SPEC_TOOLS | EXTRA_TOOLS
    assert all(t.description for t in tools)


def test_every_tool_callable_and_json():
    async def go(c):
        out = {}
        for name, args in DEMO_CALLS.items():
            r = await c.call_tool(name, args)
            out[name] = (r.is_error, "".join(getattr(x, "text", "") for x in r.content))
        return out
    for name, (err, text) in run(_session(go)).items():
        assert not err, (name, text[:200])
        json.loads(text)


def test_invalid_input_returns_error_not_crash():
    for name, args, word in [("get_stock_history", dict(ticker="YOKBOYLE"), "bilinmeyen hisse"),
                             ("run_backtest", dict(strategy="AL_SAT"), "bilinmeyen strateji"),
                             ("get_fundamental_metrics", dict(ticker="ASELS", asof="2030-01-01"), "gelecek verisi yok"),
                             ("get_stock_history", dict(ticker="ASELS", start="dün"), "tarih değil")]:
        err, text = call(name, args)
        assert err and word in text, (name, text)


def test_tool_outputs_match_module_functions():
    err, text = call("get_stock_history", dict(ticker="ASELS", start="2026-11-02", end="2026-11-06"))
    rows = json.loads(text)["rows"]
    direct = get_stock_history("ASELS").loc["2026-11-02":"2026-11-06", "Close"]
    assert [r["Close"] for r in rows] == direct.tolist()
    err, text = call("build_evidence_bundle", dict(ticker="TURSG", asof="2026-11-06"))
    b, r = json.loads(text), run_analysis("TURSG", "2026-11-06")
    assert b["action"] == r["action"] and b["gate"]["status"] == r["gate"]["status"]
    assert [e["text"] for e in b["committed"]] == [e["text"] for e in r["committed"]]


def test_tools_do_not_leak_future():
    err, text = call("detect_reversal_events", dict(ticker="PETKM", start="2026-10-01", end="2026-10-30"))
    ev = pd.DataFrame(json.loads(text)["events"])
    assert (pd.to_datetime(ev["date"]) <= "2026-10-30").all()
    late = ev[pd.to_datetime(ev["date"]) > pd.Timestamp("2026-10-23")]          # 5 günlük pencere 30 Ekim'i geçer
    assert late["exc_5"].isna().all()
    err, text = call("get_fundamental_metrics", dict(ticker="ASELS", asof="2026-10-27"))
    out = json.loads(text)
    assert out["period_end"].startswith("2026-06-30")                            # 2026/9 henüz açıklanmadı
    assert out["unit_flow"] == "TL@2026-06" and out["unit_stock"] == "TL@2026-06"  # o gün görünen son raporun parası
    assert out["valuation"]["date"][:10] <= "2026-10-27" and out["valuation"]["pe"] > 0  # o günün değerlemesi
    err, text = call("get_news_events", dict(ticker="TURSG", start="2026-10-01", asof="2026-10-20"))
    assert all(e["event_day"][:10] <= "2026-10-20" for e in json.loads(text)["events"])


def test_reversal_event_set_filter():
    """Adım 3: harness 'harness' kümesini ister; varsayılan tüm 22 türü ve olay anındaki durumları döndürür."""
    from src.events.technical_events import HARNESS_EVENTS
    args = dict(ticker="ASELS", start="2025-01-01", end="2026-06-30")
    _, all_txt = call("detect_reversal_events", args)
    _, h_txt = call("detect_reversal_events", dict(args, event_set="harness"))
    a, h = json.loads(all_txt), json.loads(h_txt)
    assert {e["event"] for e in h["events"]} <= set(HARNESS_EVENTS) and h["n_events"] < a["n_events"]
    assert "rsi_state" in a["events"][0] and "k1_confirmed" in a["events"][0]
    err, _ = call("detect_reversal_events", dict(args, event_set="hepsi"))
    assert err


# ---------- tarih tavanı: yerel model soruları "analiz tarihi 10.09.2026" der, sonrası hiç görünmemeli ----------
CEIL, LATER = "2026-09-10", "2026-11-06"
CEILING_CALLS = {        # her araç: (varsayılanlarla, tavandan sonrasını isteyerek)
    "get_stock_history": [dict(ticker="ASELS", start="2026-08-01"), dict(ticker="ASELS", start="2026-08-01", end=LATER)],
    "get_index_history": [dict(start="2026-08-01"), dict(start="2026-08-01", end=LATER)],
    "calculate_indicators": [dict(ticker="ASELS", start="2026-08-01"),
                             dict(ticker="ASELS", start="2026-08-01", end=LATER)],
    "detect_reversal_events": [dict(ticker="ASELS", start="2026-06-01"),
                               dict(ticker="ASELS", start="2026-06-01", end=LATER)],
    "find_support_resistance": [dict(ticker="ASELS"), dict(ticker="ASELS", date=LATER)],
    "rank_sector_relative_strength": [dict(sector="Retail & Consumer", horizon=20),
                                      dict(sector="Retail & Consumer", horizon=20, date=LATER)],
    "test_weekday_pattern": [dict(ticker="THYAO", start="2026-01-01"), dict(ticker="THYAO", start="2026-01-01", end=LATER)],
    "get_fundamental_metrics": [dict(ticker="TUPRS"), dict(ticker="TUPRS", asof=LATER)],
    "calculate_fundamental_change": [dict(ticker="TUPRS", periods=4), dict(ticker="TUPRS", periods=4, asof=LATER)],
    "get_macro_context": [dict(start="2026-08-01"), dict(start="2026-08-01", end=LATER)],
    "get_news_events": [dict(ticker="EREGL", start="2026-08-01"),
                        dict(ticker="EREGL", start="2026-08-01", end=LATER, asof=LATER)],
    "get_speech_features": [dict()],                          # kaynak kimliğiyle istek ayrı testte
    "run_backtest": [dict(strategy="B_sektor", start="2026-01-01"),
                     dict(strategy="B_sektor", start="2026-01-01", end=LATER)],
    "check_data_quality": [dict(ticker="EREGL"), dict(ticker="EREGL", asof=LATER)],
    "build_evidence_bundle": [dict(ticker="EREGL"), dict(ticker="EREGL", asof=LATER)],
}


def test_ceiling_covers_every_tool_and_hides_later_dates():
    assert set(CEILING_CALLS) == SPEC_TOOLS               # yeni araç eklenirse bu teste de girmek zorunda

    async def go(c):
        out = {}
        for name, arglist in CEILING_CALLS.items():
            for i, args in enumerate(arglist):
                r = await c.call_tool(name, args)
                out[name, i] = (r.is_error, "".join(getattr(x, "text", "") for x in r.content))
        return out
    with data_ceiling(CEIL):
        res = run(_session(go))
    for (name, i), (err, text) in res.items():
        assert not err, (name, text[:200])
        out = json.loads(text)
        assert out["data_ceiling"] == CEIL, name
        assert max(re.findall(r"\d{4}-\d{2}-\d{2}", text)) <= CEIL, name      # tavandan sonraki hiçbir tarih yok
        assert bool(out["date_warnings"]) == (i == 1), (name, out["date_warnings"])  # kırpıldıysa söylendi


def test_ceiling_clamp_equals_explicit_end_and_masks_forward_returns():
    with data_ceiling(CEIL):
        _, clamped = call("get_stock_history", dict(ticker="ASELS", start="2026-08-01", end=LATER))
        err, text = call("get_stock_history", dict(ticker="ASELS", start="2026-10-01"))
        assert err and "analiz tarihinden" in text                             # tümüyle tavandan sonraki dönem
    _, explicit = call("get_stock_history", dict(ticker="ASELS", start="2026-08-01", end=CEIL))
    assert json.loads(clamped)["rows"] == json.loads(explicit)["rows"]
    # Tavana 10 işlem gününden yakın olayların 10 günlük penceresi henüz kapanmadı: tavan varken boş, yokken dolu
    days = get_index_history("XU100").index
    first = days[days.get_loc(pd.Timestamp(CEIL)) - 9]
    te = pd.read_parquet("reports/technical_events.parquet")
    ticker = te[te["date"].between(first, CEIL)]["ticker"].iloc[0]
    args = dict(ticker=ticker, start=str(first.date()))
    with data_ceiling(CEIL):
        _, a = call("detect_reversal_events", args)
    _, b = call("detect_reversal_events", args)
    ea = json.loads(a)["events"]
    eb = [e for e in json.loads(b)["events"] if e["date"] <= CEIL]
    assert ea and len(ea) == len(eb)
    assert all(e["exc_10"] is None for e in ea) and all(e["exc_10"] is not None for e in eb)


def test_ceiling_hides_later_speech_sources_and_log_records(tmp_path, monkeypatch):
    from src.harness import decision_log as DL
    db = tmp_path / "log.sqlite"                # gerçek günlükten bağımsız: iki kayıt geçici günlüğe yazılır
    late = DL.log_decision(run_analysis("ASELS", "2026-11-06"), db=db)
    early = DL.log_decision(run_analysis("TTKOM", "2026-01-09"), db=db)
    monkeypatch.setattr(T, "load_analysis", lambda aid: DL.load_analysis(aid, db=db))

    def ids(text):
        return [s["source_id"] for s in json.loads(text)["sources"]]
    with data_ceiling("2026-10-28"):            # Fed 28.10.2026 21:30 (kapanış sonrası); 29 Ekim tatil -> 30 Ekim
        _, text = call("get_speech_features", {})
        assert "fed_20261028" not in ids(text)
        err, text = call("get_speech_features", dict(source_id="fed_20261028"))
        assert err and "bilinmeyen" in text
    with data_ceiling("2026-10-30"):
        _, text = call("get_speech_features", {})
        assert ids(text) == ["fed_20261028"]                                    # TCMB 12.11.2026 henüz yok
    with data_ceiling(CEIL):
        err, text = call("build_evidence_bundle", dict(analysis_id=late))               # kayıt asof 2026-11-06
        assert err and "analiz tarihinden sonraki" in text
        err, text = call("build_evidence_bundle", dict(analysis_id=early))              # kayıt asof 2026-01-09
        assert not err and json.loads(text)["asof"].startswith("2026-01-09")


def test_ceiling_from_env_var_and_unchanged_without_ceiling(monkeypatch):
    monkeypatch.setenv(CEILING_ENV, CEIL)                  # ayrı süreçteki MCP sunucusu bu yolla ayarlanır
    out = json.loads(call("get_index_history", dict(start="2026-09-01"))[1])
    assert out["data_ceiling"] == CEIL and out["rows"][-1]["date"] == CEIL
    monkeypatch.delenv(CEILING_ENV)
    out = json.loads(call("get_index_history", dict(start="2026-09-01"))[1])
    assert "data_ceiling" not in out and out["rows"][-1]["date"] == LATER    # tavan yoksa eski davranış


# ---------------------------------------------------------------- 1 Aralık 2026: hocanın haftalık soruları
def test_indicator_events_match_teacher_questions():
    """Değerler bağımsız pandas hesabıyla (RSI(14), BB(20, 2)) karşılaştırıldı; tavan 10.09.2026."""
    from src.mcp_server.tools import data_ceiling, find_indicator_events as F
    with data_ceiling("2026-09-10"):
        q1 = F("KRDMD", ["rsi_14>80"], "2024-01-01", "2026-09-10", expect="down", horizons=[20])
        assert [e["date"] for e in q1["events"]] == ["2026-05-11"]
        e = q1["events"][0]
        assert e["run_end"] == "2026-05-12" and e["close"] > e["bb_upper"] and e["fwd_20_pct"] == -10.91 and e["success_20"]
        q2 = F("KRDMD", ["rsi_14<=30", "low<=bb_lower"], "2024-01-01", "2026-09-10", expect="up")
        assert [e["date"] for e in q2["events"]] == ["2024-04-02", "2024-08-06", "2025-10-14"]
        assert [e["fwd_20_pct"] for e in q2["events"]] == [29.57, -12.49, -1.73]
        q4 = F("PGSUS", ["rsi_14<=30", "low<=bb_lower"], "2025-09-01", "2026-03-31", expect="up", horizons=[20])
        ev = {e["date"]: e for e in q4["events"]}
        assert ev["2025-09-03"]["run_end"] == "2025-09-09" and ev["2025-09-03"]["success_20"] is False
        # Mart olayı: pencere end'i (31 Mart) aşar ama analiz tarihinden önce kapanır -> tamamlanmış
        assert ev["2026-03-09"]["complete_20"] and ev["2026-03-09"]["fwd_20_pct"] == 0.81
        late = F("PGSUS", ["rsi_14<=30"], "2026-08-01", "2026-09-10", horizons=[20])   # pencere tavanı aşıyor
        assert all(not e["complete_20"] and e["fwd_20_pct"] is None for e in late["events"])


def test_indicator_events_reject_bad_input():
    for args, word in [(dict(ticker="KRDMD", conditions=[]), "en az bir koşul"),
                       (dict(ticker="KRDMD", conditions=["rsi>70"]), "bilinmeyen ad"),
                       (dict(ticker="KRDMD", conditions=["rsi_14 above 70"]), "anlaşılamadı"),
                       (dict(ticker="KRDMD", conditions=["30<70"]), "en az bir taraf"),
                       (dict(ticker="KRDMD", conditions=["rsi_14<30"], expect="yukari"), "expect"),
                       (dict(ticker="KRDMD", conditions=["rsi_14<=30"], horizons=[90]), "horizons")]:
        err, text = call("find_indicator_events", args)
        assert err and word in text, (args, text)


def test_stock_history_summary_covers_whole_period():
    from src.mcp_server.tools import data_ceiling, get_stock_history as G
    with data_ceiling("2026-09-10"):
        o = G("PGSUS", "2024-01-01", "2026-09-10")
    s = o["summary"]
    assert o["n_rows"] == 260 and s["n_trading_days"] == 673                  # satırlar kesilir, özet kesilmez
    assert (s["total_return_pct"], s["max_drawdown_pct"]) == (11.91, -48.01)
    assert (s["mdd_peak_date"], s["mdd_trough_date"], s["mdd_recovered"]) == ("2025-03-14", "2026-08-31", False)


def test_indicator_events_lines_and_rule_line():
    from src.harness.question_mode import compact
    from src.mcp_server.tools import data_ceiling, find_indicator_events as F
    with data_ceiling("2026-09-10"):
        o = F("KRDMD", ["rsi_14>80"], "2024-01-01", "2026-09-10", expect="down", horizons=[20])
    line = o["lines"][0]
    assert line.startswith("11.05.2026 (2 işlem günü sürdü") and "kapanış 44,16 üst bandın dışında" in line
    assert "kapanış 39,34, -%10,91 → beklenen aşağı dönüş oldu (başarılı)" in line
    assert o["rule_line"].endswith("→ INVESTIGATE") and "olay ≥ 10? hayır (1)" in o["rule_line"]
    m = compact("find_indicator_events", o)
    assert "events" not in m and m["lines"] == o["lines"] and m["summary"] == o["summary"]


# ---------------------------------------------------------------- 1 Aralık 2026: hocanın 2. soru grubu
def test_indicator_events_periods_and_split_by():
    from src.mcp_server.tools import data_ceiling, find_indicator_events as F
    with data_ceiling("2026-09-10"):
        o = F("PGSUS", ["low<=bb_lower"], expect="up", horizons=[5, 10],
              periods=[["2024-01-01", "2025-03-31"], ["2025-09-01", "2026-09-10"]])
    a, b = o["period_summary"]
    assert (a["n_events"], b["n_events"]) == (7, 12)
    assert (a["horizons"][1]["success"], a["horizons"][1]["n"]) == (7, 7)
    assert (b["horizons"][1]["success"], b["horizons"][1]["n"], b["horizons"][0]["mean_pct"]) == (4, 11, 0.36)
    assert sum(x["n_events"] for x in o["split_summary"]) == 19 and "SMA200" in o["split_summary"][0]["group"]


def test_fundamental_change_momentum_context():
    from src.mcp_server.tools import calculate_fundamental_change as CF, data_ceiling
    with data_ceiling("2026-09-10"):
        o = CF("TUPRS", periods=1)
    m = o["quarters"][-1]["momentum"]
    assert round(m["rsi_before_event"], 2) == 58.18 and m["rsi_over_80_days_pre_20"] == 5
    assert m["rsi_over_80_first_post_20"] == "2026-08-19" and round(m["pre_20_ret_pct"], 2) == 17.32
    assert "%38,76" in o["last_quarter"]["line"] and "%34,81" in o["last_quarter"]["line"]


def test_indicator_rule_backtest_in_and_out_of_sample():
    from src.mcp_server.tools import data_ceiling, run_backtest as R
    with data_ceiling("2026-09-10"):
        o = R("indicator_rule", start="2024-01-01", end="2026-09-10", ticker="KRDMD",
              conditions=["close<bb_lower", "rsi_14<30"], hold_days=10, oos_start="2026-01-01")
    i, s = o["samples"]
    assert (i["n_trades"], i["wins"], i["total_net_pct"], i["buy_hold_pct"]) == (3, 2, 16.18, 0.24)
    assert (s["n_trades"], s["buy_hold_pct"]) == (0, 78.3)
    assert o["rule_line"].endswith("→ INVESTIGATE")
    err, text = call("run_backtest", dict(strategy="buy_hold_eq", oos_start="2026-01-01"))
    assert err and "indicator_rule" in text


def test_rsi_divergence_candidates_and_march_2025_peak():
    from src.mcp_server.tools import data_ceiling, find_rsi_divergence as D
    with data_ceiling("2026-09-10"):
        o = D("PGSUS", "2024-01-01", "2026-09-10")
    assert [e["pivot_date"] for e in o["events"]] == ["2024-02-29", "2024-05-22", "2025-07-21"]
    assert [e["fwd_20_pct"] for e in o["events"]] == [-1.92, 7.14, 3.16]
    march = next(l for l in o["pivot_lines"] if l.startswith("14.03.2025"))
    assert "uyumsuzluk yok" in march



def test_condition_language_crosses_and_undirected():
    """Kesişme koşulu bağımsız pandas hesabıyla; expect verilmeyince başarı tanımsız, eylem HOLD/INVESTIGATE."""
    import pandas as pd
    from src.indicators import conditions as CN
    from src.indicators.features import full_features
    from src.mcp_server.tools import data_ceiling, find_indicator_events as F
    with data_ceiling("2026-09-10"):
        o = F("KRDMD", ["rsi_14 crosses_above 30"], "2024-01-01", "2026-09-10")
    r = full_features("KRDMD").loc[:"2026-09-10", "rsi_14"]
    days = r.index[((r.shift(1) <= 30) & (r > 30))]
    days = [d for d in days if d >= pd.Timestamp("2024-01-01")]
    assert o["meta"]["n_condition_days"] == len(days)
    assert o["summary"][0]["success_rate"] is None and o["summary"][0]["up"] + o["summary"][0]["down"] == o["summary"][0]["n"]
    assert "yükseldi" in o["lines"][0] or "düştü" in o["lines"][0]
    assert CN.describe(CN.parse("close crosses_below sma_50", {"close", "sma_50"})) == "kapanış aşağı keser SMA50"


def test_percentile_threshold_and_follow_up_breakout():
    """Göreli eşik ('bb_bandwidth<=p10') + takip (then/fail_if): TUPRS bant daralmaları ve kırılımlar (hocanın 3.
    sorusu, 2 Aralık 2026; bağımsız pandas hesabıyla aynı kırılım günleri)."""
    with data_ceiling("2026-09-10"):
        o = T.find_indicator_events("TUPRS", ["bb_bandwidth<=p10"], start="2025-09-01", end="2026-09-10",
                                    horizons=[20], then={"yukarı": "close>bb_upper", "aşağı": "close<bb_lower"},
                                    fail_if={"yukarı": "close<bb_mid", "aşağı": "close>bb_mid"})
    assert "0,0936" in o["meta"]["percentile_thresholds"][0]
    got = [(e["then_label"], e["then_date"], e.get("failed")) for e in o["events"]["rows"]] if isinstance(
        o["events"], dict) else [(e["then_label"], e["then_date"], e.get("failed")) for e in o["events"]]
    assert ("yukarı", "2025-09-15", False) in got and ("aşağı", "2025-10-13", True) in got
    assert ("yukarı", "2026-04-14", True) in got
    assert any("bir kez sayıldı" in l for l in o["summary_lines"])          # 16.12.2025 iki olaya bağlı, tek sayılır
    assert o["summary"][0]["n"] == 5


def test_follow_up_errors_and_plain_query_unchanged():
    with data_ceiling("2026-09-10"):
        try:
            T.find_indicator_events("TUPRS", ["rsi_14<30"], fail_if={"x": "close>bb_mid"})
        except Exception as e:
            assert "then" in str(e)
        else:
            raise AssertionError
        o = T.find_indicator_events("KRDMD", ["rsi_14>80"], start="2024-01-01", end="2026-09-10", horizons=[20])
    assert "then" not in o["meta"] and o["summary"][0]["mean_pct"] == -10.91


def test_analyze_price_move_sector_vs_index():
    """KRDMD Nisan–Mayıs 2026 yükselişi (hocanın 4. sorusu): bağımsız hesap +%41,79 / 26 gün, EREGL +%42,13,
    XU100 +%13,24 -> sektörel."""
    with data_ceiling("2026-09-10"):
        o = T.analyze_price_move("KRDMD", "2026-04-01", "2026-05-31", peers=["EREGL"])
        d = T.analyze_price_move("KRDMD", "2026-04-01", "2026-05-31")                 # akran verilmezse aynı sektör
    m, c = o["move"], o["comparison"]
    assert (m["start_date"], m["end_date"], m["return_pct"], m["trading_days"]) == ("2026-04-02", "2026-05-12", 41.79, 26)
    assert (m["rsi_end"], m["days_rsi_over_80"], m["pctb_end"], m["vol_ratio_end"]) == (82.97, 2, 1.14, 1.97)
    assert (c["peer_returns_pct"]["EREGL"], c["xu100_pct"], c["abnormal_vs_sector_pts"]) == (42.13, 13.24, -0.33)
    assert c["verdict"].startswith("büyük ölçüde sektörel") and "EREGL" in d["meta"]["peers"]


def test_price_move_largest_fall_and_impossible_condition():
    """'fall' = penceredeki en büyük zirve→dip düşüşü (pencerenin en düşük günü başta olsa da); bağımsız hesap THYAO
    13.02 → 06.03.2026 -%20,42 / 15 gün, PGSUS -%18,75 -> sektörel. Yapısal imkânsız koşul hata verir."""
    with data_ceiling("2026-09-10"):
        o = T.analyze_price_move("THYAO", "2026-01-01", "2026-03-31", peers=["PGSUS"], mode="fall")
        try:
            T.find_indicator_events("ASELS", ["bb_lower > bb_mid"], start="2025-01-01", end="2025-12-31")
        except Exception as e:
            assert "hiç sağlanmıyor" in str(e)
        else:
            raise AssertionError
    m = o["move"]
    assert (m["start_date"], m["end_date"], m["return_pct"], m["trading_days"]) == ("2026-02-13", "2026-03-06", -20.42, 15)
    assert o["comparison"]["abnormal_vs_sector_pts"] == -1.66 and o["comparison"]["verdict"].startswith("büyük ölçüde sektörel")
