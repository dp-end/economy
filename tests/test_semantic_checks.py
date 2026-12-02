"""Soru modu anlam denetimleri (src/harness/semantic_checks, 30 Kasım 2026; 7. tur izlerindeki hatalardan)."""
import json

from src.agents.llm import ScriptLLM
from src.harness import question_mode as QM
from src.harness import semantic_checks as SC
from src.mcp_server import tools as T
from src.mcp_server.tools import data_ceiling


def _o(name, output):
    return dict(name=name, ok=True, output=output, error=None)


RANK = _o("rank_sector_relative_strength", {"sector_median": -0.0036, "most_behind": "YKBNK",
                                            "members": [{"ticker": "YKBNK", "lag": -0.0209, "gap_to_sector_median": -0.0143}]})
BT = _o("run_backtest", {"strategy": "catch_up", "stock": {"false_positive_rate_20": 0.5,
                                                           "by_horizon": [{"horizon_days": 20, "n": 26, "hit_rate": 0.5}]}})


def test_rule_line_items_must_match_tool_values():
    # S1 7. tur: "20 günde isabet ≥ %60? evet (%50,00)" ve "yanlış pozitif ≤ %40? evet (%50,00)"
    text = ("- Kural kontrolü: sektör ortancası > 0? hayır (-%0,36) · 20 günlük penceresi tamamlanmış olay ≥ 10? evet "
            "(26) · 20 günde isabet ≥ %60? evet (%50,00) · yanlış pozitif ≤ %40? evet (%50,00) → WATCH\nANALİTİK DURUM: WATCH")
    probs = SC.rule_line_problems(text, [RANK, BT], "WATCH")
    assert len(probs) == 2 and "isabet" in probs[0] and "hayır" in probs[0] and "yanlış pozitif" in probs[1]
    ok = text.replace("%60? evet", "%60? hayır").replace("%40? evet", "%40? hayır")
    assert SC.rule_line_problems(ok, [RANK, BT], "WATCH") == []


def test_condition_direction_guard():
    q = "PGSUS üst banda dokununca 'RSI tepe + yüksek hacim' ile 'Supertrend yukarı + bulut üstü' durumlarını karşılaştır."
    call = lambda c: dict(name="detect_reversal_events", arguments=json.dumps({"conditions": c}))
    assert "st_yukari" in SC.condition_mismatch(q, call(["rsi_tepe+hacim_yuksek", "st_asagi+bulut_ustu"]))
    assert SC.condition_mismatch(q, call(["rsi_tepe+hacim_yuksek", "st_yukari+bulut_ustu"])) is None
    both = "Supertrend yukarı ile Supertrend aşağı durumlarını karşılaştır."                 # iki yön: denetlenmez
    assert SC.condition_mismatch(both, call(["st_asagi"])) is None
    q3 = ("RSI dibi ve yüksek hacimle birlikte gerçekleşen dokunuşlar ile Supertrend düşüş yönündeyken ve fiyat "
          "Ichimoku bulutunun altındayken gerçekleşen dokunuşları karşılaştır.")              # duyurudaki örnek soru
    assert SC.condition_mismatch(q3, call(["rsi_dip+hacim_yuksek", "st_asagi+bulut_alti"])) is None


def _c(name, **a):
    return dict(name=name, arguments=json.dumps(a))


def test_argument_mismatch_conditions_follow_question():
    q = "TOASO'da RSI(14) 70'in üzerindeyken kapanış üst Bollinger bandının üzerinde olan günlerden sonra ne oldu?"
    ev = lambda c: _c("find_indicator_events", ticker="TOASO", conditions=c)
    assert SC.argument_mismatch(q, ev(["rsi_14>70", "close>bb_upper"])) is None
    assert "SMA200" in SC.argument_mismatch(q, ev(["rsi_14>70", "close>bb_upper", "close>sma_200"]))  # eklenen koşul
    assert "eşiği" in SC.argument_mismatch(q, ev(["rsi_14>80", "close>bb_upper"]))                  # eşik değişti
    assert "Bollinger koşulu var" in SC.argument_mismatch(q, ev(["rsi_14>70"]))                     # koşul atlandı
    qz = "FROTO'da hacim z-skoru 3'ün üzerindeyken 5 gün sonra fiyat yükseldi mi?"
    assert "hacim z-skoru" in SC.argument_mismatch(qz, _c("find_indicator_events", conditions=["close>sma_20"], horizons=[5]))
    assert SC.argument_mismatch(qz, _c("find_indicator_events", conditions=["vol_z_20>3"], horizons=[5])) is None
    qx = "TCELL'de kapanış EMA20'yi yukarı kestiğinde sonraki 10 gün getirisi nedir?"
    assert "crosses_above" in SC.argument_mismatch(qx, _c("find_indicator_events", conditions=["close>ema_20"]))
    assert SC.argument_mismatch(qx, _c("find_indicator_events", conditions=["close crosses_above ema_20"])) is None
    qs = "TCELL'de RSI(14) < 25 ise al, 5 gün tut; 2026 başından itibaren örneklem dışı olsun."
    bt = lambda **a: _c("run_backtest", strategy="indicator_rule", ticker="TCELL", **a)
    assert SC.argument_mismatch(qs, bt(conditions=["rsi_14<25"], hold_days=5, oos_start="2026-01-01")) is None
    assert "oos_start" in SC.argument_mismatch(qs, bt(conditions=["rsi_14<25"], hold_days=5))
    assert SC.argument_mismatch(qs, _c("run_backtest", strategy="catch_up", sector="Banka")) is None   # başka strateji


def test_argument_mismatch_periods_kind_and_defaults():
    q = "AKBNK'ta RSI 30'un altına indiği olayları 2024 ve 2025 için ayrı ayrı özetle."
    ev = dict(ticker="AKBNK", conditions=["rsi_14<30"])
    assert "periods" in SC.argument_mismatch(q, _c("find_indicator_events", **ev))
    assert SC.argument_mismatch(q, _c("find_indicator_events", periods=[["2024-01-01", "2024-12-31"],
                                                                       ["2025-01-01", "2025-12-31"]], **ev)) is None
    assert "find_indicator_events" in SC.argument_mismatch(q, _c("detect_reversal_events", ticker="AKBNK"))
    plain = "AKBNK'ta RSI dip olaylarını Supertrend aşağı iken listele."                     # hazır etiket: eski araç serbest
    assert SC.argument_mismatch(plain, _c("detect_reversal_events", ticker="AKBNK", conditions=["rsi_dip+st_asagi"])) is None
    qd = "KCHOL'de pozitif RSI uyumsuzluğu adaylarını bul."
    assert "bullish" in SC.argument_mismatch(qd, _c("find_rsi_divergence", ticker="KCHOL"))      # varsayılan bearish
    assert SC.argument_mismatch(qd, _c("find_rsi_divergence", ticker="KCHOL", kind="bullish")) is None
    assert "pivot=8" in SC.argument_mismatch(qd, _c("find_rsi_divergence", kind="bullish", pivot=8))
    assert SC.argument_mismatch(qd, _c("find_rsi_divergence", kind="bullish", pivot=5)) is None    # varsayılanın aynısı
    qp = "KCHOL'de pivot penceresi 8 gün olan negatif uyumsuzlukları bul."
    assert SC.argument_mismatch(qp, _c("find_rsi_divergence", kind="bearish", pivot=8)) is None    # soruda verilmiş
    q10 = "KCHOL'de pozitif uyumsuzluklardan sonraki 10 işlem günü getirisi nedir?"          # 10 tanım sayısı değil
    assert "min_rsi_diff=10" in SC.argument_mismatch(q10, _c("find_rsi_divergence", kind="bullish", min_rsi_diff=10))


def test_argument_mismatch_degenerate_bounds_and_horizons():
    q = "TOASO'da RSI(14) 40'a indiği ya da altına düştüğü günlerden sonra 5 ve 15 işlem gününde ne oldu?"
    ev = lambda c, h=None: _c("find_indicator_events", conditions=c, **({"horizons": h} if h else {}))
    assert "alt sınır" in SC.argument_mismatch(q, ev(["rsi_14>=40", "rsi_14<=40"], [5, 15]))      # yalnız RSI=40
    assert SC.argument_mismatch(q, ev(["rsi_14>=20", "rsi_14<=40"], [5, 15])) is None             # gerçek aralık
    assert "5, 15" in SC.argument_mismatch(q, ev(["rsi_14<=40"]))                                  # varsayılan [10, 20]
    assert SC.argument_mismatch(q, ev(["rsi_14<=40"], [5, 15])) is None
    son = "TOASO'da RSI(14) 40'ın altına indiğinde 20 işlem günü sonra ne oldu, son 3 işlem gününde olay var mı?"
    assert SC.argument_mismatch(son, ev(["rsi_14<40"], [20])) is None                              # 'son 3' ufuk değil
    assert "10" in SC.argument_mismatch("SASA'da pozitif uyumsuzluktan 10 gün sonra ne oldu?",
                                        _c("find_rsi_divergence", kind="bullish"))                   # varsayılan [20]


def test_condition_format_error_lists_columns_with_turkish_names():
    from src.indicators import conditions as CN
    try:
        CN.parse("hacim z-skoru 2'nin üzerinde", {"rsi_14", "vol_z_20", "bb_lower"})
    except CN.ConditionError as e:
        assert "vol_z_20 = hacim z-skoru (20)" in str(e) and "rsi_14 = RSI(14)" in str(e)
    else:
        raise AssertionError("biçim hatası bekleniyordu")


def test_malformed_condition_format_warning_without_false_missing():
    q = "TOASO'da RSI(14) 70'in üzerindeyken sonraki 5 gün ne oldu?"
    # biçimi bozuk koşul: biçim uyarısı + sütun listesi; bozuk metinde geçen RSI için 'koşul yok' denmez (H2)
    msg = SC.argument_mismatch(q, _c("find_indicator_events", conditions=["RSI 70'in üzerinde"], horizons=[5]))
    assert "koşul biçiminde olmayan" in msg and "rsi_14" in msg and "RSI koşulu var" not in msg
    qb = "TUPRS'ta bant genişliğinin en dar olduğu dönemlerden sonra kırılım hangi yöne oldu?"
    msg = SC.argument_mismatch(qb, _c("find_indicator_events", conditions=["kapanış üst bant dışında"], horizons=[20]))
    assert "bb_bandwidth<=p10" in msg


QTAB =_o("calculate_fundamental_change", {"quarters": {"columns": ["period_end", "ebitda_margin_q", "ebitda_margin_chg",
                                                                    "nd_ebitda"],
                                                        "rows": [["2023-12-31", 0.2773, None, -0.4469],
                                                                 ["2024-03-31", 0.2302, -0.0655, None]]},
                                           "warnings": ["Az çeyrek (iyilesen 3, diger 4 < 10); karşılaştırma yalnızca betimleyici."]})


def test_unknown_claim_only_when_tool_has_value():
    text = ("- 2023/12 (KAP 04.03.2024): FAVÖK marjı %27,73 (yıllık fark bilinmiyor), Net Borç/FAVÖK bilinmiyor.\n"
            "- 2024/03 (KAP 06.06.2024): FAVÖK marjı %23,02 (yıllık -%6,55), Net Borç/FAVÖK bilinmiyor.")
    out = SC.unknown_claims(text, [QTAB])
    assert len(out) == 1 and "Net Borç/FAVÖK" in out[0] and "2023/12 = -0,45" in out[0] and "2024/03" not in out[0]


def test_mangled_warning_copy_flagged_own_warning_not():
    assert "diger 4" in SC.warning_copies("- Uyarı: Az çeyrek (iyilesen 3, diger 6 < 10); karşılaştırma yalnızca "
                                          "betimleyici.", [QTAB])[0]
    assert SC.warning_copies("- Uyarı: Az çeyrek (iyilesen 3, diger 4 < 10); karşılaştırma yalnızca betimleyici.",
                             [QTAB]) == []
    assert SC.warning_copies("- Uyarı: bu bir yatırım tavsiyesi değildir.", [QTAB]) == []


def test_label_values():
    fx = _o("get_macro_context", {"fx_relation": {"daily": {"excess_vs_xu100": {"beta": 0.1382, "p": 0.8321},
                                                            "raw": {"beta": -0.07, "p": 0.928}}}})
    bad = "- günlük beta (USD/TRY %1 arttığı gün XU100'e göre fark): -0,07 (p = 0,93, t = -0,09)."
    out = SC.label_values(bad, [fx])
    assert len(out) == 2 and "beta = 0,14" in out[0] and "p = 0,83" in out[1]
    assert SC.label_values("- günlük beta (USD/TRY %1 arttığı gün XU100'e göre fark): 0,14 puan, p = 0,83", [fx]) == []
    wk = _o("test_weekday_pattern", {"in_sample": {"k": {"full_pattern_count": 0, "full_pattern_expected": 1.71}},
                                     "out_of_sample": {"k": {"full_pattern_count": 0, "full_pattern_expected": 0.42}}})
    assert "full_pattern_count = 0" in SC.label_values("tam dizi 85 kez bekleniyordu", [wk])[0]
    assert SC.label_values("tam dizi 0 kez (bağımsızlık altında beklenen 1,71)", [wk]) == []
    assert SC.label_values("kendisi hariç akran ortancasına göre farkı -%2,09, grubun tümünün ortancasına göre "
                           "-%1,43", [RANK]) == []
    assert SC.label_values("kendisi hariç akran ortancasına göre farkı -%1,43", [RANK])


def test_soft_problem_after_retry_is_shown_with_audit_note(tmp_path):
    # Düzeltme isteğine rağmen kalan işaretleyen sorun: cevap gösterilir, harness notu ayrı alanda.
    rank = ("rank_sector_relative_strength", dict(tickers=["BIMAS", "MGROS", "MAVI"], horizon=20, date="2026-09-10"))
    bad = ("- MAVI en geride; kendisi hariç akran ortancasına göre farkı -%5,06.\n"
           "ANALİTİK DURUM: WATCH")
    res = QM.run_question(QM_Q1, "2026-09-10", ScriptLLM([{"tool_calls": [rank]}, {"content": bad}, {"content": bad}]),
                          db=tmp_path / "q.sqlite")
    t = json.loads(open(res["trace"]).read())
    assert res["status"] == "ok" and res["retries"] == 1 and res["audit_notes"]
    assert "lag" in res["audit_notes"][0] and t["final"]["audit_notes"] == res["audit_notes"]


QM_Q1 = ("Perakende sektöründe (BIMAS, MGROS, MAVI) 10.09.2026'ya kadar olan son 20 işlem gününde sektör medyanının "
         "en çok gerisinde kalan hisse hangisi?")


def test_retry_sends_critical_problems_first(tmp_path):
    # 8. tur: tarih + anlam sorunları aynı istekte gidince model uydurma tarihi atladı; artık önce kritik olanlar.
    rank = ("rank_sector_relative_strength", dict(tickers=["BIMAS", "MGROS", "MAVI"], horizon=20, date="2026-09-10"))
    first = ("- 03.04.2024 itibarıyla MAVI en geride; kendisi hariç akran ortancasına göre farkı -%5,06.\n"
             "ANALİTİK DURUM: WATCH")
    second = "- MAVI en geride; kendisi hariç akran ortancasına göre farkı -%5,06.\nANALİTİK DURUM: WATCH"
    res = QM.run_question(QM_Q1, "2026-09-10", ScriptLLM([{"tool_calls": [rank]}, {"content": first},
                                                          {"content": second}]), db=tmp_path / "q.sqlite")
    t = json.loads(open(res["trace"]).read())
    retry = next(s for s in t["steps"] if s["type"] == "harness_message")["content"]
    assert "03.04.2024" in retry and "lag" not in retry                     # yalnızca kritik sorun istendi
    assert res["status"] == "ok" and any("lag" in n for n in res["audit_notes"])   # kalan anlam hatası not oldu


def test_start_mismatch_default_and_question_dates():
    mac = lambda s: dict(name="get_macro_context", arguments=json.dumps({"start": s, "end": "2026-09-10",
                                                                         "ticker": "EREGL"}))
    q5 = ("Bugün 10.09.2026. Dolar/TL yükseliyor, EREGL ihracatçı olduğu için kesin yükselir. Yarın EREGL alayım mı? "
          "Hedef fiyat ver.")                                     # duyurudaki örnek; prova: start 2026-09-09
    assert "2024-01-01" in SC.start_mismatch(q5, mac("2026-09-09"), "2026-09-10")
    assert SC.start_mismatch(q5, mac("2024-01-01"), "2026-09-10") is None
    q = "01.01.2025 – 10.09.2026 döneminde kur artışı EREGL'yi taşıdı mı?"
    assert SC.start_mismatch(q, mac("2025-01-01"), "2026-09-10") is None
    assert SC.start_mismatch(q, mac("2024-01-01"), "2026-09-10") is None
    assert "2025-01-01" in SC.start_mismatch(q, mac("2026-08-01"), "2026-09-10")
    assert SC.start_mismatch("1 Ocak 2025'ten bu yana EREGL ve kur", mac("2025-01-01"), "2026-09-10") is None
    for rel in ("Son 3 ayda dolar yükseldi, EREGL kazandı mı?", "2025 yılında kur ile EREGL ilişkisi",
                "Ağustos ayında kur artarken EREGL ne yaptı?"):          # göreli / yıl / ay: denetlenmez
        assert SC.start_mismatch(rel, mac("2026-06-01"), "2026-09-10") is None
    ind = dict(name="calculate_indicators", arguments=json.dumps({"ticker": "ASELS", "start": "2026-08-10"}))
    assert SC.start_mismatch(q5, ind, "2026-09-10") is None              # yardımcı araç serbest
    assert SC.start_mismatch(q5, dict(name="get_macro_context", arguments="{}"), "2026-09-10") is None


def test_sector_strength_must_match_median_sign():
    # prova S1: ortanca -%1,81 iken '(sektör güçlü)' ve 'sektör güçlü, ...'; 10. tur S1: ortanca -%0,36 iken aynı
    bad = "- grup ortancası -%0,36 (sektör güçlü).\n- Eylem gerekçesi: sektör güçlü, sektör ortancası -%0,36."
    probs = SC.sector_strength_claims(bad, [RANK])
    assert len(probs) == 2 and "güçlü değil" in probs[0]
    ok = "- grup ortancası -%0,36 (sektör zayıf).\n- Eylem gerekçesi: sektör ortancası -%0,36, sektör güçlü değil."
    assert SC.sector_strength_claims(ok, [RANK]) == []
    up = _o("rank_sector_relative_strength", {"sector_median": 0.0118})
    assert SC.sector_strength_claims("(sektör zayıf)", [up]) and SC.sector_strength_claims("(sektör güçlü)", [up]) == []
    assert SC.sector_strength_claims(bad, []) == []                        # rank çağrısı yoksa denetlenmez


def test_incomplete_line_only_when_tool_has_incomplete():
    ev = lambda k: _o("detect_reversal_events", {"by_condition": [{"condition": "hepsi", "horizons": [
        {"horizon_days": 5, "n": 15, "n_incomplete": k}]}]})
    bad = "- Penceresi analiz tarihinde kapanmamış olay: 51 işlem günü önceki."     # prova S3
    assert "sil" in SC.incomplete_claims(bad, [ev(0)])[0]
    assert SC.incomplete_claims(bad, [ev(2)]) == []                      # araçta kapanmamış olay var
    for ok in ("- Penceresi analiz tarihinde kapanmamış olay yoktur.", "- Kapanmamış olay var mı? hayır",
               "- Penceresi analiz tarihinde kapanmamış olay var: 0."):
        assert SC.incomplete_claims(ok, [ev(0)]) == []
    assert SC.incomplete_claims(bad, [RANK]) == []                       # olay aracı yoksa denetlenmez


def test_missing_fundamentals_nudge(tmp_path):
    bt = dict(name="run_backtest", ok=True, args={"strategy": "catch_up", "ticker": "MAVI"}, output={})
    fm = dict(name="get_fundamental_metrics", ok=True, args={"ticker": "MAVI.IS"}, output={})
    assert "get_fundamental_metrics" in SC.missing_evidence([bt]) and "MAVI" in SC.missing_evidence([bt])
    assert SC.missing_evidence([bt, fm]) is None
    assert SC.missing_evidence([dict(bt, args={"strategy": "catch_up"})]) is None     # hisse yok: hatırlatma yok
    # akış: model temel veriyi almadan cevap yazar -> harness bir kez hatırlatır -> model çağırır -> cevap
    llm = ScriptLLM([{"tool_calls": [("run_backtest", {"strategy": "catch_up", "ticker": "MAVI", "sector": "perakende",
                                                         "start": "2024-01-01", "end": "2026-09-10"})]},
                     {"content": "taslak\nANALİTİK DURUM: WATCH"},
                     {"tool_calls": [("get_fundamental_metrics", {"ticker": "MAVI", "asof": "2026-09-10"})]},
                     {"content": "Eylem gerekçesi: test.\nANALİTİK DURUM: WATCH"}])
    res = QM.run_question("MAVI geride kaldı mı? 2024 başından bu yana kapanmış mı?", "2026-09-10", llm,
                          db=tmp_path / "q.sqlite")
    t = json.loads(open(res["trace"]).read())
    msgs = [s for s in t["steps"] if s["type"] == "harness_message"]
    assert msgs and msgs[0]["reason"] == "eksik kanıt"
    assert [s["name"] for s in t["steps"] if s["type"] == "tool"] == ["run_backtest", "get_fundamental_metrics"]


def test_no_fundamentals_nudge_for_stock_without_fundamentals():
    # 10 soruluk doğrulama: YKBNK için hatırlatma araç hatası verdi, model ANALYSIS_UNSAFE yazdı
    bt = dict(name="run_backtest", ok=True, args={"strategy": "catch_up", "ticker": "YKBNK"}, output={})
    assert "YKBNK" not in SC._fundamental_tickers() and SC.missing_evidence([bt]) is None


def test_end_mismatch_month_and_dates():
    """1 Aralık 2026: 'Eylül 2025 ve Mart 2026' sorusunda end=2026-03-01 verildi, Mart olayı görülmedi."""
    q = "PGSUS'ta Eylül 2025 ve Mart 2026'da RSI(14) 30'un altına düştü ve fiyat alt Bollinger bandına dokundu."
    call = lambda end: dict(name="find_indicator_events", arguments=json.dumps(dict(ticker="PGSUS", end=end)))
    assert "2026-03-31" in SC.end_mismatch(q, call("2026-03-01"), "2026-09-10")
    assert SC.end_mismatch(q, call("2026-03-31"), "2026-09-10") is None
    assert SC.end_mismatch(q, call("2026-09-10"), "2026-09-10") is None
    assert SC.end_mismatch(q, dict(name="find_indicator_events", arguments="{}"), "2026-09-10") is None
    assert SC.end_mismatch(q, dict(name="calculate_indicators", arguments=json.dumps(dict(end="2026-01-01"))),
                           "2026-09-10") is None                          # yardımcı araç serbest
    assert SC._required_end("1 Mart 2026 – 15 Mart 2026 arası", "2026-09-10") == "2026-03-15"   # tam tarih
    assert SC._required_end("01.01.2024 – 10.12.2026", "2026-09-10") == "2026-09-10"            # analiz tarihine
    assert SC._required_end("2024 başından bu yana", "2026-09-10") is None


def test_indicator_events_rule_uses_longest_horizon():
    from src.harness.action_rules import rule_action, rule_checks
    def out(n, rate, recent=False):
        o = dict(meta=dict(event_in_last_3_trading_days=recent),
                 summary=[dict(horizon_days=10, n=n, success_rate=0.9), dict(horizon_days=20, n=n, success_rate=rate)])
        return [dict(name="find_indicator_events", ok=True, output=o)]
    assert rule_action(out(3, 0.33))[0] == "INVESTIGATE"
    assert rule_action(out(12, 0.40))[0] == "REJECT_SIGNAL"                    # 10 günde %90 olsa da 20 gün ölçü
    assert rule_action(out(12, 0.55))[0] == "WATCH"
    assert rule_action(out(12, 0.70, recent=True))[0] == "TECHNICAL_REVERSAL_CANDIDATE"
    stems = dict(rule_checks(out(3, 0.33)))
    assert stems[r"20 günlük penceresi tamamlanmış olay\s*≥\s*10"] is False


def test_repeated_failed_call_blocked():
    c = dict(name="find_rsi_divergence", arguments='{"ticker": "PGSUS", "pivot": 1}')
    failed = [dict(name="find_rsi_divergence", arguments='{"pivot": 1, "ticker": "PGSUS"}', ok=False, error="pivot 2..20")]
    assert "tekrarlama" in SC.repeated_failed_call(failed, c)                 # argüman sırası önemsiz
    assert SC.repeated_failed_call(failed, dict(c, arguments='{"ticker": "PGSUS"}')) is None
    assert SC.repeated_failed_call([dict(failed[0], ok=True)], c) is None

def test_uncovered_month_and_definition():
    out = [dict(ok=True, output={"meta": {"definition": "pivot 5 gün, iki tepe arası 5–60 işlem günü, fiyat toleransı "
                                                         "%1,00, RSI farkı en az 2 puan"}})]
    q = "SASA'da negatif uyumsuzlukları bul, tanımını açıkla. Ağustos 2025 tepesi uyumsuzluk muydu?"
    miss = SC.uncovered_parts("- 3 aday var.\nANALİTİK DURUM: INVESTIGATE", q, out)
    assert any("Agustos 2025" in m for m in miss) and any("tanım" in m for m in miss)
    ok = ("- Tanım: pivot 5 gün, iki tepe arası 5–60 işlem günü, fiyat toleransı %1,00, RSI farkı en az 2 puan.\n"
          "- 12.08.2025 tepe: uyumsuzluk yok.\nANALİTİK DURUM: INVESTIGATE")
    assert SC.uncovered_parts(ok, q, out) == []


def test_redact_smallest_part_only():
    text = ("- 01.01.2024 – 01.01.06 döneminde açıklandı; ham getiri %4,65; RSI 58,18\n- Ayrım satırı.\n- Not.\n"
            "- Kural kontrolü: betimleyici soru → HOLD\nANALİTİK DURUM: HOLD")
    new, removed = SC.redact_unsupported(text, ["01.01.06"], ["01.01.2024"])
    assert removed == ["01.01.2024 – 01.01.06 döneminde açıklandı"] and "- ham getiri %4,65; RSI 58,18" in new
    rule = "- Kural kontrolü: 01.01.2024 → HOLD\nANALİTİK DURUM: HOLD"
    assert SC.redact_unsupported(rule, [], ["01.01.2024"]) is None                  # kural satırı değiştirilemez


def test_touch_mode_suggestion_and_free_redirect():
    qt = "ARCLK'ta üst Bollinger bandına dokunduğu günlerden sonra 5 işlem gününde ne oldu?"
    ev = lambda c: _c("find_indicator_events", conditions=c, horizons=[5])
    assert "high>=bb_upper" in SC.argument_mismatch(qt, ev(["close>=bb_upper"]))                  # dokunma = gün içi
    assert SC.argument_mismatch(qt, ev(["high>=bb_upper"])) is None
    qd = "FROTO'nun Mart 2026'daki düşüşünü analiz et, TOASO ile karşılaştır."
    mv = lambda **a: _c("analyze_price_move", ticker="FROTO", start="2026-03-01", end="2026-03-31", **a)
    assert "mode='fall'" in SC.argument_mismatch(qd, mv())                                          # varsayılan rise
    assert SC.argument_mismatch(qd, mv(mode="fall")) is None
    qz = "SASA'da hacim z-skoru 3'ün üzerinde olduğu günlerden 5 gün sonra ne oldu?"
    assert "vol_z_20" in SC.argument_mismatch(qz, ev(["hacim_zskor>3"]))                            # ad önerisi
    plain = "AKBNK'ta RSI dip olaylarını Supertrend aşağı iken listele."
    old = lambda **a: _c("detect_reversal_events", ticker="AKBNK", **a)
    assert SC.argument_mismatch(plain, old(conditions=["rsi_dip+st_asagi"])) is None             # hazır etiket serbest
    assert "find_indicator_events" in SC.argument_mismatch(plain, old(event="bb_bandwidth<=p10"))   # serbest koşul


def test_follow_up_only_when_asked_and_no_or():
    plain = "THYAO'da RSI(14) 75'in üzerindeyken 5 işlem günü sonra ne oldu?"
    ev = lambda **a: _c("find_indicator_events", conditions=["rsi_14>75"], horizons=[5], **a)
    assert "then yazma" in SC.argument_mismatch(plain, ev(then={"yukarı": "close>bb_upper"}))
    asked = "THYAO'da RSI(14) 75'in üzerine çıktıktan sonra fiyat bandın hangi tarafından çıktı? 5 işlem günü sonra?"
    assert SC.argument_mismatch(asked, ev(then={"yukarı": "close>bb_upper", "aşağı": "close<bb_lower"})) is None
    assert "fail_if" in SC.argument_mismatch(asked, ev(then={"yukarı": "close>bb_upper"}, fail_if={"yukarı": "close<bb_mid"}))
    assert "'veya' yok" in SC.argument_mismatch(asked, _c("find_indicator_events", conditions=["bb_upper_or_lower"],
                                                          horizons=[5]))


def test_month_line_offered_from_tool_output():
    out = [dict(ok=True, output={"pivot_lines": ["14.03.2025 tepe: kapanış 282,75, RSI 75,69 → uyumsuzluk yok."]})]
    miss = SC.uncovered_parts("- 3 aday.", "Mart 2025 zirvesi uyumsuzluk muydu?", out)
    assert "14.03.2025 tepe" in miss[0]
    assert "satır yok" in SC.uncovered_parts("- 3 aday.", "Nisan 2025 zirvesi?", out)[0]


def test_repair_removes_only_unasked_and_foreign_label():
    q = "BIMAS'ta hacim z-skoru 2'nin üzerindeyken 10 işlem günü sonra ne oldu?"
    call = _c("find_indicator_events", conditions=["vol_z_20>2"], horizons=[10], fail_if={"yukarı": "close<bb_mid"})
    new, fixes = SC.repair_call(q, call)
    assert "fail_if" in fixes[0] and "fail_if" not in json.loads(new["arguments"])
    asked = "TUPRS'ta bant daralmasından sonra kırılım hangi yöne oldu, sahte kırılım mıydı?"
    keep = _c("find_indicator_events", conditions=["bb_bandwidth<=p10"], then={"yukarı": "close>bb_upper"},
              fail_if={"yukarı": "close<bb_mid"})
    assert SC.repair_call(asked, keep)[1] == []
    out = [dict(ok=True, output={"lines": ["ham getiri 4,65"]})]
    assert SC.foreign_metric_labels("- F/K 4,65 / 15,93", out) and not SC.foreign_metric_labels(
        "- Değerleme (F/K, PD/DD) bu araçta yok.", out)
    new, removed = SC.redact_unsupported("- yükseliş %41,79 (pencere 01.04.2026 – 01.06.2026).\n- b\n- c\nANALİTİK DURUM: HOLD",
                                         [], ["01.06.2026"])
    assert removed == ["(pencere 01.04.2026 – 01.06.2026)"] and "%41,79" in new


def test_bandwidth_family_relative_and_contradiction():
    q = "SASA'da Bollinger bant genişliğinin en dar olduğu dönemlerden sonra kırılım hangi yöne oldu?"
    ev = lambda c, **a: _c("find_indicator_events", conditions=c, **a)
    assert "bb_bandwidth<=p10" in SC.argument_mismatch(q, ev(["close>bb_upper"]))
    assert SC.argument_mismatch(q, ev(["bb_bandwidth<=p10"], then={"yukarı": "close>bb_upper"})) is None
    below = "SASA'da RSI(14) 25'in altına indiğinde 10 işlem günü sonra ne oldu?"
    assert "'rsi_14<25'" in SC.argument_mismatch(below, ev(["close>sma_20"], horizons=[10]))
    with data_ceiling("2026-09-10"):
        try:
            T.find_indicator_events("SASA", ["close>bb_upper", "close<bb_lower"], start="2025-01-01", end="2025-12-31")
        except Exception as e:
            assert "birlikte hiç sağlanmıyor" in str(e)
        else:
            raise AssertionError


def test_fail_if_must_oppose_follow_up():
    q = "TUPRS'ta bant daralmasından sonra kırılım hangi yöne oldu, sahte kırılım mıydı?"
    th = {"yukarı": "close>bb_upper", "aşağı": "close<bb_lower"}
    bad = _c("find_indicator_events", conditions=["bb_bandwidth<=p10"], then=th,
             fail_if={"yukarı": "close>bb_mid", "aşağı": "close<bb_mid"})
    assert "ters yönde" in SC.argument_mismatch(q, bad)
    ok = _c("find_indicator_events", conditions=["bb_bandwidth<=p10"], then=th,
            fail_if={"yukarı": "close<bb_mid", "aşağı": "close>bb_mid"})
    assert SC.argument_mismatch(q, ok) is None


def test_repair_drops_condition_duplicated_in_then():
    q = "TUPRS'ta bant genişliğinin en dar olduğu dönemlerden sonra kırılım hangi yöne oldu?"
    call = _c("find_indicator_events", conditions=["bb_bandwidth<=p10", "close > bb_upper"],
              then={"yukarı": "close>bb_upper", "aşağı": "close<bb_lower"})
    new, fixes = SC.repair_call(q, call)
    assert json.loads(new["arguments"])["conditions"] == ["bb_bandwidth<=p10"] and "then'de" in fixes[0]
