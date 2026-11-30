"""Soru modu anlam denetimleri (src/harness/semantic_checks, 30 Kasım 2026; 7. tur izlerindeki hatalardan)."""
import json

from src.agents.llm import ScriptLLM
from src.harness import question_mode as QM
from src.harness import semantic_checks as SC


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


QTAB = _o("calculate_fundamental_change", {"quarters": {"columns": ["period_end", "ebitda_margin_q", "ebitda_margin_chg",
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
