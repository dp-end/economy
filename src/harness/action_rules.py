"""Soru modu eylem kural denetimi (29 Kasım 2026, sunum adım 4 senaryo izleri sonrası).

Model kuralı metinde uygularken yanılabiliyor: PGSUS üst bant sorusunda (S3b) 5 günde başarı %56 iken "başarı ≤ %50?
evet" yazıp REJECT_SIGNAL seçti (kurala göre WATCH). Harness bu yüzden modelin gördüğü araç çıktılarından kurala göre
beklenen eylemi kendisi hesaplar; modelin eylemi farklıysa denetim düzeltme ister.

Kurallar sistem istemindeki (question_mode.system_prompt, madde 7) ve eğitim verisi şablonlarındaki
(src/finetune/templates.py ans_s1..ans_s5_fx) kuralların aynısıdır. Yalnızca senaryo imzası tek ve açık olduğunda
karar verilir; aksi hâlde None (denetim yok):
  S1  rank_sector_relative_strength + run_backtest(strategy='catch_up')
  S2  test_weekday_pattern (oos_start verilmiş; stability var)
  S3  detect_reversal_events (tek event; by_condition var)
  S6  find_indicator_events (summary var): teknik olay kuralı, ölçü en uzun ufuk (1 Aralık 2026, hocanın soruları)
  S4  calculate_fundamental_change (last_quarter var)
  S8  yalnızca betimleyici araçlar (get_stock_history, get_index_history, analyze_price_move,
      calculate_indicators) başarılıysa HOLD (2 Aralık 2026: hareket analizi sorusunda POTENTIAL_CATCH_UP_CANDIDATE)
  S5  get_macro_context (fx_relation var) ve model WATCH ya da INVESTIGATE seçtiyse (iddia sorusu; betimleyici
      makro sorusu HOLD olabilir, ona karışılmaz)
Model ANALYSIS_UNSAFE seçtiyse (ör. analiz tarihinden sonraya ait istek) denetlenmez.
"""
import json

DESCRIPTIVE_TOOLS = {"get_stock_history", "get_index_history", "analyze_price_move", "calculate_indicators"}
STABLE_COST = 0.30          # templates.STABLE_COST: gidiş-dönüş maliyet (%)
FUND_RECENT = 63            # templates.FUND_RECENT (işlem günü)


def _pct(x) -> str:
    return "bilinmiyor" if x is None else f"%{x * 100:.2f}".replace(".", ",")


def _ok_outputs(outputs: list) -> dict:
    """Araç adı -> başarılı son çıktı (modelin gördüğü, sözlük)."""
    got = {}
    for o in outputs:
        if not o.get("ok"):
            continue
        out = o.get("output")
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except ValueError:
                continue
        if isinstance(out, dict):
            got[o.get("name")] = out
    return got


def _s1(rank: dict, bt: dict):
    sm = rank.get("sector_median")
    st = bt.get("stock") or {}
    by = {x["horizon_days"]: x for x in st.get("by_horizon") or []}
    if sm is None or 20 not in by:
        return None
    n20, h20, fp = by[20].get("n") or 0, by[20].get("hit_rate"), st.get("false_positive_rate_20")
    if sm > 0 and n20 >= 10 and h20 is not None and h20 >= 0.60 and fp is not None and fp <= 0.40:
        return "POTENTIAL_CATCH_UP_CANDIDATE", "sektör ortancası > 0, en az 10 olay, isabet ≥ %60, yanlış pozitif ≤ %40"
    if n20 < 10:
        return "INVESTIGATE", f"20 günlük penceresi tamamlanmış olay {n20} < 10"
    why = []
    if not sm > 0:
        why.append(f"sektör ortancası {_pct(sm)} > 0 değil")
    if h20 is None or h20 < 0.60:
        why.append(f"20 günde isabet {_pct(h20)} < %60")
    if fp is None or fp > 0.40:
        why.append(f"yanlış pozitif {_pct(fp)} > %40")
    return "WATCH", "; ".join(why)


def _s2(o: dict):
    i_all, o_all, stab = o.get("in_sample") or {}, o.get("out_of_sample") or {}, o.get("stability") or {}
    if not stab:
        return None
    if str(o.get("pattern", "")).startswith("week:"):
        key = next(iter(stab))
        verdict, mac = stab[key].get("verdict"), (o_all.get(key) or {}).get("mean_after_cost")
        if verdict == "kararlı" and mac is not None and mac > 0:
            return "WATCH", "araç kararı kararlı ve örneklem dışı maliyet sonrası ortalama > 0"
        return "REJECT_SIGNAL", (f"araç kararı {verdict}" if verdict != "kararlı" else
                                 "örneklem dışı maliyet sonrası ortalama ≤ 0")
    good = [k for k in stab if stab[k].get("verdict") == "kararlı"
            and (o_all.get(k) or {}).get("mean") is not None and o_all[k]["mean"] > STABLE_COST]
    if good:
        return "WATCH", f"kararlı ve örneklem dışı ortalaması maliyeti aşan: {', '.join(good)}"
    return "REJECT_SIGNAL", "kararlı ve maliyeti (%0,30) aşan seçenek yok"


def _s3(o: dict):
    groups = {g.get("condition"): g for g in o.get("by_condition") or []}
    meta = o.get("meta") or {}
    if "hepsi" not in groups:
        return None
    h5 = {x["horizon_days"]: x for x in groups["hepsi"].get("horizons") or []}.get(5)
    if h5 is None:
        return None
    n, rate, recent = h5.get("n") or 0, h5.get("success_rate"), bool(meta.get("event_in_last_3_trading_days"))
    if n < 10:
        return "INVESTIGATE", f"5 günlük penceresi tamamlanmış olay {n} < 10"
    if rate is None:
        return None
    if rate <= 0.50:
        return "REJECT_SIGNAL", f"5 günde başarı {_pct(rate)} ≤ %50"
    if rate >= 0.60 and recent:
        return "TECHNICAL_REVERSAL_CANDIDATE", f"en az 10 olay, 5 günde başarı {_pct(rate)} ≥ %60, son 3 günde olay var"
    return "WATCH", (f"5 günde başarı {_pct(rate)} (%50'den büyük, %60'tan küçük)" if rate < 0.60 else
                     f"5 günde başarı {_pct(rate)} ≥ %60 ama son 3 işlem gününde olay yok")


def _ind_h(o: dict) -> dict:
    """find_indicator_events: en uzun ufkun özeti (kullanıcı kararı 1 Aralık 2026: teknik olay kuralı, ölçü sorudaki
    en uzun ufuk; ör. 'sonraki 20 işlem günü' -> 20 günde başarı)."""
    hs = [x for x in o.get("summary") or [] if x.get("horizon_days")]
    return max(hs, key=lambda x: x["horizon_days"]) if hs else {}


def _s6(o: dict):
    h = _ind_h(o)
    if not h:
        return None
    H, n, rate = h["horizon_days"], h.get("n") or 0, h.get("success_rate")
    recent = bool((o.get("meta") or {}).get("event_in_last_3_trading_days"))
    if n < 10:
        return "INVESTIGATE", f"{H} günlük penceresi tamamlanmış olay {n} < 10"
    if rate is None:                     # beklenen yön (expect) verilmedi: başarı tanımsız, betimleyici soru
        return "HOLD", "beklenen yön verilmedi; olaylar yalnızca betimlendi"
    if rate <= 0.50:
        return "REJECT_SIGNAL", f"{H} günde başarı {_pct(rate)} ≤ %50"
    if rate >= 0.60 and recent:
        return "TECHNICAL_REVERSAL_CANDIDATE", f"en az 10 olay, {H} günde başarı {_pct(rate)} ≥ %60, son 3 günde olay var"
    return "WATCH", (f"{H} günde başarı {_pct(rate)} (%50'den büyük, %60'tan küçük)" if rate < 0.60 else
                     f"{H} günde başarı {_pct(rate)} ≥ %60 ama son 3 işlem gününde olay yok")


def rule_line_s6(o: dict):
    """find_indicator_events için hazır kural satırı (araç çıktısına girer; model kopyalar). _s6 ve _c6 ile aynı
    eşikler ve aynı madde kökleri; yeni sayı yok, yalnızca summary/meta değerleri."""
    h = _ind_h(o)
    if not h:
        return None
    H, n, rate = h["horizon_days"], h.get("n") or 0, h.get("success_rate")
    recent = bool((o.get("meta") or {}).get("event_in_last_3_trading_days"))
    yn = lambda b: "evet" if b else "hayır"
    items = [f"{H} günlük penceresi tamamlanmış olay ≥ 10? {yn(n >= 10)} ({n})"]
    if rate is not None:
        items += [f"{H} günde başarı ≥ %60? {yn(rate >= 0.60)} ({_pct(rate)})", f"başarı ≤ %50? {yn(rate <= 0.50)}"]
    items.append(f"son 3 işlem gününde olay? {yn(recent)}")
    act = _s6(o)
    return None if act is None else "Kural kontrolü: " + " · ".join(items) + f" → {act[0]}"


MIN_TRADES = 10            # kural testi: bundan az işlemle 'doğrulandı' denmez (teknik olay eşiğiyle aynı)


def _s7(o: dict):
    """run_backtest(strategy='indicator_rule') (1 Aralık 2026, hocanın 7. sorusu). Takvim deseni kuralının benzeri:
    her dönemde en az 10 işlem yoksa INVESTIGATE; örneklem dışında (yoksa tüm dönemde) maliyet sonrası toplam ≤ 0 ya
    da kazanma oranı ≤ %50 ise REJECT_SIGNAL; aksi WATCH."""
    sm = o.get("samples") or []
    if not sm:
        return None
    few = [f"{x['sample']} {x['n_trades']}" for x in sm if (x.get("n_trades") or 0) < MIN_TRADES]
    if few:
        return "INVESTIGATE", f"işlem sayısı < 10 ({', '.join(few)}); kural doğrulanamaz"
    t = sm[-1]
    if t["total_net_pct"] <= 0 or (t.get("win_rate") or 0) <= 0.50:
        return "REJECT_SIGNAL", f"{t['sample']}: maliyet sonrası toplam ≤ 0 ya da kazanma oranı ≤ %50"
    return "WATCH", f"{t['sample']}: maliyet sonrası toplam > 0 ve kazanma oranı > %50"


def rule_line_s7(o: dict):
    act = _s7(o)
    if act is None:
        return None
    yn = lambda b: "evet" if b else "hayır"
    items = [f"{x['sample']} işlem ≥ 10? {yn(x['n_trades'] >= MIN_TRADES)} ({x['n_trades']})" for x in o["samples"]]
    t = o["samples"][-1]
    if t["n_trades"]:
        items.append(f"{t['sample']} maliyet sonrası toplam > 0 ve kazanma > %50? "
                     f"{yn(t['total_net_pct'] > 0 and (t.get('win_rate') or 0) > 0.50)}")
    return "Kural kontrolü: " + " · ".join(items) + f" → {act[0]}"


def _s4(o: dict):
    lq = o.get("last_quarter")
    if lq is None or lq.get("improving") is None:
        return "INVESTIGATE", "son çeyreğin iyileşip iyileşmediği bilinmiyor"
    age = lq.get("trading_days_since_disclosure")
    if age is None:
        return None
    if lq["improving"] and age <= FUND_RECENT:
        return "FUNDAMENTAL_IMPROVEMENT_CANDIDATE", f"son çeyrek iyileşen ve {age} ≤ 63 işlem günü önce açıklandı"
    return "HOLD", ("son çeyrek iyileşen değil" if not lq["improving"] else f"açıklama {age} > 63 işlem günü önce")


def _s5(o: dict):
    fx = o.get("fx_relation") or {}
    d = (fx.get("daily") or {}).get("excess_vs_xu100")
    if not d:
        return "INVESTIGATE", "kur-hisse ilişkisi hesaplanamadı (dönem kısa); iddia desteklenmiyor"
    b, p = d.get("beta"), d.get("p")
    if b is None or p is None:
        return None
    if b > 0 and p < 0.05:
        return "WATCH", f"XU100'e göre beta {b:.2f} > 0 ve p = {p:.2f} < 0,05"
    return "INVESTIGATE", f"XU100'e göre beta {b:.2f}, p = {p:.2f}: pozitif ve anlamlı değil"


def rule_action(outputs: list, model_action: str = None):
    """(beklenen eylem, gerekçe) ya da None (senaryo imzası yok / birden fazla / model ANALYSIS_UNSAFE dedi)."""
    if model_action == "ANALYSIS_UNSAFE":
        return None
    got = _ok_outputs(outputs)
    found = []
    bt = got.get("run_backtest")
    if "rank_sector_relative_strength" in got and bt and bt.get("strategy") == "catch_up":
        found.append(lambda: _s1(got["rank_sector_relative_strength"], bt))
    if "test_weekday_pattern" in got and got["test_weekday_pattern"].get("stability"):
        found.append(lambda: _s2(got["test_weekday_pattern"]))
    if "detect_reversal_events" in got and got["detect_reversal_events"].get("by_condition"):
        found.append(lambda: _s3(got["detect_reversal_events"]))
    # Hocanın soruları için eklenen ana araçlar öncelikli (1 Aralık 2026): ek detect çağrısı kuralı kapatmaz
    if "find_indicator_events" in got and got["find_indicator_events"].get("summary"):
        return _s6(got["find_indicator_events"])
    if "find_rsi_divergence" in got and got["find_rsi_divergence"].get("summary"):
        return _s6(got["find_rsi_divergence"])        # aynı teknik olay kuralı (en uzun ufuk)
    if bt and bt.get("strategy") == "indicator_rule":
        return _s7(bt)
    if "calculate_fundamental_change" in got and "last_quarter" in got["calculate_fundamental_change"]:
        found.append(lambda: _s4(got["calculate_fundamental_change"]))
    if got and set(got) <= DESCRIPTIVE_TOOLS:        # yalnızca fiyat/hareket betimlemesi: sinyal kuralı yok
        return "HOLD", "betimleyici soru (yalnızca fiyat/hareket araçları), sinyal kuralı yok"
    if ("get_macro_context" in got and "fx_relation" in got["get_macro_context"]
            and model_action in ("WATCH", "INVESTIGATE")):
        found.append(lambda: _s5(got["get_macro_context"]))
    if len(found) != 1:
        return None
    return found[0]()


# ---------------------------------------------------------------- kural satırı maddeleri (30 Kasım 2026)
# Model kural satırında eşik karşılaştırmasını yanlış yazabiliyor (S1: "20 günde isabet ≥ %60? evet (%50,00)", S3:
# "5 günde başarı ≥ %60? evet (%56,00)"). Şablondaki madde kökleri (src/finetune/templates.py, check listeleri) ->
# araç çıktısından hesaplanan doğru değer. Yalnızca rule_action ile aynı tek senaryo imzasında.
def _c1(rank, bt):
    st = bt.get("stock") or {}
    by = {x["horizon_days"]: x for x in st.get("by_horizon") or []}
    sm, n20 = rank.get("sector_median"), (by.get(20) or {}).get("n")
    h20, fp = (by.get(20) or {}).get("hit_rate"), st.get("false_positive_rate_20")
    return [(r"sektör ortancası\s*>\s*0", None if sm is None else sm > 0),
            (r"20 günlük penceresi tamamlanmış olay\s*≥\s*10", None if n20 is None else n20 >= 10),
            (r"20 günde isabet\s*≥\s*%\s*60", None if h20 is None else h20 >= 0.60),
            (r"yanlış pozitif\s*≤\s*%\s*40", None if fp is None else fp <= 0.40)]


def _c2(o):
    stab, o_all = o.get("stability") or {}, o.get("out_of_sample") or {}
    if not stab or not str(o.get("pattern", "")).startswith("week:"):
        return []
    key = next(iter(stab))
    mac = (o_all.get(key) or {}).get("mean_after_cost")
    return [(r"araç kararı kararlı", stab[key].get("verdict") == "kararlı"),
            (r"örneklem dışı maliyet sonrası ortalama\s*>\s*0", None if mac is None else mac > 0)]


def _c3(o):
    h5 = {x["horizon_days"]: x for x in ({g.get("condition"): g for g in o.get("by_condition") or []}
                                         .get("hepsi") or {}).get("horizons") or []}.get(5) or {}
    n, rate = h5.get("n"), h5.get("success_rate")
    recent = (o.get("meta") or {}).get("event_in_last_3_trading_days")
    return [(r"5 günlük penceresi tamamlanmış olay\s*≥\s*10", None if n is None else n >= 10),
            (r"5 günde başarı\s*≥\s*%\s*60", None if rate is None else rate >= 0.60),
            (r"(?<!günde )başarı\s*≤\s*%\s*50", None if rate is None else rate <= 0.50),
            (r"son 3 işlem gününde olay", None if recent is None else bool(recent))]


def _c6(o):
    h = _ind_h(o)
    H, n, rate = h.get("horizon_days"), h.get("n"), h.get("success_rate")
    recent = (o.get("meta") or {}).get("event_in_last_3_trading_days")
    if H is None:
        return []
    return [(rf"{H} günlük penceresi tamamlanmış olay\s*≥\s*10", None if n is None else n >= 10),
            (rf"{H} günde başarı\s*≥\s*%\s*60", None if rate is None else rate >= 0.60),
            (r"(?<!günde )başarı\s*≤\s*%\s*50", None if rate is None else rate <= 0.50),
            (r"son 3 işlem gününde olay", None if recent is None else bool(recent))]


def _c4(o):
    lq = o.get("last_quarter") or {}
    imp, age = lq.get("improving"), lq.get("trading_days_since_disclosure")
    return [(r"son çeyrek.*?iyileşen", imp),
            (r"son 63 işlem gününde açıklandı", None if age is None else age <= FUND_RECENT)]


def _c5(o):
    d = ((o.get("fx_relation") or {}).get("daily") or {}).get("excess_vs_xu100")
    if not d:
        return [(r"kur-hisse ilişkisi hesaplandı mı", False)]
    b, p = d.get("beta"), d.get("p")
    return [(r"beta\s*>\s*0 ve p\s*<\s*0,05", None if b is None or p is None else (b > 0 and p < 0.05))]


def rule_checks(outputs: list, model_action: str = None) -> list:
    """[(madde kökü regex, doğru değer True/False/None)] — rule_action'la aynı senaryo seçimi; yoksa []."""
    if model_action == "ANALYSIS_UNSAFE":
        return []
    got = _ok_outputs(outputs)
    found = []
    bt = got.get("run_backtest")
    if "rank_sector_relative_strength" in got and bt and bt.get("strategy") == "catch_up":
        found.append(lambda: _c1(got["rank_sector_relative_strength"], bt))
    if "test_weekday_pattern" in got and got["test_weekday_pattern"].get("stability"):
        found.append(lambda: _c2(got["test_weekday_pattern"]))
    if "detect_reversal_events" in got and got["detect_reversal_events"].get("by_condition"):
        found.append(lambda: _c3(got["detect_reversal_events"]))
    if "find_indicator_events" in got and got["find_indicator_events"].get("summary"):
        return _c6(got["find_indicator_events"])
    if "find_rsi_divergence" in got and got["find_rsi_divergence"].get("summary"):
        return _c6(got["find_rsi_divergence"])
    if "calculate_fundamental_change" in got and "last_quarter" in got["calculate_fundamental_change"]:
        found.append(lambda: _c4(got["calculate_fundamental_change"]))
    if got and set(got) <= DESCRIPTIVE_TOOLS:        # yalnızca fiyat/hareket betimlemesi: sinyal kuralı yok
        return "HOLD", "betimleyici soru (yalnızca fiyat/hareket araçları), sinyal kuralı yok"
    if ("get_macro_context" in got and "fx_relation" in got["get_macro_context"]
            and model_action in ("WATCH", "INVESTIGATE")):
        found.append(lambda: _c5(got["get_macro_context"]))
    return found[0]() if len(found) == 1 else []
