"""MCP araçlarının gövdeleri (PDF Bölüm 22: 15 araç). Sunucu bunları yalnızca kaydeder (server.py).

Her araç:
  - girişi doğrular, geçersiz girişte ToolError ile anlaşılır Türkçe hata verir (çökmez),
  - yalnızca deterministik modül fonksiyonlarını çağırır (LLM hesap yapmaz),
  - 'asof' / 'end' sonrasındaki veriyi döndürmez (geleceğe bakma yok),
  - harness bir tarih tavanı koyduysa (analiz tarihi) o günden sonrasını hiç göstermez; daha ileri bir tarih
    istenirse tavana kırpar ve çıktıya 'date_warnings' yazar. Tavanı model değiştiremez (araç parametresi değil),
  - JSON'a çevrilebilir sözlük döndürür (tarihler 'YYYY-MM-DD', boş değer None).
"""
import functools
import json
import os
import re
from contextlib import contextmanager
from functools import lru_cache

import numpy as np
import pandas as pd
from mcp.server.mcpserver.exceptions import ToolError

from src.backtest.engine import COST_ONE_WAY, benchmarks, calculate_performance, load_returns, sector_neutral, trade_log
from src.backtest.engine import run_backtest as _engine_backtest
from src.backtest.strategies import WARMUP
from src.data.pit_fundamentals import pit_asof
from src.mcp_server.pattern_tr import looks_like_text, parse_tr
from src.data.macro import CPI_RELEASE_DAY, get_macro_context as _macro
from src.data.news_tags import CATEGORY_RULES, get_news_events as _news_query, load_news_events
from src.data.prices import get_index_history as _index, get_stock_history as _stock
from src.data.speech import SOURCES
from src.data.speech_features import get_speech_features as _speech, load_speech_features
from src.data.universe import load_universe
from src.events.technical_events import DIRECTION, HARNESS_EVENTS, TOUCH_DIRECTION, dedupe, regime, states, touch_table
from src.events.calendar_patterns import WEEKDAYS, _data as _calendar_data, welch
from src.events.earnings_reaction import REACTION_H, reaction_windows
from src.events.fx_relation import fx_relation, monthly_changes
from src.events.sector_catchup import catchup_history, catchup_summary
from src.indicators.relative import sector_lag
from src.harness.decision_log import dumps, load_analysis
from src.harness.evidence import _variants, analysis_day, run_analysis, speech_known_day
from src.indicators import conditions as CN
from src.indicators.features import full_features
from src.indicators.support_resistance import sr_features

MAX_ROWS = 260                 # bir yanıtta en fazla satır (yaklaşık 1 yıl); fazlası kesilir ve uyarı verilir
MAX_NEWS = 50
INDICATORS = ["sma_20", "sma_50", "sma_200", "ema_20", "ema_50", "rsi_14", "macd", "macd_signal", "macd_hist",
              "bb_mid", "bb_upper", "bb_lower", "bb_bandwidth", "bb_pctb", "atr_14", "kama", "kama_slope",
              "supertrend", "st_dir", "st_flip", "tenkan", "kijun", "cloud_top", "cloud_bottom", "cloud_state",
              "vol_z_20", "vol_ratio_20", "ret_1d", "ret_5d", "vol_20d"]
HORIZONS = (1, 3, 5, 10)
MIN_EVENTS = 10        # bundan az olayda örneklem küçük uyarısı (catch-up ve olay koşul özeti)
CEILING_ENV = "BIST_DATA_CEILING"


# ---------- tarih tavanı (analiz tarihi) ----------
_CEILING = None        # with data_ceiling(...) ile konur; süreç içi tek analiz olduğu için düz değişken yeterli
_NOTES = []            # o anki araç çağrısının tarih uyarıları


@contextmanager
def data_ceiling(day):
    """Harness'ın tavanı: bu blok içinde hiçbir araç 'day' sonrasındaki veriyi göstermez.
    Örnek: with data_ceiling("2026-09-10"): ...  (ayrı süreçteki MCP sunucusu için BIST_DATA_CEILING)."""
    global _CEILING
    old, _CEILING = _CEILING, (pd.Timestamp(day).normalize() if day else None)
    try:
        yield
    finally:
        _CEILING = old


def _active_ceiling():
    """Konulmuş tavan (takvim günü) ya da None. Öncelik: data_ceiling bloğu > ortam değişkeni."""
    if _CEILING is not None:
        return _CEILING
    env = os.environ.get(CEILING_ENV, "").strip()
    return pd.Timestamp(env).normalize() if env else None


def ceiling() -> pd.Timestamp:
    """Araçların görebileceği son işlem günü: tavan varsa ondan önceki son işlem günü, yoksa son veri günü."""
    last = _index("XU100").index[-1]
    c = _active_ceiling()
    if c is None or c >= last:
        return last
    try:
        return analysis_day(c)
    except ValueError as e:
        raise ToolError(str(e))


def _note(msg: str):
    _NOTES.append(msg)


def _guarded(fn):
    """Her aracın sarmalı: uyarıları sıfırlar; tavan varsa çıktıya data_ceiling ve date_warnings ekler.
    Tavan yoksa çıktı eskisiyle aynıdır."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _NOTES.clear()
        out = fn(*args, **kwargs)
        if _active_ceiling() is not None and isinstance(out, dict):
            out = dict(out, data_ceiling=str(ceiling().date()), date_warnings=list(_NOTES))
        return out
    return wrapper


# ---------- ortak doğrulama ----------
def to_json(x):
    """Pandas/numpy değerlerini düz JSON tiplerine çevirir (NaN -> None)."""
    return json.loads(dumps(x).replace("NaN", "null"))


def _ticker(t: str, core_only: bool = False) -> str:
    t = str(t or "").strip().upper()
    u = load_universe()
    allowed = set(u[u["is_core"] == 1]["ticker"]) if core_only else set(u["ticker"])
    if t not in allowed:
        raise ToolError(f"bilinmeyen hisse kodu: '{t}'. Geçerli kodlar: {', '.join(sorted(allowed))}")
    return t


def _date(d, name: str, default=None) -> pd.Timestamp:
    if d in (None, ""):
        if default is None:
            raise ToolError(f"'{name}' gerekli (YYYY-AA-GG)")
        return pd.Timestamp(default)
    try:
        return pd.Timestamp(d).normalize()
    except (ValueError, TypeError):
        raise ToolError(f"'{name}' tarih değil: '{d}' (beklenen biçim YYYY-AA-GG)")


def _range(start, end):
    top = ceiling()
    s = _date(start, "start", "2021-11-01")
    e = _date(end, "end", top)
    if e > top:
        if _active_ceiling() is not None:
            _note(f"istenen 'end' analiz tarihinden sonraydı; {top.date()} tarihine kırpıldı")
        e = top
    if s > e:
        if _active_ceiling() is not None and s > top:
            raise ToolError(f"start ({s.date()}) analiz tarihinden ({top.date()}) sonra; bu dönemin verisi yok")
        raise ToolError(f"start ({s.date()}) end'den ({e.date()}) sonra olamaz")
    return s, e


def _asof(asof, name: str = "asof"):
    top = ceiling()
    d = _date(asof, name, top)
    if d > top:
        if _active_ceiling() is None:
            raise ToolError(f"{name} ({d.date()}) son veri gününden ({top.date()}) sonra; gelecek verisi yok")
        _note(f"istenen '{name}' analiz tarihinden sonraydı; {top.date()} tarihine kırpıldı")
        d = top
    try:
        return analysis_day(d)
    except ValueError as e:
        raise ToolError(str(e))


def _rows(df: pd.DataFrame) -> dict:
    """Satırları kayıt listesine çevirir; MAX_ROWS'u aşarsa son MAX_ROWS satır döner."""
    warn = ""
    if len(df) > MAX_ROWS:
        warn = f"{len(df)} satır vardı, son {MAX_ROWS} satır döndü; daha kısa aralık isteyin"
        df = df.iloc[-MAX_ROWS:]
    d = df.reset_index()
    d = d.rename(columns={d.columns[0]: "date"})
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return dict(rows=to_json(d.to_dict("records")), n_rows=len(d), truncated_warning=warn)


# ---------- 1-2: fiyat ----------
@_guarded
def get_stock_history(ticker: str, start: str = None, end: str = None) -> dict:
    """Günlük High/Low/Close/Volume/Turnover_TL ve kaynak bilgisi. summary: dönemin tamamı için toplam getiri, en
    büyük düşüş (maximum drawdown, MDD) ve tarihleri, en yüksek/en düşük kapanış (satır listesi kesilse de)."""
    t = _ticker(ticker)
    s, e = _range(start, end)
    df = _stock(t).loc[s:e]
    if df.empty:
        raise ToolError(f"{t} için {s.date()}-{e.date()} aralığında fiyat yok")
    meta = dict(ticker=t, source="İş Yatırım (herkese açık uç nokta), günlük; Open yok",
                start=str(df.index[0].date()), end=str(df.index[-1].date()))
    return dict(meta=meta, summary=period_summary(df["Close"]), **_rows(df))


def period_summary(c: pd.Series) -> dict:
    """Dönemin TAMAMI için özet (satır listesi 260'ta kesilse de). 1 Aralık 2026, hocanın sorusu: 'PGSUS'un toplam
    getirisi, maksimum düşüşü ve zirve tarihi' -> model yalnızca son 260 satırı görüp '260 işlem günü' yazmıştı.
    Toplam getiri = son kapanış / dönemin ilk işlem günü kapanışı - 1 (düzeltilmiş kapanış, temettü ayrıca eklenmez).
    En büyük düşüş (MDD) = kapanışın o güne kadarki en yüksek kapanışa göre en derin düşüşü; zirve = o düşüşün
    başladığı en yüksek kapanış."""
    c = c.dropna()
    dd = c / c.cummax() - 1
    trough = dd.idxmin()
    peak = c.loc[:trough].idxmax()
    after = c.loc[trough:]
    rec = after[after >= c[peak]]
    pct = lambda x: round(float(x) * 100, 2)
    return dict(n_trading_days=len(c), first_date=str(c.index[0].date()), first_close=round(float(c.iloc[0]), 2),
                last_date=str(c.index[-1].date()), last_close=round(float(c.iloc[-1]), 2),
                total_return_pct=pct(c.iloc[-1] / c.iloc[0] - 1),
                highest_close=round(float(c.max()), 2), highest_close_date=str(c.idxmax().date()),
                lowest_close=round(float(c.min()), 2), lowest_close_date=str(c.idxmin().date()),
                max_drawdown_pct=pct(dd.min()), mdd_peak_date=str(peak.date()), mdd_peak_close=round(float(c[peak]), 2),
                mdd_trough_date=str(trough.date()), mdd_trough_close=round(float(c[trough]), 2),
                mdd_recovered=bool(len(rec)), mdd_recovery_date=str(rec.index[0].date()) if len(rec) else None,
                last_vs_highest_pct=pct(c.iloc[-1] / c.max() - 1),
                note="kapanışlara göre; toplam getiri dönemin ilk işlem günü kapanışından son kapanışa; "
                     "max_drawdown = en yüksek kapanıştan sonraki en derin düşüş (mdd_peak -> mdd_trough)")


@_guarded
def get_index_history(index: str = "XU100", start: str = None, end: str = None) -> dict:
    """Kıyas endeksi kapanışı (yalnızca XU100)."""
    if str(index).upper() != "XU100":
        raise ToolError(f"bilinmeyen endeks: '{index}'. Yalnızca XU100 var")
    s, e = _range(start, end)
    df = _index("XU100").loc[s:e]
    return dict(meta=dict(index="XU100", source="İş Yatırım END_DEGER"), **_rows(df))


# ---------- 3-5: teknik ----------
@_guarded
def calculate_indicators(ticker: str, start: str = None, end: str = None, indicators: list[str] = None) -> dict:
    """Seçilen göstergelerin günlük değerleri (varsayılan: hepsi). Göstergeler yalnızca geçmiş veriden hesaplanır."""
    t = _ticker(ticker, core_only=True)
    cols = indicators or INDICATORS
    bad = [c for c in cols if c not in INDICATORS]
    if bad:
        raise ToolError(f"bilinmeyen gösterge: {bad}. Geçerli: {', '.join(INDICATORS)}")
    s, e = _range(start, end)
    df = full_features(t).loc[s:e, ["Close"] + list(cols)]
    return dict(meta=dict(ticker=t, indicators=list(cols)), **_rows(df))


# Koşul dili (olay günü kapanışındaki durum, src/events/technical_events.states ile aynı tanımlar). '+' = ve.
COND_TOKENS = {
    "rsi_dip": ("rsi_state", "dip"), "rsi_tepe": ("rsi_state", "tepe"), "rsi_notr": ("rsi_state", "notr"),
    "hacim_yuksek": ("vol_recent", True), "hacim_normal": ("vol_recent", False),
    "st_yukari": ("st_state", "yukari"), "st_asagi": ("st_state", "asagi"),
    "bulut_ustu": ("cloud_pos", "ustunde"), "bulut_alti": ("cloud_pos", "altinda"), "bulut_ici": ("cloud_pos", "icinde"),
    "kama_yukselen": ("kama_state", "yukselen"), "kama_dusen": ("kama_state", "dusen"), "kama_yatay": ("kama_state", "yatay"),
    "trend_yukari": ("regime", "uptrend"), "trend_asagi": ("regime", "downtrend"),
}
DEFAULT_CONDITIONS = {1: ["rsi_dip", "hacim_yuksek", "rsi_dip+hacim_yuksek", "st_asagi", "bulut_alti", "st_asagi+bulut_alti"],
                      -1: ["rsi_tepe", "hacim_yuksek", "rsi_tepe+hacim_yuksek", "st_yukari", "bulut_ustu",
                           "st_yukari+bulut_ustu"]}
COND_NOTE = ("Koşullar olay günü kapanışındaki durum: rsi_dip/rsi_tepe = son 3 günde RSI(14) ≤ 35 / ≥ 65; hacim_yuksek = "
             "son 3 günde hacim z-skoru > 1; st_* = Supertrend yönü; bulut_* = fiyatın Ichimoku bulutuna göre yeri; "
             "kama_* = 5 günlük KAMA değişimi > +%0,5 / < −%0,5 / arası; trend_* = kapanış SMA200 üstünde/altında. "
             "success: h. gün kapanışı olay günü kapanışından yüksek (yükseliş olayı; düşüş olayında düşük); "
             "success_rate = success / n (penceresi tamamlanmış olaylar). "
             "mean_pct/median_pct ham getiri, mean_exc_pct XU100'e göre fazla getiri (yüzde). n_incomplete: penceresi "
             "analiz tarihini aşan, henüz bilinmediği için istatistiğe katılmayan olaylar.")


def _cond_mask(ev: pd.DataFrame, cond: str) -> pd.Series:
    m = pd.Series(True, index=ev.index)
    for tok in str(cond).split("+"):
        tok = tok.strip().lower()
        if tok not in COND_TOKENS:
            raise ToolError(f"bilinmeyen koşul: '{tok}'. Geçerli: {', '.join(COND_TOKENS)} ('+' ile birleştirilir)."
                            + REDIRECT_HINT)
        col, val = COND_TOKENS[tok]
        m &= ev[col] == val
    return m


def _by_condition(ev: pd.DataFrame, direction: int, conditions: list) -> list:
    """Her koşul grubu için ufuk başına başarı/başarısızlık sayısı ve ortalama/medyan dönüş gücü (yüzde)."""
    groups = [("hepsi", pd.Series(True, index=ev.index))] + [(c, _cond_mask(ev, c)) for c in conditions]
    out = []
    for name, m in groups:
        g, hs = ev[m], []
        for h in HORIZONS:
            x, xe = g[f"fwd_{h}"].dropna().astype(float), g[f"exc_{h}"].dropna().astype(float)
            ok = int((direction * x > 0).sum())
            hs.append(dict(horizon_days=h, n=int(len(x)), n_incomplete=int(g[f"fwd_{h}"].isna().sum()),
                           success=ok, failure=int(len(x)) - ok, success_rate=ok / len(x) if len(x) else None,
                           mean_pct=x.mean() * 100 if len(x) else None, median_pct=x.median() * 100 if len(x) else None,
                           mean_exc_pct=xe.mean() * 100 if len(xe) else None))
        row = dict(condition=name, n_events=int(len(g)), horizons=hs)
        n5 = hs[HORIZONS.index(5)]["n"]
        if n5 < MIN_EVENTS:
            row["warning"] = f"5 günlük penceresi tamamlanmış yalnızca {n5} olay (< {MIN_EVENTS}); sonuç zayıf"
        out.append(row)
    return out


REDIRECT_HINT = (" Bu araç yalnızca hazır olay/koşul adlarını alır; serbest koşul ('close<=bb_lower'), sayısal ya da "
                 "göreli eşik ('bb_bandwidth<=p10'), olaydan sonraki kırılım (then) için find_indicator_events kullan.")


@_guarded
def detect_reversal_events(ticker: str, start: str = None, end: str = None, event: str = None,
                           event_set: str = "all", conditions: list[str] = None) -> dict:
    """Zaman damgalı teknik olaylar ve olay anındaki gösterge durumları. İleri getiri yalnızca penceresi 'end'
    tarihine kadar kapanmışsa verilir. event_set='harness' yalnızca harness'ın kullandığı 12 türü döndürür.
    event='bb_lower_touch'/'bb_upper_touch': gün içinde banda dokunma (seri başı, en az 5 gün arayla). Tek bir event
    verilince by_condition: tekli ve birleşik koşullara göre başarı sayısı ve 1/3/5/10 günlük dönüş gücü;
    conditions ör. ['rsi_dip+hacim_yuksek', 'st_asagi+bulut_alti'] (verilmezse varsayılan set).
    Yalnızca bu hazır olay türleri ve etiketler içindir: sayısal eşik ('RSI 80'in üzerinde', 'hacim z-skoru 2'nin
    üzerinde'), kesişme ('SMA50'yi aşağı kesti'), birden çok koşul ya da dönem/rejim ayrımı soruluyorsa
    find_indicator_events kullan."""
    t = _ticker(ticker, core_only=True)
    s, e = _range(start, end)
    if event_set not in ("all", "harness"):
        raise ToolError("event_set 'all' ya da 'harness' olmalı")
    te = pd.read_parquet("reports/technical_events.parquet")
    known = set(te["event"]) | (set(TOUCH_DIRECTION) if event_set == "all" else set())
    if event_set == "harness":
        known &= set(HARNESS_EVENTS)
    if event and event not in known:
        raise ToolError(f"bilinmeyen olay: '{event}'. Geçerli: {', '.join(sorted(known))}." + REDIRECT_HINT)
    if conditions and not event:
        raise ToolError("conditions için tek bir event verin (ör. event='bb_lower_touch')")
    te = te[(te["ticker"] == t) & te["event"].isin(known)]
    touches, touch_days = touch_table(t)
    if event_set == "all":
        te = pd.concat([te, touches.reset_index()], ignore_index=True)
    ev = te[te["date"].between(s, e) & ((te["event"] == event) if event else True)].copy()
    days = _index("XU100").index
    for h in HORIZONS:
        closes = days[np.minimum(days.searchsorted(ev["date"]) + h, len(days) - 1)]
        open_ = closes > e                                                # pencere 'end' sonrasına taşıyor
        ev.loc[open_, [f"fwd_{h}", f"exc_{h}"]] = np.nan
    summary = (ev.groupby("event").agg(n=("date", "size"), direction=("direction", "first"),
                                       hit_5=("exc_5", lambda x: (x.dropna() > 0).mean() if x.notna().any() else None),
                                       mean_exc_5=("exc_5", "mean"))
               .reset_index().to_dict("records"))
    meta = dict(ticker=t, start=str(s.date()), end=str(e.date()), event_set=event_set,
                note="exc_h = h gün sonra XU100'e göre fazla getiri")
    # Son olayın tazeliği (işlem günü; 0 = olay 'end' günü). Kural 'son 3 işlem gününde olay' = en fazla 2 gün önce.
    # Model takvimden işlem günü sayamaz; sayıyı araç verir (26 Kasım 2026, v1 hata incelemesi).
    if len(ev):
        last = ev["date"].max()
        ago = int(days.searchsorted(e, side="right") - 1 - days.searchsorted(last))
        meta.update(last_event_date=str(last.date()), trading_days_since_last_event=ago,
                    event_in_last_3_trading_days=ago <= 2)
    else:
        meta.update(last_event_date=None, trading_days_since_last_event=None, event_in_last_3_trading_days=False)
    extra = {}
    if event:
        direction = TOUCH_DIRECTION.get(event, DIRECTION.get(event))
        extra["by_condition"] = to_json(_by_condition(ev, direction, conditions or DEFAULT_CONDITIONS[direction]))
        extra["condition_note"] = COND_NOTE
        if event in TOUCH_DIRECTION:
            meta["touch_days"] = int(touch_days.loc[s:e, event].sum())     # bilgi: her gün ayrı sayılsaydı
            meta["touch_rule"] = ("dokunuş: gün içi en düşük ≤ alt bant (üst: en yüksek ≥ üst bant); olay = art arda "
                                  "dokunulan günlerin ilki, olaylar arası en az 5 işlem günü")
    ev["date"] = ev["date"].dt.strftime("%Y-%m-%d")
    return dict(meta=meta, events=to_json(ev.tail(MAX_ROWS).to_dict("records")), summary=to_json(summary),
                n_events=len(ev), **extra)


# Koşul olayları (1 Aralık 2026). İlk sürüm hocanın sorularına göre rsi_above/rsi_below/band parametreleriyle yazılmıştı;
# kullanıcı kararıyla tek genel koşul diline geçildi (src/indicators/conditions.py): koşulların hepsi AYNI GÜN
# sağlanır; olay = koşulların art arda sağlandığı serinin ilk günü, olaylar arası en az DEDUPE_GAP (5) işlem günü.
# Başarı yönü koşuldan tahmin edilmez: expect='up' / 'down' açıkça verilir (verilmezse yalnızca yükselen/düşen sayılır).
MAX_HORIZON = 60
EXPECT = {"up": 1, "down": -1}
SUCCESS_NOTE = ("success_h: expect='up' ise h. gün kapanışı olay günü kapanışından yüksek, 'down' ise düşük; expect "
                "verilmediyse başarı tanımlı değildir (up/down sayıları verilir). fwd_h_pct = h işlem günü sonraki "
                "kapanışın olay günü kapanışına göre değişimi (%); exc_h_pct = aynı pencerede XU100'e göre fark (%). "
                "path_max/min = en uzun ufuk penceresindeki en yüksek / en düşük kapanış. complete_h=false: pencere "
                "analiz tarihini aşıyor, istatistiğe katılmadı.")


def _valid_names(f: pd.DataFrame) -> set:
    return set(INDICATORS) | set(CN.PRICE) | {c for c in f.columns if c in INDICATORS}


def _compile(conditions, f: pd.DataFrame) -> list:
    try:
        return CN.compile_all(conditions, _valid_names(f))
    except CN.ConditionError as ex:
        raise ToolError(str(ex))


def _impossible(conds: list, data: pd.DataFrame):
    """İki göstergeyi karşılaştıran koşul tüm veride (değerleri olan günlerde) hiç sağlanmıyorsa yapısal olarak
    imkânsızdır (ör. 'bb_lower > bb_mid', 'low > high'): araç hata verir. Sayısal eşikler (RSI > 95) denetlenmez;
    hiç gerçekleşmemiş olmaları geçerli bir cevaptır."""
    for cd in conds:
        left, op, right = cd
        if CN._is_num(left) or CN._is_num(right) or op.startswith("crosses"):
            continue
        both = data[left].notna() & data[right].notna()
        if both.sum() > 100 and not CN.mask(cd, data)[both].any():
            raise ToolError(f"'{CN.describe(cd)}' koşulu tüm veride hiç sağlanmıyor (göstergelerin tanımı gereği "
                            "olamaz); koşulu düzelt. Bant genişliği için 'bb_bandwidth', göreli eşik için 'pN' kullan.")
    pair = [cd for cd in conds if not CN._is_num(cd[0]) and not CN._is_num(cd[2]) and not cd[1].startswith("crosses")]
    if len(pair) > 1:                      # gösterge koşulları birlikte (aynı gün) hiç sağlanmıyorsa çelişkilidir
        cols = {x for cd in pair for x in (cd[0], cd[2])}
        ok = data[list(cols)].notna().all(axis=1)
        if ok.sum() > 100 and not _condition_mask(data, pair)[ok].any():
            raise ToolError("şu koşullar aynı gün birlikte hiç sağlanmıyor (çelişkili): " + " ve ".join(
                CN.describe(cd) for cd in pair) + ". Bir olaydan sonraki yukarı/aşağı ayrımı için koşulları birleştirme; "
                "then={'yukarı': ..., 'aşağı': ...} kullan.")


def _condition_mask(data: pd.DataFrame, conds: list) -> pd.Series:
    m = pd.Series(True, index=data.index)
    for c in conds:
        m &= CN.mask(c, data)
    return m


def _expect(expect) -> int:
    if expect in (None, "", "none"):
        return 0
    if expect not in EXPECT:
        raise ToolError("expect 'up' (sonra yükselmesi beklenir) ya da 'down' (düşmesi beklenir) olmalı; "
                        "soruda beklenen yön yoksa verme")
    return EXPECT[expect]


def _parse_periods(periods) -> list:
    """[['2024-01-01', '2025-03-31'], ...] ya da ['2024-01-01..2025-03-31', ...] -> [(başlangıç, bitiş)] (tavana kırpılır)."""
    out = []
    for p in periods or []:
        a, b = (p.split("..") if isinstance(p, str) else p) if p else (None, None)
        out.append(_range(a, b))
    if len(out) > 6:
        raise ToolError("periods en fazla 6 dönem olabilir")
    return out


def _ind_stats(rows: list, hs: list) -> list:
    out = []
    for h in hs:
        done = [r for r in rows if r[f"complete_{h}"]]
        x = [r.get(f"_raw_{h}", r[f"fwd_{h}_pct"]) for r in done]
        up = sum(v > 0 for v in x)
        d = dict(horizon_days=h, n=len(x), n_incomplete=len(rows) - len(x), up=up, down=len(x) - up,
                 mean_pct=round(float(np.mean(x)), 2) if x else None,
                 median_pct=round(float(np.median(x)), 2) if x else None)
        if done and done[0].get(f"success_{h}") is not None:
            ok = sum(r[f"success_{h}"] for r in done)
            d.update(success=ok, failure=len(x) - ok, success_rate=round(ok / len(x), 4))
        else:
            d.update(success=None, failure=None, success_rate=None)
        out.append(d)
    return out


def _stats_lines(stats: list, exp: str, prefix: str = "") -> list:
    out = []
    for x in stats:
        head = f"{prefix}{x['horizon_days']} işlem günü: penceresi tamamlanmış {x['n']} olay"
        if x["n"]:
            head += (f"; {x['success']} tanesinde beklenen {exp} oldu ({_tr_pct(x['success_rate'] * 100)})"
                     if x["success_rate"] is not None else f"; {x['up']} tanesinde yükseldi, {x['down']} tanesinde düştü")
            head += f"; ortalama {_tr_pct(x['mean_pct'], True)}, medyan {_tr_pct(x['median_pct'], True)}"
        if x["n_incomplete"]:
            head += f"; penceresi analiz tarihinde kapanmamış {x['n_incomplete']} olay istatistiğe katılmadı"
        out.append(head)
    return out


@_guarded
def find_indicator_events(ticker: str, conditions: list[str], start: str = None, end: str = None,
                          expect: str = None, horizons: list[int] = None, periods: list = None,
                          split_by: str = "close>sma_200", then: dict = None, within: int = 20,
                          fail_if: dict = None, fail_days: int = 10) -> dict:
    """Koşul olayları ve sonraki N işlem günü. conditions: aynı gün sağlanacak koşullar, biçim '<sol> <işlem> <sağ>';
    sol/sağ: close, high, low, volume, göstergeler (rsi_14, bb_upper, bb_lower, bb_mid, sma_20/50/200, ema_20/50,
    macd, macd_signal, atr_14, kama, supertrend, vol_z_20, ...) ya da sayı; işlem: >, >=, <, <=, crosses_above,
    crosses_below. Örnekler: 'RSI 80'in üzerine çıktı' -> ['rsi_14>80']; 'RSI 30'a indi ya da altına düştü ve alt
    banda dokundu' -> ['rsi_14<=30', 'low<=bb_lower']; 'kapanış üst bandın dışında' -> ['close>bb_upper']; 'RSI 30'u
    yukarı kesti' -> ['rsi_14 crosses_above 30']. Olay = koşulların art arda sağlandığı günlerin ilki (en az 5 işlem
    günü arayla). expect: soruda beklenen yön varsa 'up' (sonra yükseldi mi / yukarı dönüş) ya da 'down'; yoksa verme.
    horizons: 'sonraki N işlem günü' (varsayılan [10, 20]); sonraki N gün analiz tarihine kadarki veriyle ölçülür.
    start/end olayların aranacağı dönem (sorudaki dönemin tamamı); periods: olaylar dönemlere/rejimlere ayrılıyorsa
    [['2024-01-01', '2025-03-31'], ['2025-09-01', '2026-09-10']] (start/end yerine), her dönem için ayrı özet.
    split_by: olay günü bu koşul sağlanıyor / sağlanmıyor diye ayrı özet (varsayılan 'close>sma_200' = trend rejimi).
    Göreli eşik: 'pN' = göstergenin aranan dönemdeki N. yüzdeliği; 'en dar / en düşük %10' -> 'x<=p10', 'en yüksek
    %10' -> 'x>=p90' (ör. bant genişliği: 'bb_bandwidth<=p10'); hesaplanan eşik çıktıda yazılır.
    Olaydan sonra ne oldu ('ardından kırılım hangi yöne'): then = {etiket: koşul}, ör. {'yukarı': 'close>bb_upper',
    'aşağı': 'close<bb_lower'}; olay gününden sonra (seri sonu + 'within' (20) işlem gününe kadar) ilk sağlanan koşul,
    getiriler o günden ölçülür, başarı = etiketin yönünde (>/crosses_above yukarı, </crosses_below aşağı) hareket.
    fail_if = {etiket: koşul}: takip gününden sonra 'fail_days' (10) gün içinde sağlanırsa 'yanıltıcı' (sahte), ör.
    {'yukarı': 'close<bb_mid', 'aşağı': 'close>bb_mid'}.
    Çıktı: lines (her olayın hazır Türkçe satırı), summary_lines, rule_line."""
    t = _ticker(ticker, core_only=True)
    direction = _expect(expect)
    hs = sorted({int(h) for h in (horizons or [10, 20])})
    if not hs or len(hs) > 4 or hs[0] < 1 or hs[-1] > MAX_HORIZON:
        raise ToolError(f"horizons 1 ile {MAX_HORIZON} arasında en fazla 4 gün sayısı olmalı (ör. [10, 20])")
    pers = _parse_periods(periods)
    s, e = (min(a for a, _ in pers), max(b for _, b in pers)) if pers else _range(start, end)
    top = ceiling()
    f = full_features(t).loc[:top]
    px = _stock(t).loc[:top]
    data = CN.frame(f, px)
    try:
        conditions, pct_notes = CN.resolve_percentiles(conditions, data, s, e)
    except CN.ConditionError as ex:
        raise ToolError(str(ex))
    conds = _compile(conditions, f)
    follow, fails = _follow_rules(then, fail_if, within, fail_days, f)
    try:
        split = _compile([split_by], f)[0] if split_by else None
    except ToolError:                             # kısa ve parametreye özgü (uzun sütun listesi ipucunu boğuyordu)
        raise ToolError(f"split_by '{split_by}' anlaşılamadı: split_by tek bir koşuldur, ör. 'close>sma_200' "
                        "(varsayılan = trend rejimi) ya da 'rsi_14>50'. Dönem ayrımı için periods kullan; emin "
                        "değilsen split_by yazma, varsayılan kullanılır.")
    _impossible(conds, data)
    cond = _condition_mask(data, conds)
    fmask = {lab: CN.mask(cd, data) for lab, cd, _ in follow}
    xmask = {lab: CN.mask(cd, data) for lab, cd in fails.items()}
    split_mask = CN.mask(split, data) if split else None
    c = f["Close"]
    starts = dedupe(cond & ~cond.shift(1, fill_value=False))
    idx = f.index[starts.to_numpy()]
    idx = idx[(idx >= s) & (idx <= e)]
    if pers:                                                  # dönemler arasındaki olaylar özete girmez
        idx = idx[np.any([(idx >= a) & (idx <= b) for a, b in pers], axis=0)]

    xu = _index("XU100")["Close"].reindex(f.index)
    st, reg = states(f), regime(f)
    pos = {d: i for i, d in enumerate(f.index)}
    shown = list(dict.fromkeys(x for cd in conds for x in (cd[0], cd[2]) if not CN._is_num(x) and x != "close"))
    last_i, H = len(f) - 1, hs[-1]
    rows, used_then = [], {}
    for d in idx:
        i = pos[d]
        j = i
        while j < last_i and cond.iloc[j + 1]:
            j += 1
        r = dict(date=str(d.date()), run_end=str(f.index[j].date()), run_days=j - i + 1,
                 close=round(float(c.iloc[i]), 2),
                 values={x: round(float(data[x].iloc[i]), 2) for x in shown},
                 run_range={x: [round(float(data[x].iloc[i:j + 1].min()), 2), round(float(data[x].iloc[i:j + 1].max()), 2)]
                            for x in shown if j > i},
                 bb_upper=round(float(f["bb_upper"].iloc[i]), 2), bb_lower=round(float(f["bb_lower"].iloc[i]), 2),
                 high=round(float(data["high"].iloc[i]), 2), low=round(float(data["low"].iloc[i]), 2),
                 split=None if split_mask is None else bool(split_mask.iloc[i]),
                 trend="yukari" if reg.iloc[i] == "uptrend" else "asagi" if reg.iloc[i] == "downtrend" else "bilinmiyor",
                 st_state=st["st_state"].iloc[i], cloud_pos=st["cloud_pos"].iloc[i],
                 kama_state=st["kama_state"].iloc[i], vol_recent=bool(st["vol_recent"].iloc[i]))
        b, way = i, direction                                  # getirilerin ölçüldüğü gün ve beklenen yön
        if follow:
            b, way = _follow_up(r, follow, fmask, xmask, fails, i, j, within, fail_days, last_i, f.index, c)
            if b is not None and b in used_then:              # aynı takip günü önceki olaya bağlı: bir kez sayılır
                r["then_shared_with"] = used_then[b]
            elif b is not None:
                used_then[b] = r["date"]
        for h in hs:
            ok = b is not None and b + h <= last_i
            fwd = c.iloc[b + h] / c.iloc[b] - 1 if ok else None
            r.update({f"complete_{h}": ok, f"end_date_{h}": str(f.index[b + h].date()) if ok else None,
                      f"close_{h}": round(float(c.iloc[b + h]), 2) if ok else None,
                      f"fwd_{h}_pct": None if fwd is None else round(fwd * 100, 2),
                      f"_raw_{h}": None if fwd is None else fwd * 100,
                      f"exc_{h}_pct": None if fwd is None else round((fwd - (xu.iloc[b + h] / xu.iloc[b] - 1)) * 100, 2),
                      f"success_{h}": None if fwd is None or not way else bool(way * fwd > 0)})
        if b is None:
            r["line"] = _event_line(r, [], direction) + f" {within} işlem günü içinde takip koşulu sağlanmadı."
            rows.append(r)
            continue
        path = c.iloc[b + 1:min(b + H, last_i) + 1]
        if len(path):
            r.update(path_days=len(path), path_max_close=round(float(path.max()), 2),
                     path_max_pct=round((path.max() / c.iloc[b] - 1) * 100, 2), path_max_date=str(path.idxmax().date()),
                     path_min_close=round(float(path.min()), 2),
                     path_min_pct=round((path.min() / c.iloc[b] - 1) * 100, 2), path_min_date=str(path.idxmin().date()))
        r["line"] = _event_line(r, hs, way if follow else direction)
        rows.append(r)

    exp = {1: "yukarı dönüş", -1: "aşağı dönüş"}.get(direction, "")
    if follow:
        exp = "takip yönünde hareket"
    stat_rows = [r for r in rows if not follow or (r.get("then_label") and not r.get("then_shared_with"))]
    summary = _ind_stats(stat_rows, hs)
    summary_lines = [f"Göreli eşik: {n}" for n in pct_notes]
    if follow:
        summary_lines += _follow_lines(rows, follow, fails, hs, exp, within, fail_days)
    period_summary, split_summary = [], []
    for a, b in pers:
        g = [r for r in stat_rows if a <= pd.Timestamp(r["date"]) <= b]
        lab = f"{_tr_date(str(a.date()))} – {_tr_date(str(b.date()))}"
        st_ = _ind_stats(g, hs)
        period_summary.append(dict(period=lab, n_events=len(g), horizons=st_))
        summary_lines += [f"Dönem {lab}: {len(g)} olay"] + _stats_lines(st_, exp, prefix=f"Dönem {lab}, ")
    # Dönemler verildiyse önce dönem satırları, birleşik özet etiketli en sonda (değerlendirme 1 Aralık 2026: model
    # etiketsiz birleşik ortalamayı ilk dönemin satırına yazdı)
    summary_lines += _stats_lines(summary, exp, prefix="Tüm dönemler birlikte, " if pers else "")
    if split:
        for val, word in ((True, "sağlanıyor"), (False, "sağlanmıyor")):
            g = [r for r in stat_rows if r["split"] is val]
            lab = f"olay günü {CN.describe(split)} {word}"
            st_ = _ind_stats(g, hs)
            split_summary.append(dict(group=lab, n_events=len(g), horizons=st_))
            summary_lines += [f"{lab[0].upper() + lab[1:]}: {len(g)} olay"] + _stats_lines(st_, exp, prefix=f"{lab}, ")
    if len(rows) > 1 and direction and not follow:      # karşılaştırma soruları: başarılı / başarısız olay tarihleri
        for h in hs:
            grp = {k: ", ".join(_tr_date(r["date"]) for r in rows if v(r)) or "yok" for k, v in (
                ("başarılı", lambda r: r[f"complete_{h}"] and r[f"success_{h}"]),
                ("başarısız", lambda r: r[f"complete_{h}"] and not r[f"success_{h}"]),
                ("kapanmamış", lambda r: not r[f"complete_{h}"]))}
            summary_lines.append(f"{h} işlem günü sonunda başarılı: {grp['başarılı']}; başarısız: {grp['başarısız']}"
                                 + (f"; penceresi kapanmamış: {grp['kapanmamış']}" if grp["kapanmamış"] != "yok" else ""))
    days = f.index
    meta = dict(ticker=t, start=str(s.date()), end=str(e.date()),
                rule=" ve ".join(CN.describe(cd) for cd in conds) + " (aynı gün)",
                expected_direction=exp or "verilmedi (yalnızca yükselen/düşen sayılır)",
                n_condition_days=int(cond.loc[s:e].sum()), n_events=len(rows),
                event_rule="olay = koşulların art arda sağlandığı günlerin ilki, olaylar arası en az 5 işlem günü; "
                           "run_end/run_days = koşulun kesintisiz sürdüğü son gün / gün sayısı",
                success_note=SUCCESS_NOTE)
    if pct_notes:
        meta["percentile_thresholds"] = pct_notes
    if follow:
        meta.update(then={lab: CN.describe(cd) for lab, cd, _ in follow}, within=within,
                    fail_if={lab: CN.describe(cd) for lab, cd in fails.items()}, fail_days=fail_days,
                    follow_note="getiriler takip koşulunun ilk sağlandığı günden ölçülür; takip koşulu sağlanmayan "
                                "olaylar istatistiğe girmez")
    if rows:
        ago = int(days.searchsorted(e, side="right") - 1 - days.searchsorted(pd.Timestamp(rows[-1]["date"])))
        meta.update(last_event_date=rows[-1]["date"], trading_days_since_last_event=ago,
                    event_in_last_3_trading_days=ago <= 2)
    else:
        meta.update(last_event_date=None, trading_days_since_last_event=None, event_in_last_3_trading_days=False)
    from src.harness.action_rules import rule_line_s6        # harness'ın teknik olay kuralıyla aynı eşikler
    rows = [{k: v for k, v in r.items() if not k.startswith("_raw_")} for r in rows]
    out = dict(meta=meta, events=to_json(rows[-MAX_ROWS:]), summary=summary, summary_lines=summary_lines,
               lines=[r["line"] for r in rows[-MAX_ROWS:]], rule_line=rule_line_s6(dict(meta=meta, summary=summary)),
               split_summary=split_summary)
    if pers:
        out["period_summary"] = period_summary
    return out


def _cond_way(cd: tuple) -> int:
    """Takip koşulunun yönü: 'close>bb_upper' / 'x crosses_above y' yukarı (+1), '<' / crosses_below aşağı (-1)."""
    left, op, right = cd
    up = op in (">", ">=", "crosses_above")
    return (1 if up else -1) * (-1 if CN._is_num(left) else 1)


def _follow_rules(then, fail_if, within, fail_days, f) -> tuple:
    if not then:
        if fail_if:
            raise ToolError("fail_if yalnızca then ile kullanılır")
        return [], {}
    if not isinstance(then, dict) or not 1 <= len(then) <= 4:
        raise ToolError("then {etiket: koşul} olmalı (1-4 koşul), ör. {'yukarı': 'close>bb_upper', "
                        "'aşağı': 'close<bb_lower'}")
    if not 1 <= int(within) <= MAX_HORIZON or not 1 <= int(fail_days) <= MAX_HORIZON:
        raise ToolError(f"within ve fail_days 1 ile {MAX_HORIZON} arasında olmalı")
    follow = [(str(lab), cd, _cond_way(cd)) for lab, cd in zip(then, _compile(list(then.values()), f))]
    bad = [k for k in (fail_if or {}) if k not in then]
    if bad:
        raise ToolError(f"fail_if etiketleri then etiketleriyle aynı olmalı: {bad} then'de yok")
    fails = dict(zip(fail_if, _compile(list(fail_if.values()), f))) if fail_if else {}
    return follow, fails


def _follow_up(r, follow, fmask, xmask, fails, i, j, within, fail_days, last_i, days, c) -> tuple:
    """Olay gününden (i) sonra, serinin son günü (j) + 'within' güne kadar ilk sağlanan takip koşulu (kırılım
    serinin içinde de olabilir); (taban gün, yön)."""
    for k in range(i + 1, min(j + within, last_i) + 1):
        hit = next(((lab, cd, way) for lab, cd, way in follow if fmask[lab].iloc[k]), None)
        if hit is None:
            continue
        lab, cd, way = hit
        r.update(then_label=lab, then_rule=CN.describe(cd), then_date=str(days[k].date()),
                 then_close=round(float(c.iloc[k]), 2), then_days_after=k - i)
        if lab in fails:
            m = next((m for m in range(k + 1, min(k + fail_days, last_i) + 1) if xmask[lab].iloc[m]), None)
            r.update(failed=m is not None if (m is not None or k + fail_days <= last_i) else None,
                     fail_date=str(days[m].date()) if m is not None else None)
        return k, way
    r.update(then_label=None, then_date=None)
    return None, 0


def _follow_lines(rows, follow, fails, hs, exp, within, fail_days) -> list:
    out = []
    none = [r for r in rows if not r.get("then_label")]
    for lab, cd, _ in follow:
        g = [r for r in rows if r.get("then_label") == lab and not r.get("then_shared_with")]
        head = (f"Takip '{lab}' ({CN.describe(cd)}): {len(g)} olay"
                + (f" ({', '.join(_tr_date(r['then_date']) for r in g)})" if g else ""))
        if lab in fails and g:
            bad = [r for r in g if r.get("failed")]
            head += (f"; {fail_days} işlem günü içinde {CN.describe(fails[lab])} olan (yanıltıcı/sahte): {len(bad)}"
                     + (f" ({', '.join(_tr_date(r['fail_date']) for r in bad)})" if bad else ""))
        out.append(head)
        out += _stats_lines(_ind_stats(g, hs), exp, prefix=f"Takip '{lab}', ") if g else []
    shared = [r for r in rows if r.get("then_shared_with")]
    if shared:
        out.append("aynı takip gününe bağlanan olaylar bir kez sayıldı: " + ", ".join(
            f"{_tr_date(r['date'])} → {_tr_date(r['then_date'])} ({_tr_date(r['then_shared_with'])} olayıyla aynı)"
            for r in shared))
    if none:
        out.append(f"takip koşulu sağlanmayan {len(none)} olay istatistiğe katılmadı (seri sonu + {within} işlem günü)")
    return out


def _tr_num(x) -> str:
    return f"{x:.2f}".replace(".", ",")


def _tr_pct(x, signed: bool = False) -> str:
    """12.3 -> '%12,30'; signed: -4.63 -> '-%4,63' (cevaplardaki yazımla aynı)."""
    return ("-" if signed and x < 0 else "") + "%" + _tr_num(abs(x) if signed else x)


def _tr_date(d: str) -> str:
    y, m, g = d.split("-")
    return f"{g}.{m}.{y}"


TR_STATE = {"yukari": "yukarı", "asagi": "aşağı", "ustunde": "üstünde", "altinda": "altında", "icinde": "içinde",
            "yukselen": "yükselen", "dusen": "düşen", "yatay": "yatay"}


def _band_text(r: dict) -> str:
    """Kapanışın ve gün içi fiyatın Bollinger bantlarına göre yeri (her olayda; koşulda bant olmasa da)."""
    c, up, lo = r["close"], r["bb_upper"], r["bb_lower"]
    pos = "üst bandın dışında" if c > up else "alt bandın dışında" if c < lo else "bantların içinde"
    touch = [w for w, ok in (("üst banda", r["high"] >= up), ("alt banda", r["low"] <= lo)) if ok]
    return (f"kapanış {_tr_num(c)} {pos} (üst bant {_tr_num(up)}, alt bant {_tr_num(lo)})"
            + (f", gün içinde {' ve '.join(touch)} dokundu" if touch else ""))


def _event_line(r: dict, hs: list, direction: int) -> str:
    """Olayın modele hazır Türkçe satırı. Yalnızca satırdaki alanları okur, yeni sayı üretmez."""
    multi = r["run_days"] > 1
    head = _tr_date(r["date"]) + (f" ({r['run_days']} işlem günü sürdü, son gün {_tr_date(r['run_end'])})" if multi else "")
    vals = [f"{CN.label(k)} {_tr_num(v)}" + (f" (seri içinde {_tr_num(r['run_range'][k][0])} – "
                                             f"{_tr_num(r['run_range'][k][1])})" if k in r["run_range"] else "")
            for k, v in r["values"].items()]
    parts = [f"{head}: " + "; ".join(vals + [_band_text(r)])]
    exp = {1: "yukarı dönüş", -1: "aşağı dönüş"}.get(direction)
    if r.get("then_label"):
        exp = f"'{r['then_label']}' yönünde hareket"
        t = (f"olaydan {r['then_days_after']} işlem günü sonra ilk takip koşulu '{r['then_label']}' "
             f"({r['then_rule']}): {_tr_date(r['then_date'])}, kapanış {_tr_num(r['then_close'])}; getiriler bu günden")
        if r.get("then_shared_with"):
            t += f"; bu takip günü {_tr_date(r['then_shared_with'])} olayına da bağlı, istatistikte bir kez sayıldı"
        if r.get("failed") is not None:
            t += ("; yanıltıcı (sahte): " + (f"evet, {_tr_date(r['fail_date'])}" if r["failed"] else "hayır"))
        parts.append(t)
    for h in hs:
        if r[f"complete_{h}"]:
            res = (f"beklenen {exp} {'oldu (başarılı)' if r[f'success_{h}'] else 'olmadı (başarısız)'}" if exp else
                   ("yükseldi" if r[f"fwd_{h}_pct"] > 0 else "düştü"))
            parts.append(f"{h} işlem günü sonra ({_tr_date(r[f'end_date_{h}'])}) kapanış {_tr_num(r[f'close_{h}'])}, "
                         f"{_tr_pct(r[f'fwd_{h}_pct'], True)} → {res}; XU100'e göre {_tr_pct(r[f'exc_{h}_pct'], True)}")
        else:
            parts.append(f"{h} işlem günlük pencere analiz tarihinde kapanmadı (sonuç bilinmiyor)")
    if r.get("path_days"):
        parts.append(f"sonraki {r['path_days']} işlem gününde en yüksek kapanış {_tr_num(r['path_max_close'])} "
                     f"({_tr_pct(r['path_max_pct'], True)}, {_tr_date(r['path_max_date'])}), en düşük kapanış "
                     f"{_tr_num(r['path_min_close'])} ({_tr_pct(r['path_min_pct'], True)}, {_tr_date(r['path_min_date'])})")
    trend = {"yukari": "üstünde", "asagi": "altında"}.get(r["trend"], "bilinmiyor")
    parts.append(f"olay günü durum: fiyat SMA200'ün {trend}, Supertrend {TR_STATE.get(r['st_state'], r['st_state'])}, "
                 f"fiyat Ichimoku bulutunun {TR_STATE.get(r['cloud_pos'], r['cloud_pos'])}, KAMA "
                 f"{TR_STATE.get(r['kama_state'], r['kama_state'])}, son 3 günde yüksek hacim "
                 f"{'var' if r['vol_recent'] else 'yok'}")
    return "; ".join(parts) + "."


# RSI uyumsuzluğu (1 Aralık 2026, hocanın 8. sorusu). Kullanıcı kararı: pivot 5 gün, olay günü = onay günü.
DIV_NOTE = ("Pivot tepe (dip): kapanışın önceki ve sonraki 'pivot' işlem gününün tek en yükseği (en düşüğü); pivot ancak "
            "'pivot' gün sonra bilinir, bu yüzden olay günü = onay günü (pivot + 'pivot' işlem günü) ve sonraki getiri onay "
            "günü kapanışından ölçülür (geleceğe bakma yok). Negatif (bearish) uyumsuzluk: ardışık iki pivot tepe arası "
            "5..max_gap işlem günü, ikinci tepenin kapanışı ≥ ilk tepe × (1 - price_tol) (aynı ya da daha yüksek tepe) ve "
            "RSI(14) ikinci tepede en az min_rsi_diff puan daha düşük. Pozitif (bullish): dipler için aynası. success_h: "
            "negatifte h gün sonra kapanış onay günü kapanışından düşük, pozitifte yüksek.")


def _pivots(c: pd.Series, k: int, high: bool) -> list:
    v = c.to_numpy()
    out = []
    for i in range(k, len(v) - k):
        w = v[i - k:i + k + 1]
        ext = w.max() if high else w.min()
        if v[i] == ext and (w == ext).sum() == 1:
            out.append(i)
    return out


@_guarded
def find_rsi_divergence(ticker: str, start: str = None, end: str = None, kind: str = "bearish", pivot: int = 5,
                        min_rsi_diff: float = 2.0, price_tol: float = 0.01, max_gap: int = 60,
                        horizons: list[int] = None) -> dict:
    """RSI(14) uyumsuzluğu adayları. kind='bearish' (negatif: fiyat aynı ya da daha yüksek tepe, RSI daha düşük tepe)
    ya da 'bullish' (pozitif: fiyat aynı ya da daha düşük dip, RSI daha yüksek dip). Tanım parametreleri: pivot (tepe/dip
    penceresi, gün), min_rsi_diff (RSI farkı, puan), price_tol (aynı tepe toleransı, oran), max_gap (iki tepe arası en
    fazla işlem günü). Olay günü = onay günü (pivot gün sonra); horizons: sonraki N işlem günü (varsayılan [20]).
    pivot_lines dönemdeki bütün pivot tepeleri (dipleri) önceki pivotla karşılaştırır: 'Mart 2025 zirvesi uyumsuzluk
    muydu' gibi sorular buradan cevaplanır."""
    t = _ticker(ticker, core_only=True)
    if kind not in ("bearish", "bullish"):
        raise ToolError("kind 'bearish' (negatif) ya da 'bullish' (pozitif) olmalı")
    if not 2 <= int(pivot) <= 20 or not 0 <= float(min_rsi_diff) <= 30 or not 0 <= float(price_tol) <= 0.1 \
            or not 5 <= int(max_gap) <= 250:
        raise ToolError("pivot 2..20, min_rsi_diff 0..30, price_tol 0..0,1, max_gap 5..250 olmalı; soruda tanım "
                        "verilmediyse bu parametreleri hiç yazma (varsayılan: pivot 5, min_rsi_diff 2, price_tol 0,01, "
                        "max_gap 60)")
    hs = sorted({int(h) for h in (horizons or [20])})
    if not hs or len(hs) > 4 or hs[0] < 1 or hs[-1] > MAX_HORIZON:
        raise ToolError(f"horizons 1 ile {MAX_HORIZON} arasında en fazla 4 gün sayısı olmalı")
    k, high, direction = int(pivot), kind == "bearish", -1 if kind == "bearish" else 1
    s, e = _range(start, end)
    top = ceiling()
    f = full_features(t).loc[:top]
    c, rsi, idx = f["Close"], f["rsi_14"], f.index
    xu = _index("XU100")["Close"].reindex(idx)
    piv = [i for i in _pivots(c, k, high) if pd.notna(rsi.iloc[i])]
    word = "tepe" if high else "dip"
    rows, plines = [], []
    for a, b in zip([None] + piv[:-1], piv):
        if not s <= idx[b] <= e:
            continue
        conf = b + k
        pl = f"{_tr_date(str(idx[b].date()))} {word}: kapanış {_tr_num(c.iloc[b])}, RSI {_tr_num(rsi.iloc[b])}"
        if a is None:
            plines.append(pl + "; önceki pivot yok.")
            continue
        gap = b - a
        p_ok = c.iloc[b] >= c.iloc[a] * (1 - float(price_tol)) if high else c.iloc[b] <= c.iloc[a] * (1 + float(price_tol))
        r_ok = rsi.iloc[b] <= rsi.iloc[a] - float(min_rsi_diff) if high else rsi.iloc[b] >= rsi.iloc[a] + float(min_rsi_diff)
        div = bool(p_ok and r_ok and 5 <= gap <= int(max_gap))
        pw = ("aynı ya da daha yüksek" if p_ok else "daha düşük") if high else ("aynı ya da daha düşük" if p_ok else "daha yüksek")
        diff = rsi.iloc[b] - rsi.iloc[a]
        plines.append(pl + f"; önceki {word} {_tr_date(str(idx[a].date()))} (kapanış {_tr_num(c.iloc[a])}, RSI "
                      f"{_tr_num(rsi.iloc[a])}, {gap} işlem günü önce): fiyat {pw}, RSI farkı {_tr_num(diff)} puan → "
                      + ("uyumsuzluk VAR" if div else "uyumsuzluk yok") + ".")
        if not div or conf > len(idx) - 1:
            continue
        r = dict(date=str(idx[conf].date()), pivot_date=str(idx[b].date()), prev_pivot_date=str(idx[a].date()),
                 close=round(float(c.iloc[conf]), 2), pivot_close=round(float(c.iloc[b]), 2),
                 prev_pivot_close=round(float(c.iloc[a]), 2), pivot_rsi=round(float(rsi.iloc[b]), 2),
                 prev_pivot_rsi=round(float(rsi.iloc[a]), 2), gap_days=gap)
        for h in hs:
            ok = conf + h <= len(idx) - 1
            fwd = c.iloc[conf + h] / c.iloc[conf] - 1 if ok else None
            r.update({f"complete_{h}": ok, f"end_date_{h}": str(idx[conf + h].date()) if ok else None,
                      f"close_{h}": round(float(c.iloc[conf + h]), 2) if ok else None,
                      f"fwd_{h}_pct": None if fwd is None else round(fwd * 100, 2),
                      f"_raw_{h}": None if fwd is None else fwd * 100,
                      f"exc_{h}_pct": None if fwd is None else round((fwd - (xu.iloc[conf + h] / xu.iloc[conf] - 1)) * 100, 2),
                      f"success_{h}": None if fwd is None else bool(direction * fwd > 0)})
        exp = "düşüş" if high else "yükseliş"
        r["line"] = (f"Aday: {word}ler {_tr_date(r['prev_pivot_date'])} ({_tr_num(r['prev_pivot_close'])}, RSI "
                     f"{_tr_num(r['prev_pivot_rsi'])}) → {_tr_date(r['pivot_date'])} ({_tr_num(r['pivot_close'])}, RSI "
                     f"{_tr_num(r['pivot_rsi'])}); onay günü {_tr_date(r['date'])}, kapanış {_tr_num(r['close'])}; "
                     + "; ".join(f"{h} işlem günü sonra ({_tr_date(r[f'end_date_{h}'])}) kapanış {_tr_num(r[f'close_{h}'])}, "
                                 f"{_tr_pct(r[f'fwd_{h}_pct'], True)} → beklenen {exp} "
                                 f"{'oldu (başarılı)' if r[f'success_{h}'] else 'olmadı (başarısız)'}; XU100'e göre "
                                 f"{_tr_pct(r[f'exc_{h}_pct'], True)}" if r[f"complete_{h}"] else
                                 f"{h} işlem günlük pencere analiz tarihinde kapanmadı" for h in hs) + ".")
        rows.append(r)
    summary = _ind_stats(rows, hs)
    exp = "aşağı dönüş" if high else "yukarı dönüş"
    meta = dict(ticker=t, start=str(s.date()), end=str(e.date()), kind=kind,
                definition=f"pivot {k} gün, iki {word} arası 5–{int(max_gap)} işlem günü, fiyat toleransı "
                           f"{_tr_pct(float(price_tol) * 100)}, RSI farkı en az {float(min_rsi_diff):g} puan; olay = onay "
                           f"günü (pivot + {k} işlem günü)",
                n_pivots=len(plines), n_events=len(rows), expected_direction=exp, note=DIV_NOTE)
    if rows:
        ago = int(idx.searchsorted(e, side="right") - 1 - idx.searchsorted(pd.Timestamp(rows[-1]["date"])))
        meta.update(last_event_date=rows[-1]["date"], trading_days_since_last_event=ago,
                    event_in_last_3_trading_days=ago <= 2)
    else:
        meta.update(last_event_date=None, trading_days_since_last_event=None, event_in_last_3_trading_days=False)
    rows = [{kk: v for kk, v in r.items() if not kk.startswith("_raw_")} for r in rows]
    from src.harness.action_rules import rule_line_s6
    return dict(meta=meta, events=to_json(rows), summary=summary,
                summary_lines=[f"{meta['definition']}: {len(plines)} {word}, {len(rows)} uyumsuzluk adayı"]
                + _stats_lines(summary, exp), lines=[r["line"] for r in rows], pivot_lines=plines,
                rule_line=rule_line_s6(dict(meta=meta, summary=summary)))


@_guarded
def find_support_resistance(ticker: str, date: str = None, tolerance: float = 0.015) -> dict:
    """Analiz gününde (o güne kadar onaylanmış pivotlardan) en yakın destek/direnç, dokunuş sayısı ve yaş."""
    t = _ticker(ticker, core_only=True)
    if not 0.001 <= float(tolerance) <= 0.1:
        raise ToolError("tolerance 0,001 ile 0,1 arasında olmalı")
    d = _asof(date, "date")
    df = _stock(t).loc[:d]
    sr = sr_features(df, tol=float(tolerance)).iloc[-1]
    close = float(df["Close"].iloc[-1])
    out = {k: sr[k] for k in sr.index}
    out.update(ticker=t, date=str(d.date()), close=close, tolerance=float(tolerance),
               dist_support=(close / out["support"] - 1) if pd.notna(out.get("support")) else None,
               dist_resistance=(out["resistance"] / close - 1) if pd.notna(out.get("resistance")) else None)
    return to_json(out)


# ---------- 6-7: sektör ve takvim ----------
# Türkçe sektör adları (soru Türkçe sorulur). Karşılaştırma büyük/küçük harf ve Türkçe karaktere duyarsız.
SECTOR_ALIASES = {
    "Automotive & Durables": ["otomotiv", "dayanıklı tüketim", "beyaz eşya", "otomotiv ve dayanıklı tüketim"],
    "Banking": ["banka", "bankalar", "bankacılık"],
    "Chemicals & Energy": ["kimya", "petrokimya", "rafineri", "kimya ve enerji"],
    "Construction RE & Utilities": ["inşaat", "gayrimenkul", "gyo", "elektrik", "kamu hizmetleri",
                                    "inşaat gyo ve elektrik"],
    "Healthcare": ["sağlık", "ilaç"],
    "Metals & Mining": ["metal", "demir çelik", "çelik", "madencilik", "maden", "metal ve madencilik"],
    "Other Financials": ["holding", "sigorta", "aracı kurum", "diğer finansal", "holding sigorta ve aracı kurum"],
    "Retail & Consumer": ["perakende", "tüketim", "gıda", "gıda ve içecek"],
    "Tech Telecom & Defense": ["teknoloji", "telekom", "telekomünikasyon", "savunma", "teknoloji telekom ve savunma"],
    "Transportation": ["ulaştırma", "ulaşım", "havayolu", "havacılık"],
}


def _fold(s: str) -> str:
    s = str(s).strip().replace("İ", "i").replace("I", "ı").lower()
    s = re.sub(r"[,&/]+", " ", s)                       # "Teknoloji, telekom ve savunma" = "teknoloji telekom ve savunma"
    return " ".join(s.translate(str.maketrans("çğıöşü", "cgiosu")).split())


def _peer_group(sector: str = None, tickers: list = None) -> tuple:
    """(grup adı, hisseler). tickers verilirse o liste (en az 2 hisse) grup olur; yoksa sektör adı (İngilizce ya da
    Türkçe) çözülür."""
    u = load_universe()
    if tickers:
        members = list(dict.fromkeys(_ticker(t) for t in tickers))
        if len(members) < 2:
            raise ToolError("tickers en az 2 farklı hisse olmalı")
        return (str(sector).strip() if sector else "özel grup: " + ", ".join(members)), members
    if not sector:
        raise ToolError("sector ya da tickers gerekli")
    groups = sorted(u["peer_group"].unique())
    names = {_fold(g): g for g in groups}
    names.update({_fold(a): g for g, al in SECTOR_ALIASES.items() for a in al})
    g = names.get(_fold(sector))
    if g is None:
        raise ToolError(f"bilinmeyen sektör grubu: '{sector}'. Geçerli: {', '.join(groups)} "
                        f"(Türkçe adlar da olur, ör. perakende, banka) ya da tickers=[...] verin")
    return g, u[u["peer_group"] == g]["ticker"].tolist()


@_guarded
def rank_sector_relative_strength(sector: str = None, horizon: int = 10, date: str = None,
                                  tickers: list[str] = None) -> dict:
    """Akran grubu içinde h günlük getiri ve sıra. lag = getiri - kendisi HARİÇ akran ortancası (ana ölçü);
    gap_to_sector_median = getiri - grubun tümünün (kendisi dahil) ortancası. Grup: sector (Türkçe ad da olur)
    ya da tickers=[...] listesi."""
    g, members = _peer_group(sector, tickers)
    if int(horizon) not in (5, 10, 20):
        raise ToolError("horizon 5, 10 ya da 20 olmalı")
    h, d = int(horizon), _asof(date, "date")
    core = load_universe().set_index("ticker")["is_core"]
    ret = pd.Series({m: _stock(m)["Close"].loc[:d].pipe(lambda s: s.iloc[-1] / s.iloc[-1 - h] - 1) for m in members})
    rows = []
    for m in members:
        peers = ret.drop(m)
        lag = ret[m] - peers.median() if len(peers) else None
        rows.append(dict(ticker=m, core=bool(core.loc[m]), ret=ret[m], lag=lag,
                         gap_to_sector_median=ret[m] - ret.median()))
    out = pd.DataFrame(rows).sort_values("ret", ascending=False)
    out["rank"] = range(1, len(out) + 1)
    warn = f"grup küçük ({len(members)} hisse), ortanca zayıf" if len(members) < 3 else ""
    return to_json(dict(sector=g, horizon=h, date=str(d.date()), sector_median=ret.median(),
                        most_behind=out.iloc[-1]["ticker"], members=out.to_dict("records"), warning=warn,
                        note="lag: kendisi hariç akran ortancasına fark (R2 araştırmasıyla aynı tanım). "
                             "gap_to_sector_median: kendisi dahil grup ortancasına fark. Oranlar (0.05 = %5)."))


WEEK_RE = re.compile(r"^([DU.]+)-([DU]+)(\.*)$")
STABLE_P, STABLE_MIN_N = 0.05, 10      # kararlılık kuralı: örneklem içi p < 0,05, dışında aynı yön ve en az 10 gözlem
PATTERN_HELP = ("pattern: 'weekday', 'down_streak:K', 'up_streak:K' (K 1-6) ya da 'week:DDD-UU' (Pzt..Cum 5 gün; "
                "D düşüş, U yükseliş, . fark etmez; tire koşul günlerini sonuç günlerinden ayırır, ör. 'week:D...-U' "
                "Pazartesi düşüş -> Cuma, 'week:D-U...' Pazartesi düşüş -> Salı). Gün dizisi deseni kod yerine Türkçe "
                "tarif olarak da verilebilir: sorudaki gün ve yön ifadesini pattern alanına aynen yaz; araç koda çevirir "
                "ve anladığını çıktıda yazar.")


def _parse_week(pattern: str) -> tuple:
    """'week:DDD-UU' -> (koşul [(gün, D/U)], sonuç [(gün, D/U)]). Gün 0 = Pazartesi."""
    m = WEEK_RE.match(pattern.split(":", 1)[1].replace(" ", "").upper())
    if not m or sum(len(x) for x in m.groups()) != 5 or not set(m.group(1)) - {"."}:
        raise ToolError(PATTERN_HELP)
    k = len(m.group(1))
    return ([(i, c) for i, c in enumerate(m.group(1)) if c != "."],
            [(k + i, c) for i, c in enumerate(m.group(2))])


def _full_weeks(r: pd.Series, valid: pd.Series) -> tuple:
    """Pzt-Cum 5 günü de olan ve hiçbir günü tatil sonrası/deprem olmayan haftalar (satır = haftanın Pazartesi'si,
    sütun 0-4 günlük getiri) ve dışarıda kalan (eksik, tatilli ya da dönem sınırına taşan) hafta sayısı."""
    x = pd.DataFrame({"r": r, "v": valid.reindex(r.index).fillna(False).astype(bool)})
    rows, idx, skipped = [], [], 0
    for _, g in x.groupby(x.index.to_period("W-FRI")):
        if list(g.index.day_of_week) != [0, 1, 2, 3, 4] or not g["v"].all() or g["r"].isna().any():
            skipped += 1
            continue
        rows.append(g["r"].to_numpy())
        idx.append(g.index[0])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=range(5)), skipped


def _week_stats(W: pd.DataFrame, skipped: int, cond: list, out: list) -> dict:
    """Koşul haftalarında sonuç günlerinin toplam getirisi (%) ve diğer haftalarla karşılaştırma."""
    match = lambda i, c: (W[i] < 0) if c == "D" else (W[i] > 0)
    m, hit_all = pd.Series(True, index=W.index), pd.Series(True, index=W.index)
    for i, c in cond:
        m &= match(i, c)
    for i, c in out:
        hit_all &= match(i, c)
    cum = (1 + W[[i for i, _ in out]]).prod(axis=1) - 1
    signs = {c for _, c in out}
    sign = (1 if signs == {"U"} else -1) if len(signs) == 1 else None
    a, b = cum[m], cum[~m]
    res = dict(n_weeks=len(W), excluded_weeks=skipped, n=int(m.sum()),
               full_pattern_count=int((m & hit_all).sum()),
               full_pattern_expected=float(len(W) * np.prod([match(i, c).mean() for i, c in cond + out])) if len(W) else 0.0)
    if len(a):
        res.update(mean=a.mean() * 100, median=a.median() * 100,
                   unconditional=b.mean() * 100 if len(b) else None,
                   diff_pt=(a.mean() - b.mean()) * 100 if len(b) else None,
                   hit_rate=float((sign * a > 0).mean()) if sign else None,
                   all_days_hit_rate=float(hit_all[m].mean()),
                   mean_after_cost=(sign * a.mean() - 2 * COST_ONE_WAY) * 100 if sign else None)
    if len(a) >= 3 and len(b) >= 3:
        res["t"], res["p"] = welch(a, b)
    if len(a) < STABLE_MIN_N:
        res["warning"] = "az gözlem"
    return res


def _stability(i: dict, o: dict) -> dict:
    """Kural: örneklem içinde p < 0,05 VE örneklem dışında aynı yönde fark VE en az 10 gözlem -> 'kararlı'."""
    reasons, p = [], i.get("p")
    if p is None:
        reasons.append("örneklem içinde test yapılamadı (az gözlem)")
    elif p >= STABLE_P:
        reasons.append(f"örneklem içinde anlamlı değil (p={p:.2f})")
    if o.get("n", 0) < STABLE_MIN_N:
        reasons.append(f"örneklem dışında az gözlem ({o.get('n', 0)} < {STABLE_MIN_N})")
    di, do = i.get("diff_pt"), o.get("diff_pt")
    if di is not None and do is not None and np.sign(di) != np.sign(do):
        reasons.append("örneklem dışında fark ters yönde")
    return dict(verdict="kararsız" if reasons else "kararlı", reasons=reasons)


@_guarded
def test_weekday_pattern(ticker: str, pattern: str = "weekday", start: str = None, end: str = None,
                         oos_start: str = None) -> dict:
    """Takvim deseni: haftanın günü, art arda düşüş/yükseliş sonrası ertesi gün ya da hafta içi dizi
    ('week:DDD-UU' = Pzt-Sal-Çar düşüş -> Per+Cum yükseliş). Koşulsuz getiriyle karşılaştırma, Welch t testi,
    maliyet. oos_start verilirse örneklem içi [start, oos_start) ve dışı [oos_start, end] ayrı hesaplanır ve
    kurala göre 'kararlı'/'kararsız' kararı verilir. pattern: 'weekday', 'down_streak:3', 'up_streak:2', 'week:...'."""
    # Türkçe tarif (30 Kasım 2026): model 5 karakterlik konumsal kodu yazamıyor; tarif kurallarla koda çevrilir
    # (src/mcp_server/pattern_tr) ve çıktıda pattern_text + pattern_understood olarak açıkça yazılır.
    pattern_text = understood = None
    if looks_like_text(pattern):
        try:
            code, understood = parse_tr(str(pattern))
        except ValueError as err:
            raise ToolError(f"desen tarifi anlaşılamadı: {err}. {PATTERN_HELP}")
        pattern_text, pattern = str(pattern), code
    cal = _calendar_data()
    if str(ticker).upper() == "PORTFOLIO":
        name, r = "PORTFOLIO", cal["ret"].mean(axis=1)
    else:
        name = _ticker(ticker, core_only=True)
        r = cal["ret"][name]
    s, e = _range(start, end)
    valid = cal["valid"].loc[s:e]
    r = r.loc[s:e]
    if oos_start:
        o = _date(oos_start, "oos_start")
        if not s < o <= e:
            raise ToolError(f"oos_start ({o.date()}) start ({s.date()}) ile end ({e.date()}) arasında olmalı")
        parts = {"in_sample": r.index < o, "out_of_sample": r.index >= o}
    else:
        parts = {"results": np.ones(len(r), dtype=bool)}

    def compare(mask, part):
        rr, vv, mm = r[part], valid[part], mask[part]
        a, b = rr[vv & mm].dropna(), rr[vv & ~mm].dropna()
        if len(a) < 10:
            return dict(n=len(a), warning="az gözlem")
        t, p = welch(a, b)
        half = rr.index[len(rr) // 2]
        f, sn = rr.index < half, rr.index >= half
        diff = lambda h: (rr[vv & mm & h].mean() - rr[vv & ~mm & h].mean()) * 100
        return dict(n=len(a), mean=a.mean() * 100, median=a.median() * 100, unconditional=b.mean() * 100,
                    diff_pt=(a.mean() - b.mean()) * 100, t=t, p=p, first_half_diff=diff(f), second_half_diff=diff(sn),
                    same_sign_halves=bool(np.sign(diff(f)) == np.sign(diff(sn))))

    if pattern == "weekday":
        dow = pd.Series(r.index.day_of_week, index=r.index)
        run = lambda part: {WEEKDAYS[d]: compare(dow == d, part) for d in range(5)}
        tests = 5
    elif str(pattern).lower().startswith("week:"):
        cond, out = _parse_week(pattern)
        desc = lambda xs: ", ".join(f"{WEEKDAYS[i]} {'düşüş' if c == 'D' else 'yükseliş'}" for i, c in xs)
        label = f"koşul: {desc(cond)} -> sonuç: {desc(out)}"
        run = lambda part: {label: _week_stats(*_full_weeks(r[part], valid), cond, out)}
        tests = 1
    else:
        try:
            kind, k = pattern.split(":")
            k = int(k)
            assert kind in ("down_streak", "up_streak") and 1 <= k <= 6
        except (ValueError, AssertionError):
            raise ToolError(PATTERN_HELP)
        sign = (r < 0) if kind == "down_streak" else (r > 0)
        streak = sign.astype(int).groupby((~sign).cumsum()).cumsum()
        run = lambda part: {f"{kind}:{k} sonrası ertesi gün": compare(streak.shift(1) >= k, part)}
        tests = 1
    body = {key: run(part) for key, part in parts.items()}
    if oos_start:
        body["stability"] = {k: _stability(body["in_sample"][k], body["out_of_sample"][k]) for k in body["in_sample"]}
        body["stability_rule"] = (f"kararlı = örneklem içinde p < {STABLE_P} VE örneklem dışında fark aynı yönde VE "
                                  f"en az {STABLE_MIN_N} gözlem; biri tutmazsa kararsız")
    text = dict(pattern_text=pattern_text, pattern_understood=understood) if pattern_text else {}
    return to_json(dict(ticker=name, pattern=pattern, **text, start=str(s.date()), end=str(e.date()),
                        oos_start=str(o.date()) if oos_start else None, **body, tests_in_this_call=tests,
                        note="Getiriler yüzde (1.36 = %1,36). week desenlerinde sonuç = sonuç günlerinin toplam "
                             "getirisi; unconditional = koşulun olmadığı haftalar; full_pattern_expected = günler "
                             "bağımsız olsaydı tam dizinin beklenen sayısı; mean_after_cost = desen yönünde işlem "
                             "(son koşul günü kapanışında gir, son sonuç günü kapanışında çık; D için açığa satış "
                             "varsayımı), gidiş-dönüş maliyet düşülmüş.",
                        warnings=["Çoklu test riski: birçok desen denenirse şansla anlamlı görünen çıkar; R3'te 243 "
                                  "testin yalnızca 18'i düzeltme (Benjamini-Hochberg) sonrası kaldı.",
                                  f"Gidiş-dönüş maliyet ~%{2 * COST_ONE_WAY * 100:.2f}; günlük farklar çoğu zaman "
                                  "bundan küçük."]))


# ---------- 8-9: bilanço ----------
FUND_NOTE = ("Değerler analiz gününde bilinebilenlerdir: enflasyon muhasebesi (TMS 29) uygulayan şirketlerin sonradan "
             "düzeltilmiş 2022/4-2023/3 rakamları ancak yayınlandıkları günden sonra kullanılır; yıllık ve çeyreklik "
             "değişimler aynı birimdeki iki rakamla hesaplanır. TL tutarları analiz gününde görünen son raporun "
             "parasıyla (2022/9 ve öncesi nominal); birimler unit_flow (gelir) ve unit_stock (bilanço) alanlarında, "
             "ör. 'TL@2026-09' Eylül 2026 TL'si. Boş değerlerin nedeni pit_dropped alanında. tercile: açıklama "
             "günündeki sınıf; eşikler bir önceki çeyrekte o güne kadar açıklanmış en az 15 hissenin yıllık net kâr "
             "değişiminin 1/3 ve 2/3 noktaları (sektör içi değil). Tanımlar: FAVÖK = brüt kâr − genel yönetim − "
             "pazarlama − Ar-Ge giderleri + amortisman (şirketlerin açıkladığı tanım); net borç = finansal borç − "
             "nakit − kısa vadeli finansal yatırım; *_ttm son 12 ay; roa ve roe_ttm son 12 ay net kâr / dönem sonu "
             "varlık ve özkaynak; nakit dönüşümü = işletme nakit akışı / FAVÖK. Banka, sigorta, aracı kurum ve KCHOL "
             "(banka konsolide eden holding) için FAVÖK, net borç, likidite ve nakit akışı hesaplanmaz. valuation: F/K = "
             "piyasa değeri / son 12 ay net kâr, PD/DD = piyasa değeri / ana ortaklık özkaynağı, FD/FAVÖK = (piyasa "
             "değeri + net borç + azınlık payları) / son 12 ay FAVÖK; kâr, FAVÖK ve özkaynak analiz gününe kadar "
             "yayınlanmış son TÜFE ile o günün parasına taşınır; pe_reported raporun parasıyla (ekranda görünen); "
             "payda ≤ 0 ise boş.")


@lru_cache(maxsize=1)
def _valuation() -> pd.DataFrame:
    return pd.read_parquet("reports/valuation_daily.parquet")


def _visible_quarters(t: str, d: pd.Timestamp) -> pd.DataFrame:
    """Analiz gününe kadar açıklanmış çeyrekler: o gün bilinebilen değerler (src/data/pit_fundamentals.pit_asof;
    TL tutarları o gün görünen son raporun parasıyla) + açıklama gününde hesaplanan 30 hisse içi sıralama."""
    q = pit_asof(t, d)
    if q.empty:
        return q
    ev = pd.read_parquet("reports/earnings_events.parquet")
    ev = ev.loc[ev["ticker"] == t, ["period_end", "publish_time", "tercile", "financial"]]
    return q.merge(ev, on="period_end", how="left").sort_values("period_end").reset_index(drop=True)


@_guarded
def get_fundamental_metrics(ticker: str, period: str = None, asof: str = None) -> dict:
    """Analiz gününde kamuya açık olan son bilanço (ya da istenen dönem) ve yayın zamanı."""
    t = _ticker(ticker, core_only=True)
    d = _asof(asof)
    q = _visible_quarters(t, d)
    if q.empty:
        raise ToolError(f"{t} için {d.date()} itibarıyla açıklanmış bilanço yok")
    if period:
        p = _date(period, "period")
        q = q[q["period_end"] == p]
        if q.empty:
            raise ToolError(f"{t} {p.date()} dönemi {d.date()} itibarıyla açıklanmamış ya da veride yok")
    r = q.iloc[-1]
    cols = ["period_end", "publish_time", "event_day", "net_income", "revenue", "gross_profit", "op_income", "equity",
            "total_assets", "ni_yoy", "ni_qoq", "roe_q", "leverage", "net_margin", "loss", "tercile", "financial",
            # Adım 1c
            "ebitda", "ebitda_ttm", "revenue_ttm", "ocf_ttm", "fcf_ttm", "net_debt", "roa", "roe_ttm",
            "ebitda_margin_ttm", "ebitda_yoy", "nd_ebitda", "debt_to_equity", "current_ratio", "quick_ratio",
            "cash_conversion",
            "unit_flow", "unit_stock", "pit_dropped"]
    out = {c: r[c] for c in cols if c in r.index}
    # Adım 1d: analiz günündeki değerleme (kâr ve özkaynak o gün yayınlanmış son TÜFE ile o günün parasına taşınmış)
    v = _valuation()
    v = v[(v["ticker"] == t) & (v["date"] <= d)]
    if len(v) and not period:
        last = v.iloc[-1]
        out["valuation"] = {k: last[k] for k in ("date", "market_cap", "pe", "pb", "ev_ebitda", "pe_reported",
                                                 "cpi_month", "val_dropped")}
    out.update(ticker=t, asof=str(d.date()), source="Fintables (elle indirilen Excel), yayın zamanı KAP",
               note="Banka/sigorta/aracı kurumda ciro ve brüt kâr yoktur; ortak ölçüler net kâr, özkaynak, toplam varlık. "
                    + FUND_NOTE)
    return to_json(out)


REACTION_NOTE = ("Tepki (reaction): KAP açıklamasından sonraki ilk işlem günü (event_day, tepki günü) dahil; pencere "
                 "açıklamadan önceki kapanıştan başlar: 1 gün = tepki günü, 5 gün = tepki günü + 4, 20 gün = tepki "
                 "günü + 19 işlem günü. ret = ham getiri, ab_xu100 = hisse - XU100, ab_sector = hisse - aynı akran "
                 "grubundaki diğer hisselerin eşit ağırlıklı ortalaması (yüzde; R4 ile aynı). complete_h false: pencere "
                 "analiz tarihinden sonra kapanır, getiri verilmez ve özete katılmaz; window_end_h pencerenin kapandığı "
                 "gün. ebitda_margin_chg = çeyreklik FAVÖK marjı - geçen yılın aynı çeyreği; deleveraging = geçen yılın "
                 "aynı çeyreğindeki Net Borç/FAVÖK - bugünkü (+ = düştü); nd_ebitda negatifse şirket net nakitte. "
                 "improving = FAVÖK marjı yıllık arttı VE Net Borç/FAVÖK yıllık düştü (R4 §8 ölçüleri); biri "
                 "bilinmiyorsa null. last_quarter: seçilen son çeyrek; trading_days_since_disclosure = tepki gününden "
                 "sonra analiz gününe kadar (dahil) geçen işlem günü.")


def _reaction_summary(rows: list) -> list:
    out = []
    for name, flag in (("iyilesen", True), ("diger", False), ("bilinmiyor", None)):
        g = [r for r in rows if r["improving"] is flag]
        item = dict(group=name, n_quarters=len(g))
        if flag is not None:
            item["horizons"] = []
            for h in REACTION_H:
                done = [r["reaction"] for r in g if r["reaction"][f"complete_{h}"]]
                m = lambda k: float(np.mean([x[k] for x in done if x[k] is not None])) if done else None
                item["horizons"].append(dict(horizon_days=h, n=len(done), mean_ab_xu100_pct=m(f"ab_xu100_{h}_pct"),
                                             mean_ab_sector_pct=m(f"ab_sector_{h}_pct")))
        out.append(item)
    return out


@_guarded
def calculate_fundamental_change(ticker: str, periods: int = 4, asof: str = None, start: str = None,
                                 end: str = None) -> dict:
    """Açıklanmış çeyreklerin çeyreklik/yıllık değişimleri (FAVÖK marjı, Net Borç/FAVÖK, net kâr, ROE...) ve her
    açıklama sonrası 1/5/20 günlük fiyat tepkisi (XU100'e ve sektöre göre). start/end verilirse KAP açıklama
    (tepki) günü bu aralıkta olan bütün çeyrekler, yoksa son 'periods' çeyrek. Yalnızca analiz gününde görünür olanlar;
    penceresi kapanmamış tepki boş kalır. iyileşen / diğer çeyreklerin ortalama tepkisi reaction_summary'de. Her
    çeyrekte momentum: açıklama öncesi 20 işlem günü getirisi, açıklama anındaki RSI ve RSI > 80 günleri;
    last_quarter.line son çeyreğin hazır Türkçe özeti (bilanço etkisi ile süren momentumun ayrımı dahil)."""
    t = _ticker(ticker, core_only=True)
    if not 1 <= int(periods) <= 20:
        raise ToolError("periods 1 ile 20 arasında olmalı")
    d = _asof(asof) if asof else _asof(end, "end")
    q = _visible_quarters(t, d)
    if q.empty:
        raise ToolError(f"{t} için {d.date()} itibarıyla açıklanmış bilanço yok")
    # Değişimler bütün görünür çeyrekler üzerinden (seçilen ilk çeyreğin de önceki çeyreği bilinir)
    q = q.assign(roe_change=q["roe_q"].diff(), margin_change=q["net_margin"].diff() if "net_margin" in q else np.nan)
    if start or end:
        s = _date(start, "start", "2021-11-01")
        e = min(_date(end, "end", d), d)
        if s > e:
            raise ToolError(f"start ({s.date()}) end'den ({e.date()}) sonra olamaz")
        q = q[q["event_day"].between(s, e)]
        selection = f"KAP tepki günü {s.date()} - {e.date()} arasında açıklanan {len(q)} çeyrek"
    else:
        q = q.tail(int(periods))
        selection = f"son {len(q)} çeyrek"
    cols = ["period_end", "publish_time", "event_day", "net_income", "ni_yoy", "ni_qoq", "roe_q", "roe_change",
            "net_margin", "margin_change", "leverage", "loss", "tercile",
            "ebitda", "ebitda_yoy", "ebitda_margin_q", "ebitda_margin_ttm", "ebitda_margin_chg", "nd_ebitda",
            "deleveraging", "current_ratio", "cash_conversion", "roa", "unit_flow", "unit_stock", "pit_dropped"]
    rows = to_json(q[[c for c in cols if c in q]].to_dict("records"))
    for row, (_, r) in zip(rows, q.iterrows()):
        mu, nd = r.get("ebitda_margin_chg"), r.get("deleveraging")
        row["improving"] = None if pd.isna(mu) or pd.isna(nd) else bool(mu > 0 and nd > 0)
        row["reaction"] = to_json(reaction_windows(t, r["event_day"], d))
        row["momentum"] = to_json(_pre_event_context(t, r["event_day"], d))
    summary = _reaction_summary(rows)
    # Son seçilen çeyreğin tazeliği: KAP tepki gününden sonra analiz gününe kadar (dahil) kaç işlem günü geçti.
    # Kural 'son 63 işlem gününde açıklandı' bu sayıya bakar; model takvimden sayamaz (26 Kasım 2026).
    last_q = None
    if rows:
        days = _index("XU100").index
        lr = q.iloc[-1]
        last_q = dict(period_end=rows[-1]["period_end"], event_day=str(lr["event_day"].date()),
                      improving=rows[-1]["improving"],
                      trading_days_since_disclosure=int(((days > lr["event_day"]) & (days <= d)).sum()))
        last_q["line"] = _quarter_line(rows[-1])
    warnings = ["İlişki nedensellik değildir: 'iyi bilanço = fiyat artar' denemez; tepki aynı günkü piyasa ve "
                "sektör haberlerini de içerir."]
    small = [f"{x['group']} {x['n_quarters']}" for x in summary[:2] if x["n_quarters"] < MIN_EVENTS]
    if small:
        warnings.append(f"Az çeyrek ({', '.join(small)} < {MIN_EVENTS}); karşılaştırma yalnızca betimleyici.")
    if "ebitda_margin_q" not in q or q["ebitda_margin_q"].isna().all():
        warnings.append("Bu şirkette FAVÖK ve net borç hesaplanmaz (banka, sigorta, aracı kurum, KCHOL); iyileşme "
                        "ölçüsü yok, net kâr ve ROE değişimine bakın.")
    open_ = [r["period_end"][:10] for r in rows if not r["reaction"]["complete_20"]]
    if open_:
        warnings.append(f"20 günlük penceresi analiz tarihinde henüz kapanmamış çeyrek: {', '.join(open_)} "
                        "(boş bırakıldı, özete katılmadı).")
    return to_json(dict(ticker=t, asof=str(d.date()), selection=selection, quarters=rows, last_quarter=last_q,
                        reaction_summary=summary, warnings=warnings, reaction_note=REACTION_NOTE, note=FUND_NOTE))


MOMENTUM_NOTE = ("Ayrım: tepki günü (1 gün) anormal getirisi bilanço haberine en yakın "
                 "ölçüdür; açıklamadan önceki 20 işlem günü getirisi zaten süren momentumu gösterir; 5 ve 20 günlük "
                 "pencereler bilanço etkisini, süren momentumu ve başka haberleri birlikte içerir, tam ayrıştırılamaz.")


def _pre_event_context(t: str, event_day, upto) -> dict:
    """Bilanço öncesi momentum ve RSI bağlamı (yalnızca 'upto' gününe kadarki veri). pre_20 = tepki gününden önceki
    kapanış / 20 işlem günü önceki kapanış; rsi_before_event = açıklamadan önceki kapanıştaki RSI(14) (açıklama piyasa
    kapandıktan sonra yapılır); rsi_over_80 = öncesindeki 20 ve tepki günü dahil sonraki 20 işlem gününde RSI > 80 günleri."""
    f = full_features(t).loc[:upto]
    if pd.isna(event_day) or pd.Timestamp(event_day) not in f.index:
        return {}
    c, rsi = f["Close"], f["rsi_14"]
    xu = _index("XU100")["Close"].reindex(f.index)
    i = f.index.get_loc(pd.Timestamp(event_day))
    out = dict(rsi_before_event=float(rsi.iloc[i - 1]), rsi_event_day=float(rsi.iloc[i]))
    if i >= 21:
        r = c.iloc[i - 1] / c.iloc[i - 21] - 1
        out.update(pre_20_ret_pct=r * 100, pre_20_ab_xu100_pct=(r - (xu.iloc[i - 1] / xu.iloc[i - 21] - 1)) * 100,
                   pre_20_start=str(f.index[i - 21].date()))
    for k, (a, b) in (("pre_20", (max(i - 20, 0), i - 1)), ("post_20", (i, min(i + 19, len(f) - 1)))):
        w = rsi.iloc[a:b + 1]
        hot = w[w > 80]
        out[f"rsi_over_80_days_{k}"] = int(len(hot))
        out[f"rsi_over_80_first_{k}"] = str(hot.index[0].date()) if len(hot) else None
        out[f"rsi_over_80_last_{k}"] = str(hot.index[-1].date()) if len(hot) else None
        out[f"rsi_max_{k}"] = float(w.max())
    out["post_20_complete"] = i + 19 <= len(f) - 1
    return out


def _quarter_line(row: dict) -> str:
    """Son çeyreğin hazır Türkçe satırı (tepki + açıklama öncesi momentum + RSI). Yeni sayı üretmez."""
    rx, m = row.get("reaction") or {}, row.get("momentum") or {}
    pe = str(row["period_end"])[:7].replace("-", "/")
    pt = str(row.get("publish_time") or "")
    parts = [f"{pe} bilançosu KAP'ta {_tr_date(pt[:10])} {pt[11:16]} açıklandı (tepki günü {_tr_date(str(row['event_day'])[:10])})"]
    hs = [h for h in (1, 5, 20) if rx.get(f"complete_{h}")]
    if hs:
        parts.append(f"ham getiri {'/'.join(map(str, hs))} gün: " + " / ".join(_tr_pct(rx[f'ret_{h}_pct'], True) for h in hs)
                     + "; XU100'e göre anormal: " + " / ".join(_tr_pct(rx[f'ab_xu100_{h}_pct'], True) for h in hs))
    if "pre_20_ret_pct" in m:
        parts.append(f"açıklamadan önceki 20 işlem günü getirisi {_tr_pct(m['pre_20_ret_pct'], True)} (XU100'e göre "
                     f"{_tr_pct(m['pre_20_ab_xu100_pct'], True)})")
    if m:
        parts.append(f"RSI(14) açıklamadan önceki kapanışta {_tr_num(m['rsi_before_event'])}, tepki günü "
                     f"{_tr_num(m['rsi_event_day'])}")
        for k, lab in (("pre_20", "açıklamadan önceki 20 işlem gününde"), ("post_20", "tepki günü dahil sonraki 20 işlem gününde")):
            n = m[f"rsi_over_80_days_{k}"]
            parts.append(f"{lab} RSI > 80 olan gün {n}" + (f" ({_tr_date(m[f'rsi_over_80_first_{k}'])} – "
                                                          f"{_tr_date(m[f'rsi_over_80_last_{k}'])})" if n else "")
                         + f", en yüksek RSI {_tr_num(m[f'rsi_max_{k}'])}")
    return "; ".join(parts) + ". " + MOMENTUM_NOTE


# ---------- 10-12: makro, haber, konuşma ----------
DAILY_MAX = 60        # bundan uzun aralıkta ay sonu satırları döner (özet her zaman var)


def _macro_summary(df: pd.DataFrame) -> dict:
    """Dönem özeti: kur başı/sonu ve değişim, ay ay kur yönü, TCMB kararları, TÜFE ve Fed (yayın günlerine göre)."""
    a, b = df.iloc[0], df.iloc[-1]
    usd_m = monthly_changes(df["usdtry"])
    fed = df[df["fed_lower"].diff().fillna(0) != 0]
    fmt = lambda r: f"{r['fed_lower']:.2f}-{r['fed_upper']:.2f}"
    return dict(
        start=str(df.index[0].date()), end=str(df.index[-1].date()),
        usdtry=dict(start=a["usdtry"], end=b["usdtry"], change_pct=(b["usdtry"] / a["usdtry"] - 1) * 100,
                    months_up=int((usd_m > 0).sum()), months_down=int((usd_m < 0).sum())),
        eurtry=dict(start=a["eurtry"], end=b["eurtry"], change_pct=(b["eurtry"] / a["eurtry"] - 1) * 100),
        policy_rate=dict(start=a["policy_rate"], end=b["policy_rate"],
                         decisions=[dict(date=str(d.date()), change_pt=r["rate_change"], new_rate=r["policy_rate"])
                                    for d, r in df[df["rate_change"] != 0].iterrows()]),
        cpi_yoy=dict(start=a["cpi_yoy"], start_month=a["cpi_month"], end=b["cpi_yoy"], end_month=b["cpi_month"]),
        real_rate_end=b["real_rate"],
        fed_range=dict(start=fmt(a), end=fmt(b), changes=[dict(date=str(d.date()), new_range=fmt(r))
                                                          for d, r in fed.iterrows()]))


@_guarded
def get_macro_context(start: str = None, end: str = None, ticker: str = None) -> dict:
    """Kur, TCMB politika faizi, TÜFE ve Fed aralığı; her gün yalnızca o gün yayınlanmış değerler. Her zaman dönem
    özeti (başı/sonu, TCMB kararları, Fed değişiklikleri); 60 işlem gününden uzun aralıkta ay sonu satırları.
    ticker verilirse fx_relation: hissenin USD/TRY ile geçmiş ilişkisi (günlük beta ve kurun hızlı arttığı aylar)."""
    s, e = _range(start, end)
    df = _macro(s, e)
    t = _ticker(ticker) if ticker else None
    meta = dict(source="TCMB EVDS (USD/TRY, EUR/TRY, politika faizi, TÜFE), Federal Reserve (hedef aralık)",
                publication=f"TÜFE izleyen ayın {CPI_RELEASE_DAY}'ünde görünür; kur ve faiz kendi gününde; "
                            "Fed kararı ertesi gün görünür",
                frequency="günlük" if len(df) <= DAILY_MAX else "ay sonu (son ay kısmi olabilir)",
                note="Kur değişimleri ve oranlar yüzde; cpi_yoy yıllık TÜFE %, policy_rate %, real_rate = politika faizi "
                     "- yıllık TÜFE.")
    rows = df if len(df) <= DAILY_MAX else df.groupby(df.index.to_period("M")).tail(1)
    out = dict(meta=meta, summary=to_json(_macro_summary(df)), **_rows(rows))
    if t:
        rel = fx_relation(_stock(t)["Close"].loc[s:e], _index("XU100")["Close"].loc[s:e], df["usdtry"])
        out["fx_relation"] = to_json(dict(ticker=t, **rel))
        out["fx_note"] = ("daily.excess_vs_xu100.beta: USD/TRY %1 arttığı gün hissenin XU100'e göre ortalama farkı "
                          "(puan); p Newey-West (5 gecikme), R5 ile aynı yöntem. monthly: USD/TRY'nin dönem medyanından "
                          "hızlı arttığı aylar (fast_fx_months) ile diğer aylar. TL dönemde çoğu ay değer kaybettiyse "
                          "'kur yükseliyor' koşulu neredeyse her zaman doğrudur; tek başına bilgi taşımaz. Geçmiş ilişki "
                          "nedensellik ya da gelecek getiri garantisi değildir; şirketin ihracat payı bu veride yoktur.")
    return out


@_guarded
def get_news_events(ticker: str = None, topic: str = None, start: str = None, end: str = None,
                    asof: str = None) -> dict:
    """KAP ve RSS haber olayları (yalnızca başlık/özet, kaynak bağlantısı ve zaman)."""
    t = _ticker(ticker, core_only=True) if ticker else None
    if topic and topic not in CATEGORY_RULES and topic != "diger":
        raise ToolError(f"bilinmeyen konu: '{topic}'. Geçerli: {', '.join(list(CATEGORY_RULES) + ['diger'])}")
    s = _date(start, "start", "2021-11-01")
    if _active_ceiling() is None:
        e = _date(end, "end", pd.Timestamp.today().normalize())
        a = _asof(asof) if asof else None
    else:                                   # tavan varsa: en geç tavan günü, yalnızca o gün kapanışında bilinenler
        top = ceiling()
        e = _date(end, "end", top)
        if e > top:
            _note(f"istenen 'end' analiz tarihinden sonraydı; {top.date()} tarihine kırpıldı")
            e = top
        a = _asof(asof) if asof else top
    n = _news_query(load_news_events(), ticker=t, topic=topic, start=s, end=e, asof=a)
    total = len(n)
    n = n.tail(MAX_NEWS)
    cols = ["source", "publish_time", "event_day", "ticker", "scope", "category", "categories", "title", "summary", "url"]
    return to_json(dict(n_total=total, n_returned=len(n), events=n[cols].to_dict("records"),
                        note="Haber bağlamdır; sayısal veri yerine geçmez. Kaynak ve zaman her kayıtta.",
                        warning="haber kapsamı seyrek" if total < 3 else ""))


@_guarded
def get_speech_features(source_id: str = None) -> dict:
    """Konuşma kaynağının konu, duruş, belirsizlik ve doğrulanmış/doğrulanmamış iddiaları. source_id yoksa liste."""
    sp = load_speech_features()
    visible = list(SOURCES)
    if _active_ceiling() is not None:       # analiz tarihinde henüz bilinmeyen kaynak hiç yokmuş gibi davranılır
        known = set(sp.loc[speech_known_day(sp) <= ceiling(), "source_id"])
        visible = [k for k in SOURCES if k in known]
    if not source_id:
        return dict(sources=[dict(source_id=k, speaker=SOURCES[k]["speaker"], publish_time=SOURCES[k]["publish_time"],
                                  kind=SOURCES[k]["kind"]) for k in visible])
    if source_id not in visible:
        raise ToolError(f"bilinmeyen konuşma kaynağı: '{source_id}'. Geçerli: {', '.join(visible) or '(yok)'}")
    return to_json(_speech(sp, source_id))


# ---------- 13-15: backtest, kalite, kanıt ----------
@_guarded
def run_backtest(strategy: str, start: str = None, end: str = None, cost: float = COST_ONE_WAY,
                 sector: str = None, tickers: list[str] = None, ticker: str = None, lookback: int = 20,
                 threshold: float = None, conditions: list[str] = None, hold_days: int = 10,
                 oos_start: str = None) -> dict:
    """Strateji varyantının dönem performansı (sinyal 1 gün kaydırılır, maliyet dahil) ve işlem özeti.
    strategy='catch_up': akran grubunda (sector ya da tickers) geçmiş geride kalmaların 5/10/20 günde kapanıp
    kapanmadığı; ticker = incelenen hisse (verilmezse en geride olan), threshold verilmezse hissenin bugünkü farkı.
    strategy='indicator_rule': tek hissede al-sat kuralı testi ('... ise al, N gün sonra sat'): ticker, conditions
    (find_indicator_events ile aynı koşul dili, ör. ['close<bb_lower', 'rsi_14<30']), hold_days (N), oos_start
    (örneklem dışının ilk günü; start..oos_start öncesi örneklem içi, oos_start..end örneklem dışı; verilmezse tek
    dönem). Her dönem için işlem sayısı, kazanma oranı, maliyet sonrası toplam getiri ve al-tut getirisi; lines ve
    rule_line hazır Türkçe satırlar."""
    variants = _variants()
    if strategy not in ("catch_up", "indicator_rule") and strategy not in variants:
        raise ToolError(f"bilinmeyen strateji: '{strategy}'. Geçerli: "
                        f"{', '.join(list(variants) + ['catch_up', 'indicator_rule'])}")
    if not 0 <= float(cost) <= 0.01:
        raise ToolError("cost (tek yön) 0 ile 0,01 arasında olmalı")
    if strategy == "catch_up":
        return _catch_up(start, end, float(cost), sector, tickers, ticker, int(lookback), threshold)
    if strategy == "indicator_rule":
        return _indicator_rule(ticker, start, end, float(cost), conditions, int(hold_days), oos_start)
    if conditions or oos_start is not None or int(hold_days) != 10:
        raise ToolError("conditions, hold_days ve oos_start yalnızca strategy='indicator_rule' için")
    if sector or tickers or ticker or threshold is not None or int(lookback) != 20:
        raise ToolError("sector, tickers, ticker, lookback ve threshold yalnızca strategy='catch_up' için")
    s, e = _range(start, end)
    ret = load_returns().iloc[WARMUP:].loc[s:e]
    if len(ret) < 20:
        raise ToolError(f"backtest için en az 20 işlem günü gerekli (ısınma sonrası ilk gün {load_returns().index[WARMUP].date()})")
    w = variants[strategy].reindex(ret.index)
    bt = _engine_backtest(w, ret, cost=float(cost))
    bm = benchmarks(ret)
    trades = trade_log(w, ret, cost=float(cost))
    perf = calculate_performance(bt, bm["esit_agirlik"], sector_neutral(w, ret), trades)
    perf["xu100_getiri"] = float((1 + bm["xu100"].fillna(0)).prod() - 1)
    perf["xu100_farki"] = perf["toplam_getiri"] - perf["xu100_getiri"]          # model hesaplamasın, araç hesaplar
    perf["esit_agirlik_getiri"], perf["esit_agirlik_farki"] = perf.pop("kiyas_getiri"), perf.pop("fark")
    last = w.iloc[-1]
    recent = trades.tail(10).assign(entry=lambda d: d["entry"].dt.strftime("%Y-%m-%d"),
                                    exit=lambda d: d["exit"].dt.strftime("%Y-%m-%d"))
    return to_json(dict(strategy=strategy, start=str(ret.index[0].date()), end=str(ret.index[-1].date()),
                        cost_one_way=float(cost), performance=perf,
                        last_positions=last[last > 0].round(4).to_dict(), recent_trades=recent.to_dict("records"),
                        note="Sinyal t kapanışında, işlem t+1 getirisine uygulanır; universe 30 çekirdek hisse. "
                             "Getiriler oran (2.41 = %241). esit_agirlik = 30 hissenin eşit ağırlıklı al-tut kıyası. "
                             "sektor_kiyas = stratejinin sektör ağırlıklarıyla, sektör içinde eşit ağırlıklı kıyas "
                             "(fark = sektör içi hisse seçimi). islem_* = kapanmış işlemler (giriş-çıkış, maliyet dahil)."))


MAX_FP_ROWS = 20


INDICATOR_RULE_NOTE = ("Kural testi (1 Aralık 2026): verimizde açılış fiyatı yok; 'ertesi gün açılışta al' yerine sinyal "
                       "gününden sonraki ilk işlem gününün KAPANIŞINDAN alınır, hold_days işlem günü sonraki kapanışta "
                       "satılır. Pozisyon açıkken gelen sinyal yok sayılır. Maliyet her yönde cost (gidiş-dönüş 2 × cost). "
                       "Toplam getiri işlemlerin bileşik net getirisi; al-tut = dönemin ilk işlem günü kapanışından son "
                       "kapanışa (maliyetsiz). Bir işlem, girişi dönem içindeyse o döneme sayılır; çıkışı analiz "
                       "tarihini aşan işlem açılmaz.")


def _indicator_rule(ticker, start, end, cost, conditions, hold, oos_start) -> dict:
    """run_backtest(strategy='indicator_rule') gövdesi: tek hisse, sabit elde tutma, örneklem içi / dışı."""
    if not ticker:
        raise ToolError("strategy='indicator_rule' için ticker gerekli")
    t = _ticker(ticker, core_only=True)
    if not 1 <= hold <= MAX_HORIZON:
        raise ToolError(f"hold_days 1 ile {MAX_HORIZON} arasında olmalı")
    s, e = _range(start, end)
    o = _date(oos_start, "oos_start") if oos_start else None
    if o is not None and not s < o <= e:
        raise ToolError(f"oos_start ({o.date()}) start ile end arasında olmalı")
    top = ceiling()
    f, px = full_features(t).loc[:top], _stock(t).loc[:top]
    conds = _compile(conditions, f)
    cond = _condition_mask(CN.frame(f, px), conds)
    rule = [CN.describe(cd) for cd in conds]
    c, idx = f["Close"], f.index
    samples = [("örneklem içi", s, o - pd.Timedelta(days=1)), ("örneklem dışı", o, e)] if o is not None else \
        [("tüm dönem", s, e)]
    res = []
    for name, a, b in samples:
        i, last = idx.searchsorted(a), idx.searchsorted(b, side="right") - 1
        trades = []
        while i <= last:
            ent, ext = i + 1, i + 1 + hold
            if cond.iloc[i] and ent <= last and ext <= len(idx) - 1:
                g = c.iloc[ext] / c.iloc[ent] - 1
                net = (1 + g) * (1 - cost) ** 2 - 1
                trades.append(dict(signal=str(idx[i].date()), entry=str(idx[ent].date()), exit=str(idx[ext].date()),
                                   entry_close=round(float(c.iloc[ent]), 2), exit_close=round(float(c.iloc[ext]), 2),
                                   gross_pct=round(g * 100, 2), net_pct=round(net * 100, 2)))
                i = ext + 1
            else:
                i += 1
        w = c.loc[a:b]
        nets = [x["net_pct"] / 100 for x in trades]
        bh = float(w.iloc[-1] / w.iloc[0] - 1) * 100 if len(w) > 1 else None
        tot = (float(np.prod([1 + x for x in nets])) - 1) * 100 if trades else 0.0
        r = dict(sample=name, start=str(w.index[0].date()), end=str(w.index[-1].date()),
                 n_signal_days=int(cond.loc[a:b].sum()), n_trades=len(trades),
                 wins=sum(x > 0 for x in nets), win_rate=round(sum(x > 0 for x in nets) / len(nets), 4) if nets else None,
                 total_net_pct=round(tot, 2), mean_net_pct=round(float(np.mean(nets)) * 100, 2) if nets else None,
                 buy_hold_pct=None if bh is None else round(bh, 2),
                 vs_buy_hold_pct=None if bh is None else round(tot - bh, 2), trades=trades)
        r["line"] = (f"{r['sample'].capitalize()} ({_tr_date(r['start'])} – {_tr_date(r['end'])}): {r['n_trades']} işlem"
                     + (f", kazanan {r['wins']} (kazanma oranı {_tr_pct(r['win_rate'] * 100)}), maliyet sonrası toplam "
                        f"{_tr_pct(r['total_net_pct'], True)}" if trades else ", kural hiç işlem üretmedi")
                     + (f"; al-tut {_tr_pct(r['buy_hold_pct'], True)}" if bh is not None else "")
                     + (" (işlemler: " + "; ".join(f"{_tr_date(x['entry'])} al {_tr_num(x['entry_close'])} → "
                                                   f"{_tr_date(x['exit'])} sat {_tr_num(x['exit_close'])}, net "
                                                   f"{_tr_pct(x['net_pct'], True)}" for x in trades) + ")" if trades else ""))
        res.append(r)
    from src.harness.action_rules import rule_line_s7
    out = dict(strategy="indicator_rule", ticker=t, rule=" ve ".join(rule) + f"; {hold} işlem günü tut",
               cost_one_way=cost, samples=res, lines=[r["line"] for r in res], note=INDICATOR_RULE_NOTE)
    out["rule_line"] = rule_line_s7(to_json(out))
    return to_json(out)


def _catch_up(start, end, cost, sector, tickers, ticker, lookback, threshold) -> dict:
    """run_backtest(strategy='catch_up') gövdesi. Olay tanımı ve sonuç: src/events/sector_catchup.catchup_history."""
    if lookback not in (5, 10, 20):
        raise ToolError("lookback 5, 10 ya da 20 olmalı")
    g, members = _peer_group(sector, tickers)
    s, e = _range(start, end)
    panel = pd.DataFrame({m: _stock(m)["Close"] for m in members}).loc[:e]
    lag_now = sector_lag(panel, {"grup": members}, lookback).iloc[-1]
    focus = _ticker(ticker) if ticker else lag_now.idxmin()
    if focus not in members:
        raise ToolError(f"ticker '{focus}' grupta yok: {', '.join(members)}")
    if threshold is None:
        if not lag_now[focus] < 0:
            raise ToolError(f"{focus} {e.date()} itibarıyla akranlarının gerisinde değil "
                            f"(fark {lag_now[focus]:+.4f}); threshold verin")
        thr, thr_src = float(-lag_now[focus]), "hissenin bugünkü farkı"
    else:
        thr, thr_src = float(threshold), "istekte verilen"
        if not 0.005 <= thr <= 0.5:
            raise ToolError("threshold 0,005 ile 0,5 arasında olmalı (oran; 0.10 = 10 puan geride)")
    ev = catchup_history(panel, lookback, thr, s, e)
    quake = int(ev["quake"].sum())
    ev = ev[~ev["quake"]]
    rt = 2 * cost

    def scope(x):
        out = dict(n_events=int(len(x)), by_horizon=catchup_summary(x, cost_round_trip=rt))
        done = x["rel_20"].dropna()
        out["false_positive_rate_20"] = float((done <= 0).mean()) if len(done) else None
        fp = x[x["rel_20"] <= 0]
        out["n_false_positives"] = int(len(fp))           # liste kısaltılsa da sayı açık (soru modu bulgusu)
        out["false_positives"] = to_json(fp.assign(date=pd.to_datetime(fp["date"]).dt.strftime("%Y-%m-%d"))
                                         [["date", "ticker", "lag", "rel_20"]].tail(MAX_FP_ROWS).to_dict("records"))
        if len(fp) > MAX_FP_ROWS:
            out["false_positives_note"] = f"{len(fp)} yanlış pozitiften son {MAX_FP_ROWS} tanesi"
        return out

    stock, group = scope(ev[ev["ticker"] == focus]), scope(ev)
    warnings = [f"{name}: yalnızca {x['n_events']} olay (< {MIN_EVENTS}); sonuç zayıf"
                for name, x in (("hisse", stock), ("grup", group)) if x["n_events"] < MIN_EVENTS]
    if quake:
        warnings.append(f"Şubat 2023 deprem penceresindeki {quake} olay istatistik dışı (R2 ile aynı)")
    return to_json(dict(
        strategy="catch_up", sector=g, members=members, start=str(s.date()), end=str(e.date()), ticker=focus,
        lookback=lookback, current_lag=float(lag_now[focus]), threshold=thr, threshold_source=thr_src,
        cost_one_way=cost, stock=stock, group=group, warnings=warnings,
        note=(f"Olay: {lookback} günlük getiri - kendisi hariç akran ortancası ilk kez -threshold ya da altına "
              "indiği gün (aynı hissede en az 10 gün arayla). rel_h: olay günü kapanışından h gün sonrasına "
              "hisse getirisi - kendisi hariç akran ortancası. hit_rate: rel_h > 0 (akranlarını geçti); "
              "full_close_rate: rel_h olay günündeki farkı tamamen kapattı; yanlış pozitif: 20 gün sonra hâlâ "
              "geride (rel_20 <= 0). n_incomplete: penceresi analiz tarihini aştığı için henüz bilinmeyen ve "
              "istatistiğe katılmayan olaylar. mean_rel_after_cost: gidiş-dönüş maliyet düşülmüş. Oranlar "
              "(0.05 = 5 puan). Geçmiş sonuç gelecek garantisi değildir.")))


@_guarded
def check_data_quality(ticker: str, asof: str = None) -> dict:
    """Analiz paketi için kalite kapısı: kesin engeller, güvensiz durumlar, yumuşak uyarılar."""
    t = str(ticker or "").strip().upper()
    d = _asof(asof)
    r = run_analysis(t, d)
    return to_json(dict(ticker=t, asof=str(d.date()), **r["gate"]))


@_guarded
def build_evidence_bundle(ticker: str = None, asof: str = None, analysis_id: str = None) -> dict:
    """Tam gözlem seti + committed evidence + kurallı eylem + kapı. analysis_id verilirse günlükten okunur."""
    if analysis_id:
        try:
            a = load_analysis(analysis_id)
        except ValueError as e:
            raise ToolError(str(e))
        if _active_ceiling() is not None and pd.Timestamp(a["asof"]) > ceiling():
            raise ToolError("bu analiz kaydı analiz tarihinden sonraki bir güne ait; o tarihte yoktu")
        return to_json(dict(analysis_id=analysis_id, ticker=a["ticker"], asof=a["asof"], action=a["action"],
                            secondary=a["secondary"], gate=a["gate"], committed=a["committed"],
                            observed=a["observed"], from_log=True))
    t = _ticker(ticker, core_only=True)
    d = _asof(asof)
    r = run_analysis(t, d)
    return to_json(dict(ticker=t, asof=str(d.date()), action=r["action"], secondary=r["secondary"], gate=r["gate"],
                        committed=r["committed"], observed=r["observed"], history=r["history"],
                        backtest=r["backtest"], warning=r["warning"], from_log=False))


# Fiyat hareketi analizi (2 Aralık 2026, kullanıcı kararı; hocanın 4. sorusu 'Nisan–Mayıs'taki sert yükselişi analiz et,
# sektörel mi şirkete özgü mü, akran ve endekse göre anormal getiri'). Genel: herhangi bir hisse, pencere ve akran.
# Sektörel / şirkete özgü ayrımı (belgelenmiş kural, hisse getirisine göre): sektör (akran ortancası) farkı hisse
# hareketinin 1/3'ünden küçük ve aynı yöndeyse 'büyük ölçüde sektörel'; 2/3'ünden büyük ya da sektör ters yöndeyse
# 'büyük ölçüde şirkete özgü'; arası 'karma'. Nedensellik değildir.
MOVE_MODES = ("rise", "fall", "calendar")


def _move_bounds(c: pd.Series, mode: str) -> tuple:
    """rise: penceredeki en büyük dip→sonraki zirve yükselişi; fall: en büyük zirve→sonraki dip düşüşü (pencerenin
    tek en düşük/en yüksek günü değil: o gün pencerenin başındaysa hareket görünmez); calendar: ilk ve son gün."""
    if mode == "calendar":
        return c.index[0], c.index[-1]
    if mode == "rise":
        base = c.cummin()
        end = (c / base).idxmax()
        start = c.loc[:end].idxmin()
    else:
        base = c.cummax()
        end = (c / base).idxmin()
        start = c.loc[:end].idxmax()
    if start == end:                       # pencerede o yönde hareket yok: takvim penceresi
        return c.index[0], c.index[-1]
    return start, end


@_guarded
def analyze_price_move(ticker: str, start: str, end: str, peers: list[str] = None, mode: str = "rise") -> dict:
    """Bir penceredeki fiyat hareketinin analizi ve akran/endeks karşılaştırması. mode='rise': pencerede dipten
    zirveye yükseliş ('sert yükseliş'), 'fall': zirveden dibe düşüş, 'calendar': pencerenin ilk ve son günü. Çıktı:
    hareket oranı ve süresi (işlem günü), RSI(14) (hareket sonunda / en yüksek-en düşük, >70 ve >80 gün sayısı),
    Bollinger konumu (%B, üst bant üstü / alt bant altı kapanış günleri), hacmin 20 günlük ortalamaya oranı (sonda /
    ortalama / en yüksek); AYNI TARİHLERDE akranların (peers; verilmezse aynı sektör) ve XU100'ün getirisi, hissenin
    sektöre (akran ortancası) ve endekse göre anormal getirisi (puan farkı), 'sektörel mi şirkete özgü mü' satırı.
    Ay adıyla verilen pencere ayların tamamıdır ('Ocak–Şubat 2025' -> 2025-01-01..2025-02-28)."""
    t = _ticker(ticker, core_only=True)
    if mode not in MOVE_MODES:
        raise ToolError(f"mode {', '.join(MOVE_MODES)} olmalı ('sert yükseliş' -> rise, 'düşüş' -> fall)")
    s, e = _range(start, end)
    f = full_features(t).loc[:ceiling()]
    w = f.loc[s:e]
    if len(w) < 3:
        raise ToolError("pencerede en az 3 işlem günü olmalı")
    a, b = _move_bounds(w["Close"], mode)
    seg = f.loc[a:b]
    ret = float(seg["Close"].iloc[-1] / seg["Close"].iloc[0] - 1)
    n_days = len(seg) - 1
    u = load_universe()
    if peers:
        plist = [_ticker(p, core_only=True) for p in peers if str(p).strip().upper() != t]
        basis = "verilen akranlar"
    else:
        row = u[u["ticker"] == t].iloc[0]
        same = u[(u["sector_pdf"] == row["sector_pdf"]) & (u["is_core"] == 1) & (u["ticker"] != t)]["ticker"].tolist()
        basis = f"aynı sektör ({row['sector_pdf']})"
        if not same:
            same = u[(u["peer_group"] == row["peer_group"]) & (u["is_core"] == 1) & (u["ticker"] != t)]["ticker"].tolist()
            basis = f"aynı akran grubu ({row['peer_group']})"
        plist = same
    if not plist:
        raise ToolError("karşılaştırılacak akran yok; peers ile hisse kodu verin")

    def _r(series) -> float:
        x = series.reindex(seg.index).ffill()
        return float(x.iloc[-1] / x.iloc[0] - 1)

    raw = {p: _r(_stock(p)["Close"]) * 100 for p in plist}               # farklar yuvarlanmamış değerlerden
    peer_ret = {p: round(v, 2) for p, v in raw.items()}
    sector_raw, xu_raw = float(np.median(list(raw.values()))), _r(_index("XU100")["Close"]) * 100
    sector, xu, r100 = round(sector_raw, 2), round(xu_raw, 2), round(ret * 100, 2)
    abn_sector, abn_index = round(ret * 100 - sector_raw, 2), round(ret * 100 - xu_raw, 2)
    if r100 == 0:
        verdict = "hareket yok"
    elif np.sign(sector) != np.sign(r100):
        verdict = "büyük ölçüde şirkete özgü (sektör ters yönde)"
    else:
        share = abs(abn_sector) / abs(r100)
        verdict = ("büyük ölçüde sektörel" if share < 1 / 3 else "büyük ölçüde şirkete özgü" if share > 2 / 3
                   else "karma (sektör + şirkete özgü)")
    rsi, vr = seg["rsi_14"], seg["vol_ratio_20"]
    pctb = seg["bb_pctb"].iloc[-1]
    move = dict(start_date=str(a.date()), start_close=round(float(seg["Close"].iloc[0]), 2),
                end_date=str(b.date()), end_close=round(float(seg["Close"].iloc[-1]), 2),
                return_pct=r100, trading_days=n_days,
                rsi_end=round(float(rsi.iloc[-1]), 2), rsi_max=round(float(rsi.max()), 2),
                rsi_max_date=str(rsi.idxmax().date()), rsi_min=round(float(rsi.min()), 2),
                days_rsi_over_70=int((rsi > 70).sum()), days_rsi_over_80=int((rsi > 80).sum()),
                pctb_end=round(float(pctb), 2), bb_upper_end=round(float(seg["bb_upper"].iloc[-1]), 2),
                days_close_above_upper=int((seg["Close"] > seg["bb_upper"]).sum()),
                days_close_below_lower=int((seg["Close"] < seg["bb_lower"]).sum()),
                vol_ratio_end=round(float(vr.iloc[-1]), 2), vol_ratio_mean=round(float(vr.mean()), 2),
                vol_ratio_max=round(float(vr.max()), 2), vol_ratio_max_date=str(vr.idxmax().date()))
    word = {"rise": "dipten zirveye yükseliş", "fall": "zirveden dibe düşüş", "calendar": "pencere başından sonuna"}[mode]
    band = ("üst bandın üstünde" if pctb > 1 else "alt bandın altında" if pctb < 0 else "bantların içinde")
    lines = [
        f"{t} {_tr_date(move['start_date'])} – {_tr_date(move['end_date'])} {word}: {_tr_num(move['start_close'])} → "
        f"{_tr_num(move['end_close'])}, {_tr_pct(r100, True)}, {n_days} işlem günü (pencere {_tr_date(str(s.date()))} – "
        f"{_tr_date(str(e.date()))}).",
        f"RSI(14): hareket sonunda {_tr_num(move['rsi_end'])}, en yüksek {_tr_num(move['rsi_max'])} "
        f"({_tr_date(move['rsi_max_date'])}); RSI > 70 olan gün {move['days_rsi_over_70']}, > 80 olan gün "
        f"{move['days_rsi_over_80']}.",
        f"Bollinger: hareket sonunda kapanış {band} (%B {_tr_num(move['pctb_end'])}, üst bant "
        f"{_tr_num(move['bb_upper_end'])}); üst bandın üstünde kapanış {move['days_close_above_upper']} gün, alt bandın "
        f"altında {move['days_close_below_lower']} gün.",
        f"Hacim / 20 günlük ortalama: hareket sonunda {_tr_num(move['vol_ratio_end'])} kat, hareket boyunca ortalama "
        f"{_tr_num(move['vol_ratio_mean'])} kat, en yüksek {_tr_num(move['vol_ratio_max'])} kat "
        f"({_tr_date(move['vol_ratio_max_date'])}).",
        "Aynı tarihlerde: " + ", ".join(f"{p} {_tr_pct(v, True)}" for p, v in peer_ret.items())
        + f"; sektör (akran ortancası, {basis}) {_tr_pct(sector, True)}; XU100 {_tr_pct(xu, True)}.",
        f"Anormal getiri: sektöre göre {_tr_num(abn_sector)} puan, XU100'e göre {_tr_num(abn_index)} puan.",
        f"Sonuç: hareket {verdict} (kural: sektör farkı hisse hareketinin 1/3'ünden küçükse sektörel, 2/3'ünden "
        f"büyükse ya da sektör ters yöndeyse şirkete özgü; nedensellik değildir).",
    ]
    return dict(meta=dict(ticker=t, window_start=str(s.date()), window_end=str(e.date()), mode=mode,
                          peers=plist, peer_basis=basis),
                move=move, comparison=dict(peer_returns_pct=peer_ret, sector_median_pct=round(sector, 2),
                                           xu100_pct=xu, abnormal_vs_sector_pts=abn_sector,
                                           abnormal_vs_xu100_pts=abn_index, verdict=verdict),
                lines=lines)


TOOLS = [get_stock_history, get_index_history, calculate_indicators, detect_reversal_events, find_indicator_events,
         find_rsi_divergence, find_support_resistance, analyze_price_move,
         rank_sector_relative_strength, test_weekday_pattern, get_fundamental_metrics, calculate_fundamental_change,
         get_macro_context, get_news_events, get_speech_features, run_backtest, check_data_quality,
         build_evidence_bundle]
