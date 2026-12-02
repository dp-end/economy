"""Koşul dili (1 Aralık 2026, kullanıcı kararı: soruya özel parametreler yerine tek genel dil).

Bir koşul tek satırlık bir ifadedir; bir olayda verilen bütün koşullar AYNI GÜN sağlanır:
    <sol> <işlem> <sağ>
    sol / sağ : close, high, low, volume, src/indicators/technical.add_all'daki göstergeler (rsi_14, bb_upper, bb_lower,
                sma_200, ...) ya da bir sayı
    işlem     : >  >=  <  <=  crosses_above  crosses_below
Örnekler: 'rsi_14>80', 'low<=bb_lower', 'close<bb_lower', 'close>sma_200', 'rsi_14 crosses_above 30',
'close crosses_below sma_50'. Kesişme: dün sol ≤ sağ (yukarı) / sol ≥ sağ (aşağı), bugün sol > sağ / sol < sağ.
Her koşul yalnızca o günün ve önceki günün verisini kullanır (geleceğe bakmaz). Değeri eksik olan gün sağlanmaz.
"""
import re

import pandas as pd

PRICE = ("close", "high", "low", "volume")
OPS = (">=", "<=", ">", "<", "crosses_above", "crosses_below")
OP_TR = {">": ">", ">=": "≥", "<": "<", "<=": "≤", "crosses_above": "yukarı keser", "crosses_below": "aşağı keser"}
# Sütun adlarının Türkçe karşılıkları (verinin sözlüğü; soruya özel değil). Listede olmayan ad olduğu gibi yazılır.
LABEL_TR = {"close": "kapanış", "high": "gün içi en yüksek", "low": "gün içi en düşük", "volume": "hacim",
            "rsi_14": "RSI(14)", "bb_upper": "üst Bollinger bandı", "bb_lower": "alt Bollinger bandı",
            "bb_mid": "orta Bollinger bandı", "bb_pctb": "Bollinger %B", "bb_bandwidth": "Bollinger bant genişliği",
            "sma_20": "SMA20", "sma_50": "SMA50", "sma_200": "SMA200", "ema_20": "EMA20", "ema_50": "EMA50",
            "macd": "MACD", "macd_signal": "MACD sinyal", "macd_hist": "MACD histogram", "atr_14": "ATR(14)",
            "kama": "KAMA", "kama_slope": "KAMA eğimi", "supertrend": "Supertrend", "st_dir": "Supertrend yönü",
            "vol_z_20": "hacim z-skoru (20)", "vol_ratio_20": "hacim / 20 günlük ortalama hacim", "ret_1d": "günlük getiri", "ret_5d": "5 günlük getiri",
            "vol_20d": "20 günlük oynaklık"}
_RX = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+(?:[.,]\d+)?)\s*(>=|<=|>|<|crosses_above|crosses_below)\s*"
                 r"([A-Za-z_][A-Za-z0-9_]*|-?\d+(?:[.,]\d+)?)\s*$")


class ConditionError(ValueError):
    pass


def label(x: str) -> str:
    return LABEL_TR.get(x, x)


def _is_num(x: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?", x))


def parse(text: str, valid: set) -> tuple:
    """'rsi_14 crosses_above 30' -> ('rsi_14', 'crosses_above', '30'). Geçersizse ConditionError (Türkçe, geçerli
    değerlerle)."""
    m = _RX.match(str(text or ""))
    if not m:
        names = "; ".join(f"{k} = {v}" for k, v in LABEL_TR.items() if k in valid or k in PRICE)
        raise ConditionError(f"koşul anlaşılamadı: '{text}'. Biçim: '<sol> <işlem> <sağ>', işlem: {', '.join(OPS)}; "
                             "ör. 'rsi_14>80', 'low<=bb_lower', 'rsi_14 crosses_above 30'. Sol/sağ bir sütun adı "
                             f"ya da sayı (Türkçe ifade değil); sütunlar: {names}")
    left, op, right = m.group(1).lower(), m.group(2), m.group(3).lower()
    bad = [x for x in (left, right) if not _is_num(x) and x not in valid]
    if bad:
        raise ConditionError(f"bilinmeyen ad: {bad}. Geçerli: {', '.join(sorted(valid))} ya da bir sayı")
    if _is_num(left) and _is_num(right):
        raise ConditionError(f"koşulda en az bir taraf gösterge ya da fiyat olmalı: '{text}'")
    return left, op, right


def describe(cond: tuple) -> str:
    left, op, right = cond
    return f"{label(left)} {OP_TR[op]} {label(right)}"


def _series(x: str, data: pd.DataFrame) -> pd.Series:
    if _is_num(x):
        return pd.Series(float(x.replace(",", ".")), index=data.index)
    return data[x].astype(float)


def mask(cond: tuple, data: pd.DataFrame) -> pd.Series:
    """Günlük True/False. data: göstergeler + close/high/low/volume sütunları (küçük harf)."""
    left, op, right = cond
    a, b = _series(left, data), _series(right, data)
    ok = a.notna() & b.notna()
    if op in (">", ">=", "<", "<="):
        r = {">": a > b, ">=": a >= b, "<": a < b, "<=": a <= b}[op]
    else:
        a1, b1 = a.shift(1), b.shift(1)
        ok &= a1.notna() & b1.notna()
        r = (a1 <= b1) & (a > b) if op == "crosses_above" else (a1 >= b1) & (a < b)
    return (r & ok).astype(bool)


def frame(f: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Koşulların okuduğu tablo: göstergeler (full_features) + gün içi en yüksek/en düşük ve hacim."""
    d = f.copy()
    d["close"] = f["Close"]
    for src, dst in (("High", "high"), ("Low", "low"), ("Volume", "volume")):
        d[dst] = px[src].reindex(f.index) if src in px else float("nan")
    return d


def compile_all(conditions, valid: set) -> list:
    if isinstance(conditions, str):
        conditions = [conditions]
    if not conditions:
        raise ConditionError("en az bir koşul verin, ör. conditions=['rsi_14>80'] ya da ['rsi_14<=30', 'low<=bb_lower']")
    if len(conditions) > 6:
        raise ConditionError("en fazla 6 koşul verilebilir")
    return [parse(c, valid) for c in conditions]


# Göreli eşik (2 Aralık 2026, kullanıcı kararı): 'bb_bandwidth<=p10' = gösterge, aranan dönemdeki kendi değerlerinin
# %10'luk diliminin altında ('en dar dönemler'); 'rsi_14>=p90' = dönemin en yüksek %10'u. Eşik yalnızca aranan dönemin
# (start..end) değerlerinden hesaplanır ve çıktıda sayı olarak yazılır. Al-sat testinde kullanılmaz (geleceğe bakar).
_PCT = re.compile(r"^p(\d{1,2})$")


def resolve_percentiles(conditions, data: pd.DataFrame, start, end) -> tuple:
    """['bb_bandwidth<=p10'] -> (['bb_bandwidth <= 0.0936...'], ['Bollinger bant genişliği ≤ 0,0936 (eşik = dönem
    değerlerinin 10. yüzdeliği, ...)']). Yüzdelik içermeyen koşullar aynen döner."""
    if isinstance(conditions, str):
        conditions = [conditions]
    out, notes = [], []
    for text in conditions or []:
        m = _RX.match(str(text or ""))
        if not m or not (_PCT.match(m.group(1).lower()) or _PCT.match(m.group(3).lower())):
            out.append(text)
            continue
        left, op, right = m.group(1).lower(), m.group(2), m.group(3).lower()
        col, tok = (left, right) if _PCT.match(right) else (right, left)
        if _PCT.match(col) or _is_num(col) or col not in data:
            raise ConditionError(f"yüzdelik eşik bir gösterge ile kullanılır, ör. 'bb_bandwidth<=p10': '{text}'")
        q = int(_PCT.match(tok).group(1))
        if not 1 <= q <= 99:
            raise ConditionError(f"yüzdelik 1 ile 99 arasında olmalı (p10, p90): '{text}'")
        vals = data[col].loc[start:end].dropna()
        if vals.empty:
            raise ConditionError(f"{col} dönemde hesaplanamadı: '{text}'")
        v = float(vals.quantile(q / 100))
        out.append(f"{left if col == left else repr(v)} {op} {repr(v) if col == left else right}")
        a, b = vals.index[0].strftime("%d.%m.%Y"), vals.index[-1].strftime("%d.%m.%Y")
        notes.append(f"{label(col)} {OP_TR[op]} {v:.4f}".replace(".", ",")
                     + f" (eşik = dönem değerlerinin {q}. yüzdeliği, {a} – {b}, {len(vals)} işlem günü)")
    return out, notes
