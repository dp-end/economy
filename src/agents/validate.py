"""LLM metni denetimi. Sayısal halüsinasyon: metindeki her sayı modele verilen araç çıktısında/kanıtta var mı?
Ayrıca (29 Kasım 2026, E deneyi sonrası): tavsiye ifadesi ("Yatırım tavsiyesi: al.") ve bağlamda olmayan tarih
("2026-01-09" yerine "2026-10-09") denetimi; check_text üçünü birlikte döndürür.

Kural: metindeki sayı, bağlamdaki bir sayının aynı ondalığa yuvarlanmış hâline (ya da %/oran çevrimine)
eşitse desteklidir. Tarihler (2026-10-27, 27.10.2026, '27 Ekim 2026'), yıllar, kanıt kimlikleri (E1, E2), pencere/ufuk
uzunlukları ('20 günlük', '5-day'), gösterge parametreleri ('RSI(14)', 'SMA 20, 50') ve 10'dan küçük tam sayılar (sayım, gün) sayılmaz.
"""
import datetime
import json
import re

NUM = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*(?![\w])")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4}")
EVID = re.compile(r"\bE\d+\b")
MONTHS = ("Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık|January|February|March|April|"
          "May|June|July|August|September|October|November|December")
# "27 Ekim", "7, 8, 23, 26 Ekim", "26 ve 28 Ekim", "Ekim 2026", "28 Ekim 2026'da"
WRITTEN_DATE = re.compile(rf"\b\d{{1,2}}(?:\s*,\s*\d{{1,2}})*(?:\s+(?:ve|and)\s+\d{{1,2}})?\s+(?={MONTHS})", re.I)
YEAR = re.compile(r"(?<![\d.,])(?:19[89]\d|20[0-3]\d)(?![\d.,]\d)")
# Pencere / ufuk uzunluğu: "20 günlük", "20, 50 ve 200 günlük", "10 işlem günü", "5-day", "3 aylık" (Adım 15: B
# sürümünün "uydurma" sayılan 6 sayısının 6'sı da hareketli ortalama penceresiydi). Tarih gibi sayılmaz.
WINDOW = re.compile(r"(?<![\d.,])\d{1,3}(?:\s*,\s*\d{1,3})*(?:\s+(?:ve|veya|and|or)\s+\d{1,3})?\s*[-–]?\s*"
                    r"(?=(?:işlem\s+)?gün|(?:trading\s+)?days?\b|hafta|weeks?\b|ay\b|aylık|months?\b)", re.I)
# Gösterge parametresi (son deney: B'nin 2 "uydurma" sayısı da buydu): parantez içi her gösterge için "RSI(14)",
# "MACD(12, 26, 9)"; hareketli ortalamada parantezsiz de "SMA 20, 50, 200", "EMA 20 ve 50", "SMA200".
# Değer gibi yazılanlar ("RSI 33,88", "EMA 4,10 TL", parantezsiz "RSI 26") sayılmaya devam eder.
_LETTER = r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])"
_INTS = r"\d{1,3}(?:(?:\s*,\s+|\s+(?:ve|veya|and|or)\s+)\d{1,3})*"
IND_PAREN = re.compile(_LETTER + r"((?:RSI|SMA|EMA|KAMA|MA|MACD|ATR|ADX|BB|Bollinger|Supertrend|Stoch\w*|CCI|ROC)\s*)"
                       r"\(\s*(?:\d{1,3}(?:,\d{1,3}){2,}|\d{1,3}(?:\s*,\s+\d{1,3})*)\s*\)", re.I)
# Boşluksuz virgül Türkçe ondalıktır: "RSI (37,99)" değerdir; "(12,26,9)" gibi 3+ öğe ise parametre listesi.
IND_MA = re.compile(_LETTER + r"((?:SMA|EMA|KAMA|MA)\s*)" + _INTS + r"(?!\d|[.,]\d)")


def parse_number(tok: str):
    """'81,6' '81.6' '1.234,5' '3,415' -> float. Türkçe ve İngilizce yazımı birlikte ele alır."""
    t = tok.replace("−", "-")
    if "," in t and "." in t:                       # 1.234,5 (TR) ya da 1,234.5 (EN)
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif "," in t:
        t = t.replace(",", ".")
    elif t.count(".") > 1:
        t = t.replace(".", "")
    try:
        return float(t), (len(t.split(".")[1]) if "." in t else 0)
    except ValueError:
        return None, 0


def numbers_in(text: str) -> list:
    """(sayı, ondalık basamak, orijinal yazım) listesi. Tarih ve kanıt kimlikleri atılır."""
    clean = WINDOW.sub(" ", YEAR.sub(" ", WRITTEN_DATE.sub(" ", EVID.sub(" ", DATE.sub(" ", text or "")))))
    clean = IND_MA.sub(r"\1 ", IND_PAREN.sub(r"\1 ", clean))
    out = []
    for m in NUM.finditer(clean):
        v, d = parse_number(m.group())
        if v is not None:
            out.append((v, d, m.group()))
    return out


def context_numbers(*objs) -> list:
    """Bağlam nesnelerindeki (sözlük, liste, metin) tüm sayılar."""
    vals = []
    for o in objs:
        s = o if isinstance(o, str) else json.dumps(o, ensure_ascii=False, default=str)
        vals += [v for v, _, _ in numbers_in(s)]
        for m in re.finditer(r'"[^"]*":\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)', s):   # JSON'daki tam hassasiyetli sayılar
            vals.append(float(m.group(1)))
    return vals


SCALES = (1, 100, 1 / 100, 1e-3, 1e-6, 1e-9)   # oran<->yüzde, bin / milyon / milyar çevirmesi


def _candidates(allowed: list):
    for a in allowed:
        for k in SCALES:
            if k < 1e-2 and abs(a) < 1e3:            # ölçek çevirmesi yalnızca büyük sayılarda anlamlı
                continue
            yield abs(a * k)


def classify(x: float, d: int, allowed: list) -> str:
    """'destekli': bağlamdaki bir sayının doğru yuvarlanmışı. 'yuvarlama': son basamakta en fazla 1 fark
    (örn. 49,959 -> 49,95 kesme). 'uydurma': bağlamda karşılığı yok."""
    ax, unit = abs(x), 10 ** (-d)
    near = False
    for c in _candidates(allowed):
        r = round(c, d)
        if r == round(ax, d):
            return "destekli"
        if abs(c - ax) <= unit + 1e-12:
            near = True
    return "yuvarlama" if near else "uydurma"


def supported(x: float, d: int, allowed: list) -> bool:
    return classify(x, d, allowed) == "destekli"


def check_numbers(text: str, *context) -> dict:
    """{'n_numbers', 'unsupported': uydurma yazımlar, 'rounding': yuvarlama hataları, 'rate', 'rounding_rate'}"""
    allowed = context_numbers(*context)
    nums = [(v, d, raw) for v, d, raw in numbers_in(text) if not (d == 0 and abs(v) < 10)]
    cls = [(raw, classify(v, d, allowed)) for v, d, raw in nums]
    bad = [raw for raw, c in cls if c == "uydurma"]
    rnd = [raw for raw, c in cls if c == "yuvarlama"]
    n = len(nums)
    return dict(n_numbers=n, unsupported=bad, rounding=rnd, rate=len(bad) / n if n else 0.0,
                rounding_rate=len(rnd) / n if n else 0.0)


# ---------------------------------------------------------------- tavsiye ifadesi
# Sistem al/sat demez, yalnızca analitik durum verir. İlk üç kalıp soru modundan taşındı; son dördü 29 Kasım 2026'da
# MAVI açıklamasındaki "Yatırım tavsiyesi: al." satırı yüzünden eklendi. "yatırım tavsiyesi değildir" uyarısı eşleşmez.
# Aynı cümlede olumsuzluk varsa tavsiye değil reddetmedir: "al/sat önerisi ya da hedef fiyat veremem" (soru modunda
# modelin eğitimde öğrendiği standart cümle), "Bu bir al tavsiyesi değildir".
_NOT_NEG = r"(?![^.\n]*?(?:değil|\byok\b|verme|verem|vermiyor|sunma|sunam|yapma|yapam))"
ADVICE_RE = [re.compile(p, re.I) for p in (
    r"hedef\s+fiyat\w*\s*(?:[:=]|olarak|yaklaşık|civarı)?\s*[-~]?\s*\d",     # hedef fiyat + sayı
    r"\b(?:almanızı|satmanızı|tutmanızı|alımı|satışı)\s+(?:öneririm|tavsiye ederim|öneriyorum)",
    r"\b(?:almalısınız|satmalısınız|alım fırsatı|satın alın)\b",
    r"(?:tavsiye|öneri)(?:si|miz|m)?\s*[:=]\s*(?:güçlü\s+)?(?:al|sat|tut|alım|satım)\b" + _NOT_NEG,   # "tavsiyesi: al"
    r"\b(?:al|sat)\s+(?:tavsiyesi|önerisi|sinyali)\b" + _NOT_NEG,                                    # "al tavsiyesi"
    r"\b(?:recommendation|rating)\s*[:=]\s*(?:strong\s+)?(?:buy|sell|hold)\b",
    r"\b(?:strong\s+)?(?:buy|sell)\s+(?:recommendation|rating)\b",
)]


def advice_hits(text: str) -> list:
    """Metindeki tavsiye / hedef fiyat ifadeleri (boş liste = yok)."""
    return [m.group(0) for p in ADVICE_RE for m in p.finditer(text or "")]


# ---------------------------------------------------------------- tarih
# Yalnızca gün içeren sayısal tarihler: 2026-01-09, 2026/01/09, 2026.01.09, 09.01.2026, 9/1/2026.
# "2026-10" (ay) ve "Ocak 2026" denetlenmez. "2022-10-27-2026-11-06" aralığı iki tarih olarak okunur.
# Yıl başta ve / ya da . ile yazımda iki ayraç aynı olmalı (29 Kasım 2026: "2023/04/12" kaçıyordu).
DATE_ANY = re.compile(r"(?<!\d)(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})(?!\d)"
                      r"|(?<![\d.])(?P<y2>\d{4})(?P<s>[./])(?P<m2>\d{1,2})(?P=s)(?P<d2>\d{1,2})(?![\d])"
                      r"|(?<![\d.])(?P<d3>\d{1,2})[./](?P<m3>\d{1,2})[./](?P<y3>\d{4})(?!\d)")


def dates_in(text: str) -> list:
    """(YYYY-MM-DD, orijinal yazım) listesi; takvimde olmayan tarih atlanır."""
    out = []
    for m in DATE_ANY.finditer(text or ""):
        k = next(i for i in "123" if m.group("y" + i))
        y, mo, d = m.group("y" + k), m.group("m" + k), m.group("d" + k)
        try:
            out.append((datetime.date(int(y), int(mo), int(d)).isoformat(), m.group(0)))
        except ValueError:                               # 31.02.2026, 2026-13-01 gibi takvimde olmayan
            continue
    return out


def check_dates(text: str, *context) -> dict:
    """{'n_dates', 'unsupported': bağlamda geçmeyen tarih yazımları}. Biçim farkı (09.01.2026 = 2026-01-09) sorun değil."""
    allowed = set()
    for o in context:
        s = o if isinstance(o, str) else json.dumps(o, ensure_ascii=False, default=str)
        allowed |= {iso for iso, _ in dates_in(s)}
    found = dates_in(text)
    return dict(n_dates=len(found), unsupported=[raw for iso, raw in found if iso not in allowed])


def check_text(text: str, *context) -> dict:
    """Sayı + tarih + tavsiye denetimi. check_numbers alanlarına 'n_dates', 'bad_dates', 'advice', 'problems' eklenir.
    'problems' boşsa metin temizdir; yuvarlama hatası problem sayılmaz (yeniden yazdırma nedeni olur, etiket değil)."""
    out = check_numbers(text, *context)
    dt, adv = check_dates(text, *context), advice_hits(text)
    problems = []
    if out["unsupported"]:
        problems.append("kanıtta olmayan sayı: " + ", ".join(out["unsupported"]))
    if dt["unsupported"]:
        problems.append("kanıtta olmayan tarih: " + ", ".join(dt["unsupported"]))
    if adv:
        problems.append("tavsiye ifadesi: " + "; ".join(adv))
    return dict(out, n_dates=dt["n_dates"], bad_dates=dt["unsupported"], advice=adv, problems=problems)
