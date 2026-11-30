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

NUM = re.compile(r"(?<![\w.])[-−+]?\d+(?:[.,]\d+)*(?![\w])")
# Türkçe yazımda işaret yüzde işaretinden önce gelir ("-%1,74", "+%0,77"): sayıya taşınır ki işaret okunabilsin.
SIGN_PCT = re.compile(r"(?<![\w.%])([-−+])\s?%\s?(?=\d)")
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
    clean = SIGN_PCT.sub(lambda m: "% " + m.group(1), clean)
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


def _candidates(allowed: list, signed: bool = False):
    for a in allowed:
        for k in SCALES:
            if k < 1e-2 and abs(a) < 1e3:            # ölçek çevirmesi yalnızca büyük sayılarda anlamlı
                continue
            yield a * k if signed else abs(a * k)


def explicit_sign(raw: str) -> bool:
    """Metinde işaret açıkça yazılmış mı ('-0,14', '−1,58', '+2,05')? İşaretsiz yazım yönü kelimeyle verir
    ('%2,09 gerisinde'), o yüzden yalnızca mutlak değer denetlenir."""
    return raw[:1] in "-−+"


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


def sign_ok(x: float, d: int, allowed: list) -> bool:
    """İşareti açık yazılmış sayı, bağlamdaki AYNI işaretli bir sayının yuvarlanmışı mı (ya da bir basamak yakını)?"""
    r, unit = round(x, d), 10 ** (-d)
    return any(round(c, d) == r or abs(c - x) <= unit + 1e-12 for c in _candidates(allowed, signed=True))


def check_numbers(text: str, *context) -> dict:
    """{'n_numbers', 'unsupported': uydurma yazımlar, 'rounding': yuvarlama hataları, 'sign_errors': işareti açık
    yazılmış ve bağlamda yalnızca ters işaretlisi olan sayılar (29 Kasım 2026, S5b KRDMD: beta +0,14 için '-0,14'),
    'rate', 'rounding_rate'}"""
    allowed = context_numbers(*context)
    nums = [(v, d, raw) for v, d, raw in numbers_in(text) if not (d == 0 and abs(v) < 10)]
    cls = [(v, d, raw, classify(v, d, allowed)) for v, d, raw in nums]
    bad = [raw for _, _, raw, c in cls if c == "uydurma"]
    rnd = [raw for _, _, raw, c in cls if c == "yuvarlama"]
    sign = [raw for v, d, raw, c in cls if c != "uydurma" and explicit_sign(raw) and v != 0 and not sign_ok(v, d, allowed)]
    n = len(nums)
    return dict(n_numbers=n, unsupported=bad, rounding=rnd, sign_errors=sign, rate=len(bad) / n if n else 0.0,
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


def _labeled_dates(o, path=(), row=None, kind=0):
    """Bağlamdaki tarihler (ISO, alan yolu, tablo satırının ilk değeri). Alan yolu son iki anahtar
    ('false_positives.date', 'quarters.event_day'); soru modu tabloları {'columns', 'rows'}."""
    label = ".".join(path[-2:]) or None
    if isinstance(o, dict):
        cols, rows = o.get("columns"), o.get("rows")
        table = isinstance(cols, list) and isinstance(rows, list) and all(isinstance(r, list) for r in rows)
        if table:
            for r in rows:
                for c, v in zip(cols, r):
                    yield from _labeled_dates(v, path + (c,), r[0] if r else None, 1)
        for k, v in o.items():
            if not (table and k in ("columns", "rows")):
                yield from _labeled_dates(v, path + (k,), row, kind)
    elif isinstance(o, list):
        for x in o:
            yield from _labeled_dates(x, path, row, max(kind, 2))
    elif isinstance(o, str):
        for iso, _ in dates_in(o):
            yield iso, label, row, kind


def near_dates(raw: str, *context, max_n: int = 4) -> list:
    """Bağlamda olmayan bir tarih için bağlamdaki yakın tarihler: gün/ay yer değiştirmiş, en fazla 7 gün kaymış ya da
    aynı ay. [(GG.AA.YYYY, alan, satır), ...] — düzeltme isteğinde modele gösterilir (29 Kasım 2026: S4 OYAKC
    '03.04.2024' iki düzeltmede de kaldı; model yalnızca 'araç çıktısında yok' uyarısıyla neyin yanlış olduğunu
    bulamıyordu: doğrusu tepki günü 2024-03-04 / yayın 2024-03-03)."""
    found = dates_in(raw)
    if not found:
        return []
    # gün/ay yer değiştirmiş, en fazla 7 gün kaymış, aynı ay ya da aynı gün komşu ay
    bad = datetime.date.fromisoformat(found[0][0])
    swapped = None
    if bad.day <= 12:
        try:
            swapped = bad.replace(month=bad.day, day=bad.month)
        except ValueError:
            swapped = None
    seen, cands = set(), []
    for o in context:
        try:
            obj = json.loads(o) if isinstance(o, str) and o[:1] in "{[" else o
        except ValueError:
            obj = o
        for iso, label, row, kind in _labeled_dates(obj):
            d = datetime.date.fromisoformat(iso)
            key = (iso, label, str(row))
            if key in seen:
                continue
            gap = abs((d - bad).days)
            if d == swapped:
                rank = 0
            elif gap <= 7:
                rank = 1
            elif (d.year, d.month) == (bad.year, bad.month) or (
                    d.day == bad.day and abs((d.year * 12 + d.month) - (bad.year * 12 + bad.month)) == 1):
                rank = 2                                 # aynı ay, ya da gün doğru ama ay bir kaymış (03.03 -> 03.04)
            else:
                continue
            seen.add(key)
            cands.append((kind, rank, gap, d.strftime("%d.%m.%Y"), label, row))
    # Önce üst düzey alanlar (dönem başı/sonu, analiz günü), sonra tablo satırları, en son olay listelerindeki örnek
    # tarihler (30 Kasım 2026, S1: gün/ay yer değiştirmiş bir yanlış pozitif tarihi ilk sırada gösterilince model onu
    # dönem başı diye yazdı).
    # Yalnızca satırı belli tablo tarihleri önerilir (30 Kasım 2026, S1/S4 denemeleri): model listenin ilk tarihini alıyor;
    # satırı belirsiz bir tarih (dönem başı, olay listesindeki örnek) önerildiğinde cümleye yanlış anlam yükledi
    # ("01.10.2024 – 10.09.2026 döneminde en geride kalan"), ipucu yokken ise kendisi doğru düzeltti. Bilanço tablosunda
    # satır belli ("satır 2023-12-31") ve ipucu S4'ü düzeltti.
    cands = [c for c in cands if c[0] == 1]
    cands.sort(key=lambda c: (c[1], c[2]))
    return [(ds, label, row) for _, _, _, ds, label, row in cands[:max_n]]


def describe_near(raw: str, *context) -> str:
    """'03.04.2024 (araç çıktısındaki yakın tarihler: 04.03.2024 = event_day, satır 2023-12-31; ...)'"""
    near = near_dates(raw, *context)
    if not near:
        return raw
    parts = [f"{ds} = {label or 'değer'}" + (f", satır {row}" if row not in (None, "") else "") for ds, label, row in near]
    return f"{raw} (araç çıktısındaki yakın tarihler: {'; '.join(parts)})"


def check_text(text: str, *context) -> dict:
    """Sayı + tarih + tavsiye denetimi. check_numbers alanlarına 'n_dates', 'bad_dates', 'advice', 'problems' eklenir.
    'problems' boşsa metin temizdir; yuvarlama hatası problem sayılmaz (yeniden yazdırma nedeni olur, etiket değil)."""
    out = check_numbers(text, *context)
    dt, adv = check_dates(text, *context), advice_hits(text)
    problems = []
    if out["unsupported"]:
        problems.append("kanıtta olmayan sayı: " + ", ".join(out["unsupported"]))
    if out["sign_errors"]:
        problems.append("işareti kanıttakinin tersi olan sayı: " + ", ".join(out["sign_errors"]))
    if dt["unsupported"]:
        problems.append("kanıtta olmayan tarih: " + ", ".join(dt["unsupported"]))
    if adv:
        problems.append("tavsiye ifadesi: " + "; ".join(adv))
    return dict(out, n_dates=dt["n_dates"], bad_dates=dt["unsupported"], advice=adv, problems=problems)
