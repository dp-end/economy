"""Hafta içi gün dizisi deseninin Türkçe tarifini 'week:' koduna çevirir (test_weekday_pattern için).

Neden (30 Kasım 2026, kullanıcı kararı): yerel model 'week:UU-DDD' gibi 5 karakterlik konumsal kodu yazamıyor; v4
değerlendirmesinin 6 gün dizisi sorusunda ve S2 senaryosunda (7/7) kod geçersiz ya da yanlıştı ('..-UU', 'DDDD-UU',
'U-U-U-D'); gün gün teşhis eden hata mesajı da işe yaramadı. Araç artık tarifi de kabul eder: model sorudaki ifadeyi
aktarır, bu modül kurallarla kodu üretir ve araç çıktısı anlaşılan deseni açıkça yazar. Tahmin yapılmaz: gün ya da yön
belirsizse, ya da desen araçla ifade edilemiyorsa (sonuç günleri ardışık değil) açık bir hata verilir.

Kurallar: gün adları (Pazartesi/Pzt ... Cuma/Cum, ekleriyle; 'Cumartesi' hariç); yön kelimesi önündeki günlere uygulanır
('Pazartesi ve Salı yükseliş'), önünde gün yoksa arkasındakilere ('düşüş: Çarşamba'); koşul ile sonucu 'ardından',
'akabinde', 'sonra', 'sonrasında', 'takiben', 'devamında', '->' ayırır; ayırıcı yoksa ilk yön grubu koşuldur; 'bir sonraki
seans', 'ertesi gün' son koşul gününden bir sonraki gündür.
"""
import re

DAY_NAMES = ("Pzt", "Sal", "Çar", "Per", "Cum")
FOLD = str.maketrans("çğıöşüâî", "cgiosuai")


def _fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().translate(FOLD)


DAY_RE = [(0, r"pazartesi\w*|pzt|pts"), (1, r"sali\w*|sal"), (2, r"carsamba\w*|car|crs"), (3, r"persembe\w*|per|prs"),
          (4, r"cuma(?!rtesi)\w*|cum")]
FULL = ("pazartesi", "sali", "carsamba", "persembe", "cuma")
UP_RE = (r"yuksel\w*|artis\w*|artti\w*|artan\w*|artmis\w*|arti\b|artida\w*|yesil\w*|alim\w*|alis\w*|kazan\w*|"
         r"ilerle\w*|pozitif\w*|primli\w*")
DOWN_RE = r"dus\w*|kirmizi\w*|satis\w*|satici\w*|kayb\w*|kayip\w*|geril\w*|negatif\w*|eksi\b|ekside\w*"
SEP_RE = r"ardindan|akabinde|sonra|sonrasinda|takiben|devaminda"
TOKEN = re.compile("|".join([r"(?P<next>§next(?P<n>\d)§)", rf"(?P<sep>\b(?:{SEP_RE})\b|->|→|=>)",
                             rf"(?P<up>\b(?:{UP_RE}))", rf"(?P<down>\b(?:{DOWN_RE}))"]
                            + [rf"(?P<gun{i}>\b(?:{p})\b)" for i, p in DAY_RE]))
_DAYW = r"(pazartesi|sali|carsamba|persembe|cuma(?!rtesi)|pzt|sal|car|per|cum)"
_NUM = {"bir": 1, "iki": 2, "uc": 3, "dort": 4}


def _day_index(word: str) -> int:
    return next(i for i, p in DAY_RE if re.fullmatch(p, word))


def _expand(t: str) -> str:
    """Aralık ve göreli ifadeleri açık gün adlarına çevirir (katlanmış metinde):
    'pazartesi–carsamba', "sali'dan persembe'ye" -> 'pazartesi sali carsamba'; 'haftanin ilk uc gunu' -> ilk 3 gün;
    'son iki gun' -> son 2 gün; 'sonraki iki gun', 'bir sonraki seans', 'ertesi gun' -> §nextN§ (son koşul gününden sonra)."""
    span = lambda m: " ".join(FULL[_day_index(m.group(1)):_day_index(m.group(2)) + 1]) + " "
    t = re.sub(rf"\b{_DAYW}\w*\s*[–—-]\s*(?!>){_DAYW}\w*", span, t)
    t = re.sub(rf"\b{_DAYW}\W?(?:dan|den|tan|ten)\s+{_DAYW}\W?(?:ya|ye|a|e|kadar)\b", span, t)
    t = re.sub(r"\b(?:haftanin\s+)?ilk\s+(iki|uc|dort)\s+gun\w*", lambda m: " ".join(FULL[:_NUM[m.group(1)]]) + " ", t)
    t = re.sub(r"\b(?:haftanin\s+)?son\s+(iki|uc|dort)\s+gun\w*", lambda m: " ".join(FULL[5 - _NUM[m.group(1)]:]) + " ", t)
    t = re.sub(r"\b(?:sonraki|izleyen|takip eden)\s+(iki|uc|dort)\s+(?:gun|seans|islem gunu)\w*",
               lambda m: f" §next{_NUM[m.group(1)]}§ ", t)
    t = re.sub(r"\b(?:bir\s+sonraki|sonraki|ertesi|izleyen)\s+(?:seans|gun|islem gunu)\w*", " §next1§ ", t)
    return t


def looks_like_text(pattern: str) -> bool:
    """Kod değil tarif mi? (gün adı ya da yön kelimesi geçiyor)"""
    body = str(pattern).split(":", 1)[-1] if str(pattern).lower().startswith("week:") else str(pattern)
    return bool(TOKEN.search(_expand(_fold(body))))


def _tokens(text: str) -> list:
    out = []
    for m in TOKEN.finditer(_expand(_fold(text))):
        kind = m.lastgroup if m.lastgroup != "n" else "next"
        if kind.startswith("gun"):
            out.append(("day", int(kind[3])))
        elif kind == "next":
            out.append(("next", int(m.group("n"))))
        elif kind == "sep":
            out.append(("sep", None))
        else:
            out.append(("dir", "U" if kind == "up" else "D"))
    return out


def _assign(tokens: list, base: int = None) -> list:
    """[(gün, D/U)]: yön önündeki günlere, önünde gün yoksa arkasındakilere. 'next' = base + 1."""
    pairs, pending, carry = [], [], None
    for kind, v in tokens:
        if kind == "day":
            pending.append(v)
        elif kind == "next":                          # göreli: son koşul gününden sonraki v gün
            if base is None:
                raise ValueError("'sonraki gün/seans' ifadesi bir koşul gününden sonra gelmeli")
            pending += list(range(base + 1, base + 1 + v))
        elif kind == "dir":
            if pending:
                pairs += [(d, v) for d in pending]
                pending, carry = [], None
            else:
                carry = v
    if pending:
        if carry is None:
            raise ValueError(f"{', '.join(DAY_NAMES[d] for d in pending)} için yön (yükseliş/düşüş) belirtilmemiş")
        pairs += [(d, carry) for d in pending]
    return pairs


def parse_tr(text: str) -> tuple:
    """Türkçe tarif -> ('week:...' kodu, okunur açıklama). Anlaşılamazsa ValueError (nedeniyle)."""
    body = text.split(":", 1)[1] if text.lower().startswith("week:") else text
    toks = _tokens(body)
    if not any(k == "day" for k, _ in toks):
        raise ValueError("tarifte gün adı yok (Pazartesi, Salı, Çarşamba, Perşembe, Cuma)")
    if any(k == "sep" for k, _ in toks):
        i = next(i for i, (k, _) in enumerate(toks) if k == "sep")
        cond = _assign(toks[:i])
        out = _assign([t for t in toks[i + 1:] if t[0] != "sep"], max((d for d, _ in cond), default=None))
    else:                                              # ayırıcı yok: ilk yön grubu koşul, kalanı sonuç
        j = next((i for i, (k, _) in enumerate(toks) if k == "dir"), None)
        if j is None:
            raise ValueError("tarifte yön kelimesi yok (yükseliş/düşüş, yeşil/kırmızı mum ...)")
        first_day = next((i for i, (k, _) in enumerate(toks) if k in ("day", "next")), None)
        cut = j + 1 if first_day is not None and first_day < j else None
        if cut is None:                               # yön günlerden önce: ilk gün grubunun sonuna kadar
            cut = next((i for i in range(j + 1, len(toks)) if toks[i][0] == "dir"), len(toks))
        cond = _assign(toks[:cut])
        out = _assign(toks[cut:], max((d for d, _ in cond), default=None))
    if not cond or not out:
        raise ValueError("koşul ve sonuç günlerinin ikisi de belirtilmeli (ör. 'Salı düşüş, ardından Perşembe yükseliş')")
    for part in (cond, out):                          # aynı gün aynı yönle tekrar edebilir ('ilk üç gün (Pzt–Çar)')
        if len({d for d, _ in part}) != len(set(part)):
            raise ValueError("aynı güne iki farklı yön verilmiş")
    cond, out = sorted(set(cond)), sorted(set(out))
    first = min(d for d, _ in out)
    if max(d for d, _ in cond) >= first or max(d for d, _ in out) > 4:
        raise ValueError("sonuç günleri koşul günlerinden sonra gelmeli (aynı hafta içinde)")
    out_days = sorted(d for d, _ in out)
    if out_days != list(range(first, first + len(out_days))):
        raise ValueError("sonuç günleri ardışık olmalı (araç arada boş gün olan sonucu test etmez)")
    c, o = dict(cond), dict(out)
    code = ("week:" + "".join(c.get(i, ".") for i in range(first)) + "-" + "".join(o[d] for d in out_days)
            + "." * (5 - first - len(out_days)))
    desc = lambda xs: ", ".join(f"{DAY_NAMES[d]} {'yükseliş' if v == 'U' else 'düşüş'}" for d, v in sorted(xs))
    return code, f"{desc(cond)} -> {desc(out)}"
