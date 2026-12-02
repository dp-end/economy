"""Soru modu anlam denetimleri (30 Kasım 2026, 7. tur izleri sonrası; kullanıcı kararı: karma davranış).

Sayı denetimi bir sayının araç çıktısında olup olmadığına bakar, hangi alana ait olduğuna bakmaz. 7. turda kalan
hataların hepsi buydu: sayı çıktıda var ama yanlış etiketle ya da yanlış bağlamda yazılmış. Buradaki denetimler:

  engelleyen (araç çalıştırılmaz):
    condition_mismatch   detect_reversal_events koşulları: soruda yönü tek olarak belirtilen koşul ailesi çağrıda
                         ters yönle gelirse araç çalıştırılmaz (S3: soruda 'Supertrend yukarı', çağrıda st_asagi)
    start_mismatch       ana araçlarda 'start' sorudan gelmeli; soruda dönem yoksa 2024-01-01 (prova: duyurudaki
                         S5 'Bugün 10.09.2026' sorusunda get_macro_context 2026-09-09 başlangıçla çağrıldı)
    argument_mismatch    koşul/dönem/yön/tanım parametreleri soruyla uyuşmalı: koşuldaki gösterge soruda geçmeli,
                         soruda eşikle verilen gösterge koşulda olmalı, 'keser' -> crosses_*, 'ayrı ayrı/rejim' ->
                         periods, 'örneklem dışı' -> oos_start, 'pozitif/negatif uyumsuzluk' -> kind, soruda verilmeyen
                         pivot/eşik/tolerans varsayılan; dönem ayrımı ya da eşikli koşulda eski detect_reversal_events
                         yerine find_indicator_events (hoca değerlendirmesi, 1 Aralık 2026)
    repeated_failed_call birebir aynı hatalı çağrı yeniden çalıştırılmaz (çağrı hakkını boşa harcamasın)
    end_mismatch         ana araçlarda 'end' sorudaki en geç tarihten / ay+yıldan (ayın son günü) önce olamaz
                         (hocanın sorusu, 1 Aralık 2026: 'Mart 2026' için end=2026-03-01 verildi)
  işaretleyen (kritik sorun yoksa düzeltme istenir; düzelmezse cevap gösterilir, altına harness'ın denetim notu):
    rule_line_problems   kural satırındaki '…? evet/hayır' maddeleri araç çıktısından hesaplanan değere uymalı
                         (S1 '20 günde isabet ≥ %60? evet (%50,00)', S3 '5 günde başarı ≥ %60? evet (%56,00)');
                         eylemin kendisi action_rules.rule_action ile engelleyen olarak denetlenir
    unknown_claims       bilanço tablosunda değeri olan alan için 'bilinmiyor' (S4 'Net Borç/FAVÖK bilinmiyor')
    warning_copies       'Uyarı:' satırı araçtaki bir uyarının bozulmuş kopyası (S4 'diger 6', araçta 'diger 4')
    label_values         şablondaki etiketli ifadelerin sayısı doğru alandan gelmeli (S5 ham beta 'XU100'e göre'
                         diye yazıldı; S2 'tam dizi 85 kez')
    sector_strength_claims  'sektör güçlü/zayıf (değil)' araçtaki sektör ortancasının işaretine uymalı (prova S1)
    incomplete_claims    araçta kapanmamış olay yokken 'kapanmamış olay' satırı yazılmamalı (prova S3)
  araç aşamasında bir kez hatırlatma:
    missing_evidence     catch-up backtest'i yapılan hissenin temel verisi alınmadıysa get_fundamental_metrics istenir
                         (prova S1: 'kalıcı mı geçici mi' ayrımı için)
Hiçbiri yeni sayı üretmez; mesajlardaki doğru değerler araç çıktısından aynen alınır.
"""
import difflib
import json
import re

from src.harness.action_rules import _ok_outputs, rule_checks
from src.mcp_server.pattern_tr import _fold


def _tr(x, d: int = 2) -> str:
    return "bilinmiyor" if x is None else f"{x:.{d}f}".replace(".", ",")


def _num(tok: str):
    """'-%1,43' '−0,07' '1,71' '85' -> float (yüzde işareti atılır)."""
    t = tok.replace("−", "-").replace("%", "").replace(" ", "")
    neg = t.startswith("-")
    t = t.lstrip("-+").replace(".", "").replace(",", ".") if "," in t else t.lstrip("-+")
    try:
        v = float(t)
    except ValueError:
        return None, 0
    return (-v if neg else v), (len(t.split(".")[1]) if "." in t else 0)


def _matches(x: float, d: int, cands) -> bool:
    return any(c is not None and round(c * k, d) == round(x, d) for c in cands for k in (1, 100))


# ---------------------------------------------------------------- kural satırı (işaretleyen)
def rule_line_problems(text: str, outputs: list, action: str) -> list:
    checks = rule_checks(outputs, action)
    line = next((l for l in (text or "").splitlines() if "Kural kontrolü" in l), None)
    if not checks or not line:
        return []
    out = []
    for item in line.split(":", 1)[1].split("·"):
        m = re.search(r"(.+?)\?\s*(evet|hayır)\b", item)
        if not m:
            continue
        for stem, truth in checks:
            if truth is not None and re.search(stem, m.group(1)):
                if (m.group(2) == "evet") != truth:
                    out.append(f"kural satırında '{item.strip()[:70]}' yanlış: araç çıktısına göre "
                               f"{'evet' if truth else 'hayır'}")
                break
    return out


COND_FAMILIES = {   # aile -> (soru kalıbı, {sorudaki kelime kökü: koşul belirteci})
    "st": (r"supertrend\w*\s+(?:\w+\s+){0,2}?(yukari|yuksel|asagi|dus)",
           {"yukari": "st_yukari", "yuksel": "st_yukari", "asagi": "st_asagi", "dus": "st_asagi"}),
    "bulut": (r"bulut\w*\s+(ust|alt|ic)", {"ust": "bulut_ustu", "alt": "bulut_alti", "ic": "bulut_ici"}),
    "rsi": (r"rsi\w*\s+(?:\w+\s+){0,1}?(dip|tepe)", {"dip": "rsi_dip", "tepe": "rsi_tepe"}),
    "hacim": (r"(yuksek|normal)\s+hacim|hacim\w*\s+(yuksek|normal)", {"yuksek": "hacim_yuksek",
                                                                     "normal": "hacim_normal"}),
    "kama": (r"kama\w*\s+(?:\w+\s+){0,1}?(yukselen|dusen|yatay)",
             {"yukselen": "kama_yukselen", "dusen": "kama_dusen", "yatay": "kama_yatay"}),
}


def condition_mismatch(question: str, call: dict):
    """detect_reversal_events koşulları soruyla çelişiyorsa hata metni, değilse None."""
    if call.get("name") != "detect_reversal_events":
        return None
    try:
        conds = json.loads(call.get("arguments") or "{}").get("conditions") or []
    except ValueError:
        return None
    toks = {t for c in conds for t in str(c).split("+")}
    q = _fold(question or "")
    for fam, (pat, words) in COND_FAMILIES.items():
        asked = {words[next(w for w in m.groups() if w)] for m in re.finditer(pat, q)}
        if len(asked) != 1:
            continue                                  # soruda yok ya da iki yön birden: denetlenmez
        want = next(iter(asked))
        wrong = sorted(t for t in toks if t in words.values() and t != want)
        if wrong:
            return (f"conditions soruyla uyuşmuyor: soruda {want} koşulu isteniyor, çağrıda {', '.join(wrong)} var; "
                    "koşulları sorudaki gibi yaz.")
    return None


# ---------------------------------------------------------------- soru-parametre uyumu (engelleyen)
# Hocanın soruları + görülmemiş varyantlar (1 Aralık 2026, genelleştirme sonrası değerlendirme): araç doğru seçildi ama
# parametreler soruyla uyuşmadı (soruda olmayan 'close>sma_200' eklendi; 'hacim z-skoru 2'nin üzerinde' atlandı;
# 'pozitif uyumsuzluk' için kind='bearish'; soruda verilmeyen pivot=10; 'yılları ayrı ayrı ver' için periods yok; dönem
# ayrımı istenen soruda eski detect_reversal_events). Denetim sorunun kendisine bakar, soruya özel değildir: koşul
# dilindeki her sütun ailesinin Türkçe adı (göstergenin sözlüğü) soruda aranır.
_CMP = r"(?:\ben\s+dar\w*|\ben\s+genis\w*|\bdaral\w*|\buzerin\w*|\bustun\w*|\baltin\w*|\byukari\s+kes\w*|\basagi\s+kes\w*|\bkes\w*|\bin(?:di|er|en|me|ince)\w*|<=?|>=?)"
_STOP = re.compile(r"\s+(?:ve|veya|ya da|ile|iken)\s+|[.,;:?!]")
FAMILY_TR = {   # sütun ön eki -> (aile adı, sorudaki karşılığı); sma/ema numarası _family'de eklenir
    "bb_bandwidth": ("Bollinger bant genişliği", r"bant\s+genislig\w*|bandwidth|\bsqueeze|bant\s+daral\w*"),  # 'bb_'den önce
    "rsi": ("RSI", r"\brsi|asiri\s+(?:alim|satim)"),
    "bb_": ("Bollinger", r"bollinger|\bbant\w*|\bband[aiu]\w*"),
    "macd": ("MACD", r"\bmacd"),
    "atr": ("ATR", r"\batr\b"),
    "kama": ("KAMA", r"\bkama\b"),
    "supertrend": ("Supertrend", r"super\s*trend"),
    "st_dir": ("Supertrend", r"super\s*trend"),
    "vol_z": ("hacim z-skoru", r"z\s*-?\s*skor\w*"),
    "vol_ratio": ("hacim/ortalama oranı", r"hacm\w*\s+(?:\w+\s+){0,3}?ortalama\w*|ortalama\s+hacm\w*"),
    "volume": ("hacim", r"\bhacim"),
    "ret_": ("getiri", r"getiri"),
    "vol_20d": ("oynaklık", r"oynaklik|volatilite"),
}
TOUCH_RE = re.compile(r"\bdokun\w*")
FOLLOW_RE = re.compile(r"kirilim\w*|\bkiril\w*|hangi\s+yon\w*|hangi\s+taraf\w*|\bardindan|\btakiben")
FAIL_RE = re.compile(r"\bsahte\w*|yaniltic\w*|basarisiz\s+kirilim\w*")
OR_RE = re.compile(r"(?i)_or_|\bor\b|\bveya\b|_veya_|\|\|")
MOVE_WORDS = {"fall": r"\bdusus\w*|\bdustu\w*|\bgerile\w*|\bcokus\w*|\bkayb\w*|\bsatis\s+dalga\w*",
              "rise": r"\byukselis\w*|\byukseldi\w*|\bralli\w*|\btirmanis\w*|\bartis\w*"}
SPLIT_RE = re.compile(r"ayri\s+ayri|\bayri\s+(?:ver|hesapla|goster|incele|ozet)|\bayir\w*|\brejim\w*|donem\s+donem"
                      r"|yil\s+yil")
OOS_RE = re.compile(r"orneklem\s+disi|out[- ]of[- ]sample|\boos\b")
KIND_WORDS = {"bullish": r"\bpozitif|\bbullish|\bboga|\bolumlu", "bearish": r"\bnegatif|\bbearish|\bayi\b|\bolumsuz"}
DEFINITION_PARAMS = {   # tanım parametreleri: soruda verilmediyse aracın varsayılanı (sistem istemi kural 2)
    "find_rsi_divergence": ("pivot", "min_rsi_diff", "price_tol", "max_gap"),
    "find_support_resistance": ("tolerance",),
    "run_backtest": ("cost",),
}


HORIZON_DEFAULTS = {"find_indicator_events": [10, 20], "find_rsi_divergence": [20]}
_HORIZON_RE = re.compile(r"(?<!son )(?<![\d.,])(\d{1,3})((?:\s*(?:,|ve|ile|veya|ya da)\s*\d{1,3})*)\s+(?:islem\s+)?gun")


def _question_horizons(q: str) -> set:
    """'5 ve 10 işlem günü sonraki', 'sonraki 20 işlem gününde' -> {5, 10} / {20}. 'son 3 işlem günü' ufuk değildir."""
    out = set()
    text = _DATES_TEXT.sub(" ", q)
    for m in _HORIZON_RE.finditer(text):
        if re.search(DEF_WORDS, text[max(0, m.start() - 25):m.start()]):     # 'pivot penceresi 8 gün' tanımdır
            continue
        out |= {int(x) for x in re.findall(r"\d{1,3}", m.group(1) + m.group(2))}
    return {h for h in out if 0 < h <= 250}


def _is_number(x: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?", x))


def _flip(op: str) -> str:
    return {">": "<", ">=": "<=", "<": ">", "<=": ">="}[op]


FAMILY_COLS = {"bb_bandwidth": "bb_bandwidth", "rsi": "rsi_14", "bb_": "bb_lower / bb_upper / bb_mid / bb_bandwidth / bb_pctb", "macd": "macd / macd_signal",
               "atr": "atr_14", "kama": "kama / kama_slope", "supertrend": "supertrend / st_dir", "st_dir": "st_dir",
               "vol_z": "vol_z_20", "vol_ratio": "vol_ratio_20", "volume": "volume", "ret_": "ret_1d / ret_5d",
               "vol_20d": "vol_20d"}
PRICE_WORDS = ((r"kapanis", "close"), (r"en\s+dusuk|\bdip", "low"), (r"en\s+yuksek|\btepe", "high"))


def _suggest(name: str):
    """Bilinmeyen sütun adı ('hacim_z_skoru', 'kapanis') -> geçerli ad önerisi; yoksa None."""
    t = _fold(re.sub(r"[_\-]+", " ", name))
    for key, (_, pat) in FAMILY_TR.items():
        if re.search(pat, t):
            return FAMILY_COLS.get(key)
    m = re.search(r"\b(sma|ema)\s*(\d+)", t)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return next((col for pat, col in PRICE_WORDS if re.search(pat, t)), None)


def _way(text) -> int:
    """Koşulun yönü: 'close>bb_upper' +1, 'close<bb_mid' -1 (sayı soldaysa ters), anlaşılamazsa 0."""
    m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+(?:[.,]\d+)?)\s*(>=|<=|>|<|crosses_above|crosses_below)\s*\S", str(text or ""))
    if not m:
        return 0
    up = m.group(2) in (">", ">=", "crosses_above")
    return (1 if up else -1) * (-1 if _is_number(m.group(1)) else 1)


def _family(col: str):
    """Koşul sütunu -> (aile adı, sorudaki kalıp); fiyat sütunları ve bilinmeyenler None."""
    m = re.fullmatch(r"(sma|ema)_(\d+)", col)
    if m:
        kind, n = m.groups()
        alt = "basit" if kind == "sma" else "ussel"
        return (f"{kind.upper()}{n}", rf"\b{kind}\s*[-(]?\s*{n}\b|\b{n}\s*(?:gunluk|gun)\w*\s+(?:{alt}\s+)?"
                                      rf"(?:hareketli\s+)?ortalama")
    for pre, fam in FAMILY_TR.items():
        if col.startswith(pre):
            return fam
    return None


DEF_WORDS = r"pivot\w*|pencere\w*|esik\w*|fark\w*|toleran\w*|aralik\w*|arayla|maliyet\w*|komisyon\w*"


def _definition_numbers(q: str) -> set:
    """Tanım parametresi olarak verilen sayılar: bir tanım kelimesinin (pivot, pencere, eşik, fark, tolerans, aralık,
    maliyet) 30 karakter yakınındaki sayılar. Sorudaki başka sayılar ('10 işlem günü sonra') tanım sayılmaz."""
    rest = WRITTEN_DMY.sub(" ", _DATES_TEXT.sub(" ", q))
    out = set()
    for m in re.finditer(DEF_WORDS, rest):
        win = rest[max(0, m.start() - 30):m.end() + 30]
        out |= {float(x.replace(",", ".")) for x in re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?", win)}
    return out


def _asked_conditions(q: str) -> dict:
    """Soruda karşılaştırmayla verilen göstergeler: {sütun kalıbı: (aile adı, {eşikler}, yön)}.
    'RSI(14) 80'in üzerine' -> rsi; 'hacim z-skoru 2'nin üzerinde' -> vol_z; 'SMA50'yi aşağı kesti' -> sma_50 (kes)."""
    out = {}
    fams = dict(FAMILY_TR)
    for kind in ("sma", "ema"):
        for n in set(re.findall(rf"\b{kind}\s*[-(]?\s*(\d+)\b", q)):
            fams[f"{kind}_{n}"] = _family(f"{kind}_{n}")
    for key, (name, pat) in fams.items():
        if key in ("volume", "ret_", "st_dir"):          # hacim (z-skoru değil) ve getiri koşul dilinde serbest ifade
            continue
        for m in re.finditer(pat, q):
            tail = re.sub(r"\([^)]*\)", " ", q[m.end():m.end() + 90])[:50]       # parantez içi ('RSI(14)', tanım) atlanır
            tail = _STOP.split(tail, maxsplit=1)[0]
            c = re.search(rf"(?:(\d+(?:[.,]\d+)?)\D{{0,8}}?)?({_CMP})", tail)
            if not c or (c.group(2).startswith("in") and not c.group(1)):      # 'indi' eşiksiz karşılaştırma değil
                continue
            nums, way = out.get(key, (name, set(), None))[1:]
            num = c.group(1)
            if not num and c.group(2)[0] in "<>":                        # 'RSI(14) < 30': eşik işaretten sonra
                after = re.match(r"\s*(\d+(?:[.,]\d+)?)", tail[c.end():])
                num = after and after.group(1)
            if num:
                nums = nums | {float(num.replace(",", "."))}
            word = c.group(2)
            if re.match(r"altin|in|<", word) and way is None:
                way = "below"                         # yalnızca örnek mesajın yönü için
            if re.match(r"en\s+dar|daral", word):
                way = "low_pct"                       # göreli: dönemin en düşük dilimi
            elif re.match(r"en\s+genis", word):
                way = "high_pct"
            if "kes" in word:
                way = "crosses_above" if "yukari" in word else "crosses_below" if "asagi" in word else "crosses"
            out[key] = (name, nums, way)
    return out


def argument_mismatch(question: str, call: dict):
    """Araç parametreleri soruyla uyuşmuyorsa hata metni (araç çalıştırılmaz, model düzeltir), uyuyorsa None.
      koşullar  find_indicator_events / run_backtest(indicator_rule): her koşul sütunu soruda geçmeli; soruda
                karşılaştırmayla verilen gösterge koşullarda olmalı, eşiği sorudaki sayı, 'keser' ise crosses_*
      dönem     soruda 'ayrı ayrı / rejim / ayır' -> periods; 'örneklem dışı' -> oos_start
      yön       find_rsi_divergence: 'pozitif' -> bullish, 'negatif' -> bearish
      tanım     soruda sayısı geçmeyen tanım parametresi (pivot, eşik, tolerans) yazılmaz, varsayılan kullanılır
      eski araç detect_reversal_events: soruda dönem ayrımı ya da sayısal eşikli koşul varsa find_indicator_events"""
    name = call.get("name")
    try:
        args = json.loads(call.get("arguments") or "{}")
    except ValueError:
        return None
    if not isinstance(args, dict):
        return None
    q = _fold(question or "")
    asked = _asked_conditions(q)
    problems = []

    if name == "detect_reversal_events":
        free = [str(x) for x in ([args.get("event")] + list(args.get("conditions") or [])) if x]
        if SPLIT_RE.search(q) or any(nums or way for _, nums, way in asked.values()) or any(
                re.search(r"[<>=]|\bp\d{1,2}\b|crosses|bandwidth|pctb|close|sma_|ema_|vol_", x) for x in free):
            return ("detect_reversal_events yalnızca hazır olay türleri içindir; bu soru serbest koşul, eşik ya da dönem "
                    "ayrımı istiyor: find_indicator_events kullan (conditions koşul dili, ör. ['low<=bb_lower']; göreli "
                    "eşik 'bb_bandwidth<=p10'; olaydan sonraki kırılım için then; dönemler için periods).")
        return None

    if name in ("find_indicator_events", "run_backtest"):
        if name == "run_backtest" and args.get("strategy") != "indicator_rule":
            return None
        conds = args.get("conditions") or []
        parsed = []
        for c in conds if isinstance(conds, list) else [conds]:
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+(?:[.,]\d+)?)\s*"
                         r"(>=|<=|>|<|crosses_above|crosses_below)\s*([A-Za-z_][A-Za-z0-9_]*|-?\d+(?:[.,]\d+)?)\s*$",
                         str(c))
            if m:                                         # biçimi bozuk koşulu araç kendi hatasıyla anlatır
                parsed.append((m.group(1).lower(), m.group(2), m.group(3).lower(), str(c)))
        conds_ok = len(parsed) >= len(conds if isinstance(conds, list) else [conds])
        if not conds_ok:
            # Biçimi bozuk koşul (Türkçe ifade): biçim uyarısı + bozuk metinde bile geçmeyen sorudaki koşul türleri için
            # sütun adı (2 Aralık 2026, S3). Bozuk metinde geçen tür için 'yok' denmez (H2: 'RSI 30'a indi' yazılmıştı).
            good = {p_[3] for p_ in parsed}
            bad_raw = [str(x) for x in (conds if isinstance(conds, list) else [conds]) if str(x) not in good]
            problems.append("koşul biçiminde olmayan ifade: " + ", ".join(f"'{x}'" for x in bad_raw)
                            + " (Türkçe ifade değil; '<sütun> <işlem> <değer ya da sütun>' yaz, ör. 'close>bb_upper'; "
                            "sütunlar: close, high, low, volume, rsi_14, bb_upper, bb_lower, bb_mid, bb_bandwidth, "
                            "sma_20/50/200, ema_20/50, macd, vol_z_20, vol_ratio_20; işlem: > >= < <= crosses_above "
                            "crosses_below)")
            folded = _fold(" ".join(bad_raw))
            for key, (fam_name, nums, way) in asked.items():
                pat = FAMILY_TR[key][1] if key in FAMILY_TR else _family(key)[1]
                if re.search(pat, folded) or any(col.startswith(key) for p_ in parsed for col in (p_[0], p_[2])):
                    continue
                col = FAMILY_COLS.get(key, key)
                first = col.split(" / ")[0]
                ex = (f"{first}<=p10" if way == "low_pct" else f"{first}>=p90" if way == "high_pct" else first)
                problems.append(f"soruda {fam_name} koşulu var; sütun adı: {col} (ör. '{ex}')")
        from src.indicators.conditions import PRICE
        from src.mcp_server.tools import INDICATORS
        valid = set(INDICATORS) | set(PRICE)
        for left, op, right, text in parsed:
            for x in (left, right):
                if not _is_number(x) and x not in valid and not re.fullmatch(r"p\d{1,2}", x) and (g := _suggest(x)):
                    problems.append(f"'{x}' geçerli bir sütun adı değil; bunu mu demek istedin: {g}")
        used = {}
        for left, op, right, text in (parsed if conds_ok else []):
            for col in (left, right):
                fam = _family(col)
                if fam is None:
                    continue
                used.setdefault(col, []).append((left, op, right))
                if not re.search(fam[1], q):
                    problems.append(f"'{text}' koşulundaki {fam[0]} soruda geçmiyor; soruda olmayan koşul ekleme")
        for key, (fam_name, nums, way) in (asked.items() if conds_ok else []):
            hits = [c for col, cs in used.items() if col.startswith(key) for c in cs]
            if not hits:
                need = f" (eşik {', '.join(_tr(n, 2).rstrip('0').rstrip(',') for n in sorted(nums))})" if nums else ""
                col = FAMILY_COLS.get(key, key)
                first = col.split(" / ")[0]
                ex = (f"{first}<=p10" if way == "low_pct" else f"{first}>=p90" if way == "high_pct" else
                      f"{first}{'<' if way == 'below' else '>'}{_tr(min(nums), 2).rstrip('0').rstrip(',')}" if nums
                      else f"{first}...")
                problems.append(f"soruda {fam_name} koşulu var{need}, conditions'ta yok; sütun adı: {col} (ör. '{ex}')")
                continue
            if nums:
                got = {float(x.replace(",", ".")) for l, _, r in hits for x in (l, r) if re.fullmatch(r"-?\d+(?:[.,]\d+)?", x)}
                if got and not got & nums:
                    problems.append(f"{fam_name} eşiği soruyla uyuşmuyor: soruda "
                                    f"{', '.join(_tr(n, 2).rstrip('0').rstrip(',') for n in sorted(nums))}, çağrıda "
                                    f"{', '.join(_tr(n, 2).rstrip('0').rstrip(',') for n in sorted(got))}")
            if way and way.startswith("crosses") and not any(op == way or (way == "crosses" and op.startswith("crosses"))
                                                               for _, op, _ in hits):
                problems.append(f"soruda {fam_name} için kesişme ('keser') var; '{way if way != 'crosses' else 'crosses_above/crosses_below'}' "
                                "işlemini kullan")
        bounds = {}                                       # aynı göstergeye zıt koşullar boş ya da tek nokta aralık
        for left, op, right, _ in (parsed if conds_ok else []):
            if op.startswith("crosses"):
                continue
            col, num, o = (left, right, op) if _is_number(right) else (right, left, _flip(op))
            if _is_number(col) or not _is_number(num):
                continue
            lo, hi = bounds.get(col, (None, None))
            v = float(num.replace(",", "."))
            if o in (">", ">="):
                lo = v if lo is None else max(lo, v)
            else:
                hi = v if hi is None else min(hi, v)
            bounds[col] = (lo, hi)
        for col, (lo, hi) in bounds.items():
            if lo is not None and hi is not None and lo >= hi:
                problems.append(f"{col} için alt sınır {_tr(lo, 2)} ve üst sınır {_tr(hi, 2)}: bu koşullar birlikte "
                                f"yalnızca eşit ya da hiçbir günü seçmez; 'X'e indi ya da altına düştü' tek koşuldur "
                                f"({col}<=X)")
        raw = [str(x) for x in (conds if isinstance(conds, list) else [conds])]
        for x in raw:
            if re.match(r"^\s*(crosses_above|crosses_below|[<>]=?)\s*\S", x):
                problems.append(f"'{x}' koşulunun sol tarafı eksik; ör. 'close {x.strip()}'")
        if any(OR_RE.search(x) for x in raw):
            problems.append("koşul dilinde 'veya' yok: aynı gün sağlanacak koşulları ayrı yaz; olaydan sonraki yukarı/"
                            "aşağı ayrımı için then={'yukarı': ..., 'aşağı': ...} kullan")
        if name == "find_indicator_events" and args.get("then") and not FOLLOW_RE.search(q):
            problems.append("soruda olaydan sonraki ikinci bir koşul (kırılım, 'hangi yöne', 'ardından') sorulmuyor: "
                            "then yazma, getiriler olay gününden ölçülsün")
        th, fi = args.get("then"), args.get("fail_if")
        if name == "find_indicator_events" and isinstance(th, dict) and isinstance(fi, dict):
            for lab, fc in fi.items():                # sahte = geri dönüş: fail_if, then ile ters yönde olmalı
                a, b = _way(th.get(lab)), _way(fc)
                if a and b and a == b:
                    want = "<" if a > 0 else ">"
                    problems.append(f"fail_if['{lab}'] takip koşuluyla aynı yönde ('{fc}'); sahte kırılım fiyatın geri "
                                    f"dönmesidir, ters yönde yaz (ör. 'close{want}bb_mid')")
        if name == "find_indicator_events" and args.get("fail_if") and not FAIL_RE.search(q):
            problems.append("soruda sahte/yanıltıcı kırılım sorulmuyor: fail_if yazma")
        if conds_ok and TOUCH_RE.search(q):
            bands = {r if l in ("close", "low", "high") else l: l if l in ("close", "low", "high") else r
                     for l, _, r, _ in parsed if "bb_upper" in (l, r) or "bb_lower" in (l, r)}
            for band, px in bands.items():
                need = "low" if band == "bb_lower" else "high"
                if px == "close" and need not in bands.values():
                    op = "<=" if need == "low" else ">="
                    problems.append(f"soruda banda dokunma var: dokunma gün içi fiyatla ölçülür ('{need}{op}{band}'); "
                                    "bu, kapanışın bandın dışında kaldığı günleri de kapsar")
        if name == "find_indicator_events" and SPLIT_RE.search(q) and not args.get("periods"):
            problems.append("soruda dönemlere/rejimlere ayrı sonuç isteniyor: periods ile sorudaki her dönemi ayrı ver "
                            "([[başlangıç, bitiş], [başlangıç, bitiş]], tarihler sorudan; yıl -> 01-01 ile 12-31)")
        if name == "run_backtest" and OOS_RE.search(q) and not args.get("oos_start"):
            problems.append("soruda örneklem dışı dönem var: oos_start'ı sorudaki örneklem dışı başlangıcıyla yaz")

    if name in HORIZON_DEFAULTS:
        asked_h = _question_horizons(q)
        got_h = args.get("horizons") or HORIZON_DEFAULTS[name]
        try:
            got_h = {int(h) for h in (got_h if isinstance(got_h, list) else [got_h])}
        except (TypeError, ValueError):
            got_h = set()
        miss = sorted(asked_h - got_h)
        if miss:
            problems.append(f"soruda {', '.join(map(str, miss))} işlem günü soruluyor: horizons bunları içermeli "
                            f"(ör. horizons={sorted(asked_h | got_h)})")

    if name == "analyze_price_move":
        want = {k for k, pat in MOVE_WORDS.items() if re.search(pat, q)}
        mode = args.get("mode") or "rise"
        if len(want) == 1 and mode != "calendar" and mode not in want:
            w = next(iter(want))
            problems.append(f"soruda {'düşüş' if w == 'fall' else 'yükseliş'} analiz ediliyor: mode='{w}'")

    if name == "find_rsi_divergence":
        want = {k for k, pat in KIND_WORDS.items() if re.search(pat, q)}
        kind = args.get("kind") or "bearish"
        if len(want) == 1 and kind not in want:
            w = next(iter(want))
            problems.append(f"soruda {'pozitif' if w == 'bullish' else 'negatif'} uyumsuzluk soruluyor: kind='{w}'")

    if name in DEFINITION_PARAMS:
        import inspect
        from src.mcp_server import tools as T
        sig = inspect.signature(getattr(T, name)).parameters
        qnums = _definition_numbers(q)
        for p in DEFINITION_PARAMS[name]:
            v = args.get(p)
            if v is None or p not in sig:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            default = sig[p].default
            if default is not None and abs(v - float(default)) < 1e-12:
                continue
            if not any(abs(v - n) < 1e-9 or abs(v * 100 - n) < 1e-9 for n in qnums):
                problems.append(f"{p}={args.get(p)} soruda verilmedi; tanım parametresini yazma, aracın varsayılanını "
                                f"({default}) kullan")
    if not problems:
        return None
    return "parametreler soruyla uyuşmuyor: " + "; ".join(dict.fromkeys(problems)) + "."


# ---------------------------------------------------------------- dönem başlangıcı (engelleyen)
DATA_START = "2024-01-01"            # sistem istemi kural 2: soruda başlangıç yoksa veri döneminin başı
START_TOOLS = ("get_macro_context", "detect_reversal_events", "test_weekday_pattern", "run_backtest",
               "calculate_fundamental_change", "find_indicator_events", "find_rsi_divergence", "analyze_price_move")     # dönem istatistiği veren ana araçlar (yardımcı çağrılar serbest)
_TR_MONTHS = ("ocak", "subat", "mart", "nisan", "mayis", "haziran", "temmuz", "agustos", "eylul", "ekim", "kasim",
              "aralik")
WRITTEN_DMY = re.compile(r"(?<!\d)(\d{1,2})\s+(" + "|".join(_TR_MONTHS) + r")\s+(\d{4})(?!\d)")
YEAR_WORD = re.compile(r"(?<![\d./-])(?:19|20)\d\d(?![\d./-]\d)")
MONTH_WORD = re.compile(r"\b(?:" + "|".join(_TR_MONTHS) + r")\b")
_DATES_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}|\d{4}[./]\d{1,2}[./]\d{1,2}|\d{1,2}[./]\d{1,2}[./]\d{4}")
RELATIVE = re.compile(r"\b(?:son|gecen|bu|onceki)\s+(?:\d+\s+)?(?:islem\s+)?(?:gun|seans|hafta|ay|yil|sene|ceyrek|donem)"
                      r"|yilbasi|basindan|itibaren|\bberi\b|sonrasi|oncesi")


def _question_dates(question: str) -> set:
    from src.agents.validate import dates_in
    out = {iso for iso, _ in dates_in(question or "")}
    for d, mon, y in WRITTEN_DMY.findall(_fold(question or "")):
        try:
            out.add(f"{int(y):04d}-{_TR_MONTHS.index(mon) + 1:02d}-{int(d):02d}")
        except ValueError:
            pass
    return out


def start_mismatch(question: str, call: dict, asof: str):
    """Ana araçlarda 'start' sorudan gelmeli (prova 30 Kasım 2026: duyurudaki S5 'Bugün 10.09.2026 ... yarın'
    sorusunda model get_macro_context'i 2026-09-09 başlangıçla çağırdı, kur-hisse ilişkisi hesaplanamadı). Soruda
    analiz tarihi dışında tarih, yıl, ay ya da göreli dönem ('son 3 ay', '... beri') yoksa start = 2024-01-01 olmalı;
    soruda tarih varsa start o tarihlerden biri ya da 2024-01-01 olmalı. Yıl/ay/göreli ifade varsa denetlenmez.
    start verilmemişse denetlenmez. Uymuyorsa hata metni, uyuyorsa None."""
    if call.get("name") not in START_TOOLS:
        return None
    try:
        start = json.loads(call.get("arguments") or "{}").get("start")
    except ValueError:
        return None
    if not start or not isinstance(start, str):
        return None
    start = start.strip()[:10]
    q = _fold(question or "")
    dates = _question_dates(question) - {str(asof)[:10]}
    rest = WRITTEN_DMY.sub(" ", _DATES_TEXT.sub(" ", q))           # tarihler çıkarıldıktan sonra kalan metin
    if YEAR_WORD.search(rest) or MONTH_WORD.search(rest) or RELATIVE.search(q):
        return None
    allowed = dates | {DATA_START}
    if start in allowed:
        return None
    if not dates:
        return (f"start soruyla uyuşmuyor: soruda dönem başlangıcı yok (analiz tarihi {str(asof)[:10]} bir dönem "
                f"değildir); kural 2: start={DATA_START} kullan.")
    return (f"start soruyla uyuşmuyor: soruda tarih olarak {', '.join(sorted(dates))} geçiyor, "
            f"çağrıda {start} var; sorudaki tarihi aynen yaz (soruda başlangıç yoksa {DATA_START}).")


# ---------------------------------------------------------------- aynı hatalı çağrı (engelleyen)
def repeated_failed_call(outputs: list, call: dict):
    """Birebir aynı (ad + argümanlar) çağrı daha önce hata verdiyse yeniden çalıştırılmaz (1 Aralık 2026: model
    geçersiz bir çağrıyı aynen tekrarlayıp çağrı hakkını bitirdi). Hata metni ya da None."""
    def key(name, args):
        try:
            return name, json.dumps(json.loads(args or "{}"), sort_keys=True)
        except ValueError:
            return name, str(args)
    k = key(call.get("name"), call.get("arguments"))
    prev = [o for o in outputs if not o.get("ok") and key(o.get("name"), o.get("arguments")) == k]
    if not prev:
        return None
    return ("bu çağrı az önce aynı argümanlarla hata verdi; aynısını tekrarlama. Hata mesajındaki geçerli değerlerle "
            f"argümanları değiştir. Önceki hata: {str(prev[-1].get('error'))[:200]}")


# ---------------------------------------------------------------- dönem sonu (engelleyen)
MONTH_YEAR = re.compile(r"\b(" + "|".join(_TR_MONTHS) + r")\s+((?:19|20)\d\d)\b")


def _required_end(question: str, asof: str):
    """Sorudaki en geç tarih: yazılı tarih aynen, 'Mart 2026' gibi ay+yıl ayın son günü; analiz tarihine kırpılır."""
    import calendar
    ends = set(_question_dates(question))
    for mon, y in MONTH_YEAR.findall(WRITTEN_DMY.sub(" ", _fold(question or ""))):   # '1 Mart 2026' tam tarihtir
        m = _TR_MONTHS.index(mon) + 1
        ends.add(f"{int(y):04d}-{m:02d}-{calendar.monthrange(int(y), m)[1]:02d}")
    if not ends:
        return None
    return min(max(ends), str(asof)[:10])


def end_mismatch(question: str, call: dict, asof: str):
    """Ana araçlarda 'end' sorudaki dönemin sonundan önce olmamalı (1 Aralık 2026, hocanın sorusu: 'Eylül 2025 ve
    Mart 2026' sorusunda model end=2026-03-01 verdi, Mart olayını hiç görmedi). Soruda tarih ya da ay+yıl varsa
    end ≥ en geç tarih (ay için ayın son günü; analiz tarihine kırpılır). end verilmemişse ya da soruda tarih yoksa
    denetlenmez. Uymuyorsa hata metni, uyuyorsa None."""
    if call.get("name") not in START_TOOLS:
        return None
    try:
        end = json.loads(call.get("arguments") or "{}").get("end")
    except ValueError:
        return None
    if not end or not isinstance(end, str):
        return None
    need = _required_end(question, asof)
    if need is None or end.strip()[:10] >= need:
        return None
    return (f"end soruyla uyuşmuyor: soruda dönem {need} tarihine kadar uzanıyor, çağrıda end={end.strip()[:10]} var; "
            f"end={need} kullan (ay adı geçiyorsa ayın tamamı kapsanmalı).")


# ---------------------------------------------------------------- işaretleyen
UNKNOWN_FIELDS = (("Net Borç/FAVÖK bilinmiyor", "nd_ebitda", "Net Borç/FAVÖK"),
                  ("FAVÖK marjı bilinmiyor", "ebitda_margin_q", "FAVÖK marjı"),
                  ("yıllık fark bilinmiyor", "ebitda_margin_chg", "yıllık FAVÖK marjı farkı"))


def unknown_claims(text: str, outputs: list) -> list:
    t = (_ok_outputs(outputs).get("calculate_fundamental_change") or {}).get("quarters")
    if not isinstance(t, dict) or "columns" not in t:
        return []
    rows = {str(r[0])[:7].replace("-", "/"): dict(zip(t["columns"], r)) for r in t["rows"]}
    out = []
    for phrase, col, name in UNKNOWN_FIELDS:
        bad = []
        for line in (text or "").splitlines():
            m = re.match(r"\s*-\s*(\d{4}/\d{2})\b", line)
            if m and phrase in line and rows.get(m.group(1), {}).get(col) is not None:
                v = rows[m.group(1)][col]
                bad.append(f"{m.group(1)} = {_tr(v * 100 if col != 'nd_ebitda' else v)}"
                           + ("" if col == "nd_ebitda" else " puan" if col == "ebitda_margin_chg" else "%"))
        if bad:
            out.append(f"'{phrase}' yazılmış ama araç tablosunda değer var ({len(bad)} çeyrek; "
                       + "; ".join(bad[:4]) + (" ..." if len(bad) > 4 else "") + ")")
    return out


def _warnings(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "warning" and isinstance(v, str) and v:
                acc.append(v)
            elif k == "warnings" and isinstance(v, list):
                acc += [w for w in v if isinstance(w, str)]
            else:
                _warnings(v, acc)
    elif isinstance(o, list):
        for x in o:
            _warnings(x, acc)
    return acc


def warning_copies(text: str, outputs: list) -> list:
    norm = lambda s: re.sub(r"\s+", " ", s).strip().rstrip(".").strip()
    tool = [norm(w) for w in _warnings(list(_ok_outputs(outputs).values()), [])]
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"\s*-\s*Uyarı:\s*(.+)$", line)
        if not m or not tool:
            continue
        w = norm(m.group(1))
        if w in tool:
            continue
        near = difflib.get_close_matches(w, tool, n=1, cutoff=0.8)
        if near:                                       # bozulmuş kopya (model kendi uyarısını yazdıysa karışılmaz)
            out.append(f"'Uyarı: {w[:80]}' araçtaki uyarının aynısı değil; araçtaki metin: '{near[0]}'")
    return out


def _fx(got):
    return ((got.get("get_macro_context") or {}).get("fx_relation") or {}).get("daily") or {}


def _week(got, field):
    o = got.get("test_weekday_pattern") or {}
    return [x.get(field) for part in ("in_sample", "out_of_sample", "results") for x in (o.get(part) or {}).values()
            if isinstance(x, dict)]


def _rank(got, field):
    r = got.get("rank_sector_relative_strength") or {}
    m = {x["ticker"]: x for x in r.get("members") or []}.get(r.get("most_behind")) or {}
    return [m.get(field)]


N = r"[-−]?%?[-−]?\d+(?:[.,]\d+)?"          # sayı: '-%1,43', '0,93' (arkasındaki virgül alınmaz)
LABELS = (   # (ifade regex'i, alan adı, doğru değer(ler)i veren fonksiyon)
    (rf"XU100'e göre fark\):\s*({N})", "fx_relation.daily.excess_vs_xu100.beta",
     lambda g: [(_fx(g).get("excess_vs_xu100") or {}).get("beta")]),
    (rf"XU100'e göre fark\):\s*{N}[^()\n]*?\(?p\s*=\s*({N})", "fx_relation.daily.excess_vs_xu100.p",
     lambda g: [(_fx(g).get("excess_vs_xu100") or {}).get("p")]),
    (r"tam dizi\s+(\d+)\s+kez", "full_pattern_count", lambda g: _week(g, "full_pattern_count")),
    (rf"bağımsızlık altında beklenen\s+({N})", "full_pattern_expected", lambda g: _week(g, "full_pattern_expected")),
    (rf"kendisi hariç akran ortancasına göre farkı\s*({N})", "lag", lambda g: _rank(g, "lag")),
    (rf"grubun tümünün ortancasına göre\s*({N})", "gap_to_sector_median",
     lambda g: _rank(g, "gap_to_sector_median")),
)


def label_values(text: str, outputs: list) -> list:
    got = _ok_outputs(outputs)
    out = []
    for pat, field, get in LABELS:
        cands = [c for c in get(got) if isinstance(c, (int, float))]
        if not cands:
            continue
        for m in re.finditer(pat, text or ""):
            x, d = _num(m.group(1))
            if x is not None and not _matches(x, d, cands):
                shown = ", ".join(str(int(c)) if float(c).is_integer() else _tr(c, 2) for c in cands)
                msg = (f"'{m.group(0)[-60:].strip()}' içindeki {m.group(1)} bu etiketin değeri değil; araç "
                       f"çıktısında {field} = {shown}")
                if msg not in out:
                    out.append(msg)
    return out


# ---------------------------------------------------------------- sektör gücü, kapanmamış olay (işaretleyen)
# Prova (30 Kasım 2026, duyurudaki S1/S3): sayılar araçta olduğu için sayı denetimi geçti, anlam ters yazıldı.
STRENGTH = re.compile(r"sektör\w*\s+(güçlü|zayıf)(?![a-zçğıöşü])(\s+değil)?", re.I)


def _pct_tr(x: float) -> str:
    return f"{'-' if x < 0 else ''}%{abs(x) * 100:.2f}".replace(".", ",")


def sector_strength_claims(text: str, outputs: list) -> list:
    """'sektör güçlü/zayıf (değil)' ifadesi rank_sector_relative_strength.sector_median işaretine uymalı (S1:
    ortanca -%1,81 iken 'sektör güçlü'; şablon: '> 0' güçlü, değilse 'sektör güçlü değil' / 'sektör zayıf')."""
    sm = (_ok_outputs(outputs).get("rank_sector_relative_strength") or {}).get("sector_median")
    if not isinstance(sm, (int, float)):
        return []
    out = []
    for m in STRENGTH.finditer(text or ""):
        strong = (m.group(1).lower() == "güçlü") != bool(m.group(2))
        if strong != (sm > 0):
            out.append(f"'{m.group(0)}' yanlış: araçta sektör ortancası {_pct_tr(sm)}, yani sektör "
                       f"{'güçlü' if sm > 0 else 'güçlü değil (ortanca > 0 değil)'}")
    return out


def _n_incomplete(o, acc: list) -> list:
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "n_incomplete" and isinstance(v, (int, float)):
                acc.append(v)
            else:
                _n_incomplete(v, acc)
    elif isinstance(o, list):
        for v in o:
            _n_incomplete(v, acc)
    return acc


def incomplete_claims(text: str, outputs: list) -> list:
    """Olay araçlarında (detect_reversal_events, run_backtest) bütün n_incomplete 0 iken 'kapanmamış olay' satırı
    yazılmamalı (S3: 'Penceresi analiz tarihinde kapanmamış olay: 51 işlem günü önceki'; 51 son olaydan beri geçen gün)."""
    seen = []                                         # bütün başarılı olay çağrıları (yalnızca sonuncusu değil)
    for o in outputs:
        if o.get("ok") and o.get("name") in ("detect_reversal_events", "run_backtest"):
            out = o.get("output")
            if isinstance(out, str):
                try:
                    out = json.loads(out)
                except ValueError:
                    continue
            seen.append(out)
    counts = _n_incomplete(seen, [])
    if not counts or any(counts):
        return []
    out = []
    for line in (text or "").splitlines():
        low = line.lower()
        if "kapanmamış" in low and "olay" in low and not re.search(r"\byok|\bhayır|\bdeğil|(?<![\d,.])0(?!\d|[,.]\d)|hiç", low):
            out.append(f"'{line.strip()[:80]}' yanlış: araç çıktısında penceresi kapanmamış olay yok "
                       "(n_incomplete hepsi 0); bu satırı sil")
    return out


# ---------------------------------------------------------------- eksik kanıt (araç aşamasında bir kez hatırlatma)
def _fundamental_tickers() -> set:
    from src.mcp_server.tools import load_universe        # get_fundamental_metrics: core_only (is_core == 1)
    u = load_universe()
    return set(u[u["is_core"] == 1]["ticker"])


def missing_evidence(outputs: list):
    """S1: catch-up backtest'i yapılan hissenin temel verisi alınmadıysa hatırlatma metni (prova: duyurudaki S1'de
    get_fundamental_metrics atlandı, 'kalıcı mı geçici mi' ayrımı cevapta yoktu; eğitim verisinde bu çağrı var).
    Eylemi değiştirmez (action_rules S1 temel veriye bakmaz)."""
    bt = next((o for o in reversed(outputs) if o.get("ok") and o.get("name") == "run_backtest"
               and (o.get("args") or {}).get("strategy") == "catch_up" and (o.get("args") or {}).get("ticker")), None)
    if bt is None:
        return None
    t = str(bt["args"]["ticker"]).upper().removesuffix(".IS")
    if t not in _fundamental_tickers():               # temel veri tablosu olmayan hisse (GARAN, ISCTR, YKBNK):
        return None                                   # hatırlatma araç hatasına ve ANALYSIS_UNSAFE'e götürdü
    if any(o.get("ok") and o.get("name") == "get_fundamental_metrics"
           and str((o.get("args") or {}).get("ticker", "")).upper().removesuffix(".IS") == t for o in outputs):
        return None
    return (f"EKSİK KANIT: {t} için geride kalmanın kalıcı mı geçici mi olduğunu ayırmak üzere temel veriler "
            f"gerekiyor. Önce get_fundamental_metrics aracını ticker={t} ve asof=analiz tarihi ile çağır, sonra "
            "cevabı yaz.")


# ---------------------------------------------------------------- alt soruların karşılığı (işaretleyen)
# Hocanın 2. sorusu (2 Aralık 2026 değerlendirmesi): 'Mart 2025 zirvesi bir uyumsuzluk muydu?' ve 'uyumsuzluğu nasıl
# tanımladığını açıkla' kısımları cevapsız kaldı; araç çıktısında hazır satırlar vardı (pivot_lines, meta.definition).
# Genel denetim: (a) soruda ay+yıl olarak geçen her ay cevapta (ay adıyla ya da o aya ait bir tarihle) geçmeli;
# (b) soruda tanım isteniyorsa ('tanımla', 'nasıl tanımladığını') araçtaki tanım metninin sayıları cevapta olmalı.
_MONTH_YEAR = re.compile(r"\b(" + "|".join(_TR_MONTHS) + r")\s+(\d{4})\b")
DEFINE_RE = re.compile(r"\btanim\w*|nasil\s+tanimla\w*")


def _definitions(outputs: list) -> list:
    out = []
    for o in outputs:
        if o.get("ok") and isinstance(o.get("output"), dict):
            meta = o["output"].get("meta") or {}
            for k in ("definition", "percentile_thresholds", "then"):
                v = meta.get(k)
                if isinstance(v, str):
                    out.append(v)
                elif isinstance(v, list):
                    out += [str(x) for x in v]
                elif isinstance(v, dict):
                    out += [f"{a}: {b}" for a, b in v.items()]
    return out


def _month_line(outputs: list, m: int, year: str):
    """Araç çıktısındaki hazır satırlardan (lines, pivot_lines, summary_lines, ...) o aya ait tarihi içeren ilki."""
    pat = re.compile(rf"\b\d{{1,2}}\.{m:02d}\.{year}\b")
    def walk(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    for o in outputs:
        if o.get("ok"):
            for t in walk(o.get("output")):
                if pat.search(t) and len(t) > 30:
                    return t[:260]
    return None


def uncovered_parts(text: str, question: str, outputs: list) -> list:
    q, a = _fold(question or ""), _fold(text or "")
    out = []
    for mon, year in dict.fromkeys(_MONTH_YEAR.findall(q)):
        m = _TR_MONTHS.index(mon) + 1
        if not (re.search(rf"\b{mon}\w*\s+{year}\b", a) or re.search(rf"\b\d{{1,2}}[./]0?{m}[./]{year}\b", a)
                or re.search(rf"\b{year}-{m:02d}-\d{{2}}\b", a)):
            line = _month_line(outputs, m, year)
            out.append(f"soruda {mon.capitalize()} {year} soruluyor, cevapta karşılığı yok; "
                       + (f"araç çıktısındaki ilgili satırı aynen aktar: '{line}'" if line else
                          "araç çıktısında o aya ait satır yok; bunu açıkça söyle"))
    if DEFINE_RE.search(q):
        for d in _definitions(outputs):
            words = {w for w in re.findall(r"[a-z]{4,}", _fold(d))}       # tanımın kelimeleri (sayılar her yerde geçer)
            if words and len(words & set(re.findall(r"[a-z]{4,}", a))) < len(words) / 2:
                out.append(f"soruda tanım isteniyor; araçtaki tanımı aynen yaz: '{d[:160]}'")
                break
    return out


# ---------------------------------------------------------------- satır bazında çıkarma (karar 4, 2 Aralık 2026)
MAX_DROP_LINES = 2


def redact_unsupported(text: str, numbers: list, dates: list):
    """Düzeltmeden sonra kalan uydurma sayı/tarihleri içeren en küçük parçayı çıkarır: önce madde içindeki ';' ile
    ayrılmış parça, parça satırın tamamıysa satır. En fazla MAX_DROP_LINES parça/satır ve içerik satırlarının en fazla
    1/3'ü; kural satırı ve ANALİTİK DURUM satırı değiştirilemez. Olursa (yeni metin, çıkarılan parçalar), olmazsa
    None. Yeni sayı üretmez, yalnızca metin siler (2 Aralık 2026, H6: uydurma dönem ifadesi bütün getirilerin
    bulunduğu satırın başındaydı; satırı silmek doğru bilgiyi de siliyordu)."""
    lines = (text or "").splitlines()
    toks = [t for t in list(numbers) + list(dates) if t]
    if not toks:
        return None
    pats = [re.compile(rf"(?<![\d,.]){re.escape(t)}(?![\d,]|\.\d)") for t in toks]
    bad = lambda x: any(p.search(x) for p in pats)
    hit = [i for i, l in enumerate(lines) if bad(l)]
    content = [l for l in lines if l.strip()]
    if not hit or len(hit) > MAX_DROP_LINES or len(hit) * 3 > len(content):
        return None
    if any("Kural kontrolü" in lines[i] or "ANALİTİK DURUM" in lines[i].upper() for i in hit):
        return None
    removed, out = [], list(lines)
    for i in list(hit):                            # önce uydurmayı içeren en küçük parantez: '(pencere … 01.06.2026)'
        spans = [m for m in re.finditer(r"\s*\([^()]*\)", lines[i]) if bad(m.group(0))]
        rest = lines[i]
        for m in reversed(spans):
            rest = rest[:m.start()] + rest[m.end():]
        if spans and not bad(rest):
            removed += [m.group(0).strip() for m in spans]
            out[i] = rest
            hit.remove(i)
    for i in hit:
        bullet = re.match(r"^(\s*[-•*]\s*)", lines[i])
        lead = bullet.group(1) if bullet else ""
        parts = lines[i][len(lead):].split("; ")
        keep = [p for p in parts if not bad(p)]
        removed += [p for p in parts if bad(p)]
        out[i] = (lead + "; ".join(keep)) if keep else None
    return "\n".join(l for l in out if l is not None), removed


# ---------------------------------------------------------------- istenmeyen parametreyi çıkarma (2 Aralık 2026)
# Model soruda istenmeyen isteğe bağlı parametreler ekleyince (then/fail_if, sorulmamış tanım ayarı) çağrı reddediliyor
# ve çağrı hakkı tükeniyordu (V6: üç ret sonra cevapsız). Yalnızca ÇIKARMA yapılır (soruda olmayanı siler, aracın
# varsayılanı kullanılır); hiçbir değer harness tarafından uydurulmaz. Çıkarılanlar modele ve ize not edilir.
def repair_call(question: str, call: dict) -> tuple:
    try:
        args = json.loads(call.get("arguments") or "{}")
    except ValueError:
        return call, []
    if not isinstance(args, dict):
        return call, []
    q, name, fixes = _fold(question or ""), call.get("name"), []
    if name == "find_indicator_events":
        if args.get("then") and not FOLLOW_RE.search(q):
            fixes.append("then (soruda olaydan sonraki kırılım sorulmuyor)")
            args.pop("then"); args.pop("within", None)
        th = args.get("then")
        conds = args.get("conditions")
        if isinstance(th, dict) and isinstance(conds, list) and len(conds) > 1:
            norm = lambda x: re.sub(r"\s+", "", str(x)).lower()
            dup = [x for x in conds if norm(x) in {norm(v) for v in th.values()}]
            if dup and len(dup) < len(conds):          # takip koşulu olay koşuluna da yazılmış: olay = kırılım günü olur
                args["conditions"] = [x for x in conds if x not in dup]
                fixes.append(f"conditions içinden {', '.join(dup)} (bu koşul then'de; olay günü değil, olaydan sonra aranır)")
        if args.get("fail_if") and (not FAIL_RE.search(q) or not args.get("then")):
            fixes.append("fail_if (soruda sahte/yanıltıcı kırılım sorulmuyor)")
            args.pop("fail_if"); args.pop("fail_days", None)
    if name in DEFINITION_PARAMS:
        import inspect
        from src.mcp_server import tools as T
        sig, qn = inspect.signature(getattr(T, name)).parameters, _definition_numbers(q)
        for p in DEFINITION_PARAMS[name]:
            v = args.get(p)
            try:
                v = float(v) if v is not None else None
            except (TypeError, ValueError):
                continue
            if v is None or p not in sig or sig[p].default is None or abs(v - float(sig[p].default)) < 1e-12:
                continue
            if not any(abs(v - n) < 1e-9 or abs(v * 100 - n) < 1e-9 for n in qn):
                fixes.append(f"{p}={args.pop(p)} (soruda verilmedi, varsayılan {sig[p].default})")
    if not fixes:
        return call, []
    return dict(call, arguments=json.dumps(args, ensure_ascii=False)), fixes


# ---------------------------------------------------------------- araçta olmayan finansal etiket (işaretleyen)
# S6 (2 Aralık 2026): bilanço tepkisi getirileri 'F/K' etiketiyle yazıldı; sayılar araçta vardı, etiket yoktu.
METRIC_LABELS = {"F/K": r"(?<![\w/])F/K(?![\w/])", "PD/DD": r"PD/DD", "FD/FAVÖK": r"FD/FAV[ÖO]K", "ROA": r"\bROA\b",
                 "Sharpe": r"\bSharpe\b", "temettü verimi": r"temett[üu]\s+verim"}
METRIC_KEYS = {"F/K": ("F/K", '"pe":', "pe_ratio"), "PD/DD": ("PD/DD", '"pb":', "pb_ratio"),   # valuation.pe / .pb "FD/FAVÖK": ("FD/FAV", "ev_ebitda"),
               "ROA": ("ROA", "roa"), "Sharpe": ("Sharpe", "sharpe"), "temettü verimi": ("temettü", "dividend")}


def foreign_metric_labels(text: str, outputs: list) -> list:
    blob = json.dumps([o.get("output") for o in outputs if o.get("ok")], ensure_ascii=False)
    out = []
    for lab, pat in METRIC_LABELS.items():
        tagged = re.search(rf"(?:{pat})\s*(?:\([^)]*\))?\s*[:=]?\s*[-−]?%?\d", text or "")   # etiket bir sayıyı adlandırıyor
        if tagged and not any(k in blob for k in METRIC_KEYS[lab]):
            out.append(f"cevapta '{lab}' etiketi var ama araç çıktısında {lab} yok; sayıları araçtaki etiketleriyle "
                       "yaz (ör. ham getiri, XU100'e göre anormal getiri)")
    return out
