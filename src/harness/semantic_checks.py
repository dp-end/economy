"""Soru modu anlam denetimleri (30 Kasım 2026, 7. tur izleri sonrası; kullanıcı kararı: karma davranış).

Sayı denetimi bir sayının araç çıktısında olup olmadığına bakar, hangi alana ait olduğuna bakmaz. 7. turda kalan
hataların hepsi buydu: sayı çıktıda var ama yanlış etiketle ya da yanlış bağlamda yazılmış. Buradaki denetimler:

  engelleyen (araç çalıştırılmaz):
    condition_mismatch   detect_reversal_events koşulları: soruda yönü tek olarak belirtilen koşul ailesi çağrıda
                         ters yönle gelirse araç çalıştırılmaz (S3: soruda 'Supertrend yukarı', çağrıda st_asagi)
    start_mismatch       ana araçlarda 'start' sorudan gelmeli; soruda dönem yoksa 2024-01-01 (prova: duyurudaki
                         S5 'Bugün 10.09.2026' sorusunda get_macro_context 2026-09-09 başlangıçla çağrıldı)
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


# ---------------------------------------------------------------- dönem başlangıcı (engelleyen)
DATA_START = "2024-01-01"            # sistem istemi kural 2: soruda başlangıç yoksa veri döneminin başı
START_TOOLS = ("get_macro_context", "detect_reversal_events", "test_weekday_pattern", "run_backtest",
               "calculate_fundamental_change")     # dönem istatistiği veren ana araçlar (yardımcı çağrılar serbest)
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
