"""Soru modu anlam denetimleri (30 Kasım 2026, 7. tur izleri sonrası; kullanıcı kararı: karma davranış).

Sayı denetimi bir sayının araç çıktısında olup olmadığına bakar, hangi alana ait olduğuna bakmaz. 7. turda kalan
hataların hepsi buydu: sayı çıktıda var ama yanlış etiketle ya da yanlış bağlamda yazılmış. Buradaki denetimler:

  engelleyen (araç çalıştırılmaz):
    condition_mismatch   detect_reversal_events koşulları: soruda yönü tek olarak belirtilen koşul ailesi çağrıda
                         ters yönle gelirse araç çalıştırılmaz (S3: soruda 'Supertrend yukarı', çağrıda st_asagi)
  işaretleyen (kritik sorun yoksa düzeltme istenir; düzelmezse cevap gösterilir, altına harness'ın denetim notu):
    rule_line_problems   kural satırındaki '…? evet/hayır' maddeleri araç çıktısından hesaplanan değere uymalı
                         (S1 '20 günde isabet ≥ %60? evet (%50,00)', S3 '5 günde başarı ≥ %60? evet (%56,00)');
                         eylemin kendisi action_rules.rule_action ile engelleyen olarak denetlenir
    unknown_claims       bilanço tablosunda değeri olan alan için 'bilinmiyor' (S4 'Net Borç/FAVÖK bilinmiyor')
    warning_copies       'Uyarı:' satırı araçtaki bir uyarının bozulmuş kopyası (S4 'diger 6', araçta 'diger 4')
    label_values         şablondaki etiketli ifadelerin sayısı doğru alandan gelmeli (S5 ham beta 'XU100'e göre'
                         diye yazıldı; S2 'tam dizi 85 kez')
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
