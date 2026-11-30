"""Gün dizisi deseninin Türkçe tarifi -> 'week:' kodu (src/mcp_server/pattern_tr, 30 Kasım 2026)."""
import pytest

from src.mcp_server import tools as T
from src.mcp_server.pattern_tr import looks_like_text, parse_tr


@pytest.mark.parametrize("text,code", [
    ("Pazartesi ve Salı yükseliş, ardından Çarşamba Perşembe Cuma düşüş", "week:UU-DDD"),
    ("Pazartesi–Salı–Çarşamba düşüş, ardından Perşembe–Cuma yükseliş", "week:DDD-UU"),
    ("Çarşamba seansı satış baskısı, akabinde Cuma seansı alım iştahı", "week:..D.-U"),
    ("Çarşamba seansı kırmızı mum, akabinde bir sonraki seans kırmızı mum", "week:..D-D."),
    ("Pazartesi seansı yeşil mum görüldükten sonra Salı ile Çarşamba yeşil mum", "week:U-UU.."),
    ("Salı değer kaybettiği haftalarda Çarşamba'dan Cuma'ya üç gün kayıp", "week:.D-DDD"),
    ("haftanın ilk üç günü yükseliş, ardından Perşembe ve Cuma düşüş", "week:UUU-DD"),
    ("ilk üç gün (Pazartesi–Çarşamba) yükseliş, Perşembe ve Cuma düşüş", "week:UUU-DD"),
    ("Çarşamba günü artı kapanış, sonra ertesi gün eksi kapanış", "week:..U-D."),
    ("Salı ve Çarşamba kazanç, ardından sonraki iki gün kayıp", "week:.UU-DD"),
    ("PAZARTESİ YÜKSELİŞ, ARDINDAN SALI DÜŞÜŞ", "week:U-D..."),
])
def test_turkish_description_to_code(text, code):
    assert parse_tr(text)[0] == code


@pytest.mark.parametrize("text,why", [
    ("Cuma yükseliş ardından Pazartesi düşüş", "sonra gelmeli"),            # hafta sonunu aşan
    ("Salı ve Perşembe", "yön kelimesi yok"),
    ("Pazartesi düşüş, ardından Çarşamba ve Cuma yükseliş", "ardışık"),      # araç arada boş gün test etmez
    ("Salı yükseliş ve Salı düşüş, ardından Cuma düşüş", "iki farklı yön"),
])
def test_unclear_description_is_refused_not_guessed(text, why):
    with pytest.raises(ValueError, match=why):
        parse_tr(text)


def test_codes_are_not_treated_as_text():
    assert not any(map(looks_like_text, ["week:UU-DDD", "week:D...-U", "week:..-UU", "weekday", "down_streak:3"]))


def test_tool_accepts_description_and_shows_what_it_understood():
    with T.data_ceiling("2026-09-10"):
        o = T.test_weekday_pattern("ARCLK", pattern="Pazartesi ve Salı yükseliş, ardından Çarşamba Perşembe Cuma düşüş",
                                   start="2024-01-01", end="2026-09-10", oos_start="2026-01-01")
        c = T.test_weekday_pattern("ARCLK", pattern="week:UU-DDD", start="2024-01-01", end="2026-09-10",
                                   oos_start="2026-01-01")
    assert o["pattern"] == "week:UU-DDD" and o["pattern_understood"].startswith("Pzt yükseliş, Sal yükseliş -> Çar")
    assert o["in_sample"] == c["in_sample"] and "pattern_text" not in c          # kodla aynı sonuç; kodda alan yok
    with pytest.raises(Exception, match="desen tarifi anlaşılamadı"):
        T.test_weekday_pattern("ARCLK", pattern="Cuma yükseliş ardından Pazartesi düşüş", start="2024-01-01")


def test_harness_refuses_description_not_taken_from_question():
    # 30 Kasım 2026: model hata mesajındaki örnek tarifi 6 soruda aynen kopyaladı ve başka bir desen test edildi.
    import json
    from src.harness import question_mode as QM
    q = ("ARCLK'de Pazartesi ve Salı yükselen haftalarda Çarşamba, Perşembe ve Cuma düşüş geliyor mu? İşlem "
         "maliyetinden sonra da geçerli mi?")
    call = lambda p: dict(name="test_weekday_pattern", arguments=json.dumps({"pattern": p}, ensure_ascii=False))
    assert QM.pattern_mismatch(q, call("Pazartesi ve Salı yükseliş, ardından Çarşamba Perşembe Cuma düşüş")) is None
    assert "uyuşmuyor" in QM.pattern_mismatch(q, call("Salı düşüş, ardından Perşembe yükseliş"))
    assert QM.pattern_mismatch(q, call("week:UU-DDD")) is None                       # kod: denetim araçta
    assert QM.pattern_mismatch(q, dict(name="run_backtest", arguments="{}")) is None
