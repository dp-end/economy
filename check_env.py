"""Ortam kontrolü: kütüphaneler, EVDS anahtarı (yalnızca makro veriyi yeniden indirmek için) ve yerel model sunucusu.
Bulut LLM yok (28 Kasım 2026): bütün LLM çağrıları yerel mlx_lm.server'a gider."""
import os

from dotenv import load_dotenv

load_dotenv()

# 1) Kütüphaneler
import pandas, numpy, scipy, statsmodels, yfinance, pyarrow, matplotlib, mcp  # noqa: E401,F401
print("Kütüphaneler: OK")

# 2) Anahtar tanımlı mı (değer yazdırılmaz)
print("EVDS_API_KEY", "tanımlı" if os.getenv("EVDS_API_KEY") else "EKSİK (yalnızca makro veriyi yeniden indirmek için)")

# 3) Yerel model sunucusu (venv-llm/bin/mlx_lm.server --model models/Qwen3-4B-Instruct-2507-4bit --port 8080
#    --prompt-cache-size 0; önbellek kapalı = tekrarlanabilir cevap)
from src.agents.llm import LocalLLM  # noqa: E402

try:
    r = LocalLLM().chat([{"role": "user", "content": "Tek cümleyle Türkçe merhaba de."}])
    print("Yerel model:", r["content"])
except Exception as e:  # sunucu kapalı
    print("Yerel model sunucusuna ulaşılamadı:", type(e).__name__)
