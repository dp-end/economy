"""LLM katmanı: yalnızca yerel model (LocalLLM, internet ve API anahtarı yok) + testler için sahte modeller.

Bütün LLM çağrıları yerel ince ayarlı Qwen3-4B'ye (mlx_lm.server) gider; bulut API'si yok. Önbellek yok: her cevap
modelden gelir.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path


def clean_schema(x):
    """Araç şemalarından 'title' ve 'default' alanlarını atar (iç içe). Eğitim verisindeki araç tanımları da bu
    biçimde (data/finetune_v4/tools.json); canlıda aynı biçim kullanılmalı."""
    if isinstance(x, dict):
        return {k: clean_schema(v) for k, v in x.items() if k not in ("title", "default")}
    if isinstance(x, list):
        return [clean_schema(v) for v in x]
    return x


def tool_schemas(tools, max_desc: int = None) -> list:
    """MCP araç tanımlarını OpenAI 'tools' biçimine çevirir. max_desc: açıklama sınırı (None = tam açıklama; yerel
    model eğitimde tam açıklamayı gördü)."""
    return [dict(type="function", function=dict(name=t.name, description=(t.description or "")[:max_desc],
                                                parameters=clean_schema(t.input_schema))) for t in tools]


def assistant_message(r: dict) -> dict:
    """Modelin araç isteğini konuşma geçmişine ekler (OpenAI biçimi)."""
    return dict(role="assistant", content=r["content"] or None,
                tool_calls=[dict(id=c["id"], type="function", function=dict(name=c["name"], arguments=c["arguments"]))
                            for c in r["tool_calls"]])


LOCAL_URL = "http://127.0.0.1:8080/v1"
LOCAL_MODEL = "models/Qwen3-4B-Instruct-2507-4bit"   # 4-bit MLX ağırlıklar (WEIGHTS_* ile bit bit aynı)
# Canlı varsayılan v4 (kullanıcı kararı, 28 Kasım 2026: eval_v4'te eylem doğruluğu v1 %53,3, v4 %68,3)
LOCAL_ADAPTER = "models/adapters/bist-qwen3-4b-v4"
BASE = "none"                                        # adaptörsüz taban model (karşılaştırma için)
LOCAL_MAX_TOKENS = 3072                              # cevap başına en fazla üretilen token (S4 cevabı 2.000+)
LOCAL_SEED = 42             # her istekte gönderilir ve iz kaydına yazılır; sıcaklık 0'da (açgözlü) sonucu değiştirmez
BASE_REPO = "Qwen/Qwen3-4B-Instruct-2507"            # taban modelin kaynağı (Hugging Face)
# Sunucuda istem önbelleği KAPALI (29 Kasım 2026, tekrarlanabilirlik testi): mlx_lm.server varsayılan olarak 10 istemin
# KV önbelleğini tutar ve yeni istemde en uzun ortak öneki yeniden kullanır. Sistem istemi + araç tanımları her soruda
# aynı olduğundan hesaplama, bir ÖNCEKİ sorunun önbelleğine göre farklı noktadan bölünür; sıcaklık 0'da bile başa baş
# token seçimleri değişir. Ölçüm: önbellek açıkken S1 bankalar sorusu önceki soruya göre farklı cevap verdi;
# kapalıyken S1 → S3 → S1 sırasında iki S1 cevabı birebir aynı. Bedeli: soru başına ~%50 daha uzun süre.
SERVER_CACHE_ARGS = ["--prompt-cache-size", "0"]
SERVER_CMD = ("HF_HUB_OFFLINE=1 venv-llm/bin/mlx_lm.server --model models/Qwen3-4B-Instruct-2507-4bit --port 8080 "
              + " ".join(SERVER_CACHE_ARGS))
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"   # src/finetune/train_gpu.BASE_REVISION ile aynı
# Çalışan 4-bit ağırlıklar: models/Qwen3-4B-Instruct-2507-4bit/model.safetensors, Hugging Face'teki bu dosyayla bit bit
# aynı (SHA-256 28 Kasım 2026'da yeniden doğrulandı); v3/v4 eğitimi de bunun açılmış hâli üzerinde (train_gpu.MLX4_*).
WEIGHTS_REPO = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
WEIGHTS_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
WEIGHTS_SHA256 = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _quantization(model_dir: str):
    f = Path(model_dir) / "config.json"
    try:
        return json.loads(f.read_text()).get("quantization")
    except (OSError, ValueError):
        return None


def _server_software():
    """venv-llm içindeki mlx-lm sürümü (sunucu o ortamda çalışır; istemci ortamından içe aktarılamaz)."""
    found = sorted(Path("venv-llm/lib").glob("python*/site-packages/mlx_lm-*.dist-info"))
    return "mlx-lm " + found[-1].name[len("mlx_lm-"):-len(".dist-info")] if found else None


class LocalLLM:
    """Yerel model (internet yok, anahtar yok): OpenAI uyumlu yerel sunucu (mlx_lm.server, Ollama, llama.cpp).
    Sıcaklık 0 = açgözlü çözme, aynı istem aynı cevabı verir. Önbellek yok: her cevap modelden gelir.

    Adaptör her istekle açıkça gönderilir (kullanıcı kararı b, 25 Kasım 2026): mlx_lm.server '--adapter-path'i yalnızca
    istekteki model adı 'default_model' iken uygular; gerçek model yolu gelince adaptörsüz tabanı sessizce yeniden
    yükler (ilk adaptör kontrolü bu yüzden aslında tabanı ölçtü). Sunucu adaptörsüz başlatılır, adaptörü istemci
    seçer; adı (name) soru günlüğüne yazılır, böylece cevabı hangi modelin verdiği kayıttan görülür.
    adapter: None -> LOCAL_ADAPTER ortam değişkeni ya da varsayılan v4; 'none' -> taban model.
    seed: None -> LOCAL_SEED ortam değişkeni ya da 42; her istekte sunucuya gönderilir.
    """

    def __init__(self, model: str = None, base_url: str = None, temperature: float = 0.0,
                 max_tokens: int = LOCAL_MAX_TOKENS, adapter: str = None, seed: int = None):
        from openai import OpenAI
        self.model = model or os.environ.get("LOCAL_MODEL", LOCAL_MODEL)
        self.base_url = base_url or os.environ.get("LOCAL_URL", LOCAL_URL)
        adapter = adapter or os.environ.get("LOCAL_ADAPTER", LOCAL_ADAPTER)
        self.adapter = None if adapter.strip().lower() == BASE else adapter
        if self.adapter and not (Path(self.adapter) / "adapters.safetensors").exists():
            raise FileNotFoundError(f"adaptör bulunamadı: {self.adapter} (taban model için adapter='none')")
        self.name = f"local:{self.model}" + (f"+{self.adapter}" if self.adapter else "")
        self.client = OpenAI(api_key="yerel", base_url=self.base_url, timeout=600)
        self.temperature, self.max_tokens = temperature, max_tokens
        self.seed = int(seed if seed is not None else os.environ.get("LOCAL_SEED", LOCAL_SEED))
        self.calls = self.cache_hits = 0
        self._info = None

    def info(self) -> dict:
        """İz kaydındaki model kimliği (sunum duyurusu, 28 Kasım 2026): taban model + sürüm, ağırlıklar, adaptör ve
        SHA-256 özeti, sunucu yazılımı, üretim ayarları. Özet bir kez hesaplanır (adaptör ~59 MB)."""
        if self._info is None:
            f = Path(self.adapter) / "adapters.safetensors" if self.adapter else None
            self._info = dict(
                name=self.name, base_model=BASE_REPO, base_revision=BASE_REVISION, weights=self.model,
                weights_source=f"https://huggingface.co/{WEIGHTS_REPO}", weights_revision=WEIGHTS_REVISION,
                weights_sha256=WEIGHTS_SHA256 if self.model == LOCAL_MODEL else None,
                weights_note="taban modelin MLX 4-bit (affine, 64'lük grup) hâli; yerel dosya Hugging Face'tekiyle bit "
                             "bit aynı (SHA-256), özet her soruda yeniden hesaplanmaz (2,3 GB)",
                quantization=_quantization(self.model), adapter=self.adapter,
                adapter_file=str(f) if f else None, adapter_sha256=sha256_file(f) if f else None,
                server=self.base_url, server_software=_server_software(),
                temperature=self.temperature, seed=self.seed, max_tokens=self.max_tokens)
        return self._info

    def chat(self, messages: list, tools: list = None) -> dict:
        t0 = time.time()
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens,
                      seed=self.seed)
        if tools:
            kwargs["tools"] = tools
        if self.adapter:                                 # mlx_lm.server isteğe özel alan: 'adapters'
            kwargs["extra_body"] = dict(adapters=self.adapter)
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        self.calls += 1
        usage = getattr(resp, "usage", None)
        return dict(content=msg.content or "",
                    tool_calls=[dict(id=c.id or f"c{i}", name=c.function.name, arguments=c.function.arguments or "{}")
                                for i, c in enumerate(msg.tool_calls or [])],
                    cached=False, latency=round(time.time() - t0, 2),
                    prompt_tokens=getattr(usage, "prompt_tokens", None), completion_tokens=getattr(usage, "completion_tokens", None))


class ScriptLLM:
    """Önceden yazılmış cevapları sırayla veren sahte model (soru modu testleri ve modelsiz demo).
    Her adım: {'tool_calls': [(ad, argümanlar), ...]}, {'content': '...'} ya da {'raise': 'hata'}."""
    name = "script"

    def __init__(self, steps: list):
        self.steps, self.calls, self.cache_hits, self.log = list(steps), 0, 0, []

    def chat(self, messages: list, tools: list = None) -> dict:
        self.log.append(dict(messages=[dict(m) for m in messages], tools=[t["function"]["name"] for t in tools or []]))
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if "raise" in step:                                  # sunucu hatası benzetimi (ör. bellek yetmedi, 404)
            raise RuntimeError(step["raise"])
        calls = [dict(id=f"c{self.calls}_{i}", name=n, arguments=json.dumps(a, ensure_ascii=False))
                 for i, (n, a) in enumerate(step.get("tool_calls", []))]
        return dict(content=step.get("content", ""), tool_calls=calls, cached=False, latency=0.0)


class MockLLM:
    """Ağa çıkmayan sahte model (testler ve modelsiz deneme). Davranışı parametrelerle belirlenir:
    hallucinate=True -> açıklamaya kanıtta olmayan bir sayı ekler; fix_on_retry=True -> düzeltme isteğinde temizler;
    request_tool=(ad, argümanlar) -> ilk çağrıda bu aracı ister (izinsiz araç testi için);
    extra='metin' -> açıklamaya bu metni ekler (tavsiye/tarih denetimi testi; fix_on_retry ile temizlenir)."""
    name = "mock"

    def __init__(self, hallucinate: bool = False, fix_on_retry: bool = True, request_tool: tuple = None,
                 json_action: str = "WATCH", extra: str = None):
        self.hallucinate, self.fix_on_retry, self.request_tool = hallucinate, fix_on_retry, request_tool
        self.extra = extra
        self.json_action = json_action
        self.calls = self.cache_hits = 0
        self.log = []

    def chat(self, messages: list, tools: list = None) -> dict:
        self.calls += 1
        self.log.append(dict(messages=messages, tools=[t["function"]["name"] for t in tools or []]))
        last = messages[-1]
        if self.request_tool and last["role"] == "user" and self.calls == 1:
            name, args = self.request_tool
            return dict(content="", tool_calls=[dict(id="c1", name=name, arguments=json.dumps(args))],
                        cached=False, latency=0.0)
        text = last.get("content") or ""
        retry = "DÜZELT" in text
        ids = re.findall(r"\bE\d+\b", text)
        body = "Kanıtlar " + ", ".join(dict.fromkeys(ids)) + " bu sonucu destekliyor." if ids else "Bağlam özeti hazır."
        if self.hallucinate and not (retry and self.fix_on_retry):
            body += " Hedef fiyat 987,65 TL."
        if self.extra and not (retry and self.fix_on_retry):
            body += " " + self.extra
        if "JSON" in messages[0].get("content", ""):
            body = json.dumps(dict(action=self.json_action, explanation=body), ensure_ascii=False)
        return dict(content=body, tool_calls=[], cached=False, latency=0.0)
