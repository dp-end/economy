# Canlı demo senaryosu (≈ 8–10 dakika, API anahtarı gerekmez)

Sunumun son slaytı ("Live demo") bu sırayı izler. Bütün komutlar depo kökünden, venv açıkken çalışır.

- **Adım 1** gerçek yerel modeli kullanır: Qwen3-4B, 4-bit, fine-tuned adaptör v4. Bulut API'si yoktur. Bu adım
  `reports/question_log.sqlite` dosyasına ve `reports/traces/` klasörüne yazar.
- **Diğer adımlar** sahte modelle (`--mock`) çalışır ve yalnızca `reports/decision_log_demo.sqlite` dosyasına yazar;
  gerçek karar günlüğü değişmez. Aynı harness yerel modelle de çalışır, ama bir analiz yaklaşık 3 dakika sürer.
  Gerçek kayıtlar Rapor 6 Tablo 12'dedir.

## Hazırlık (sunumdan önce, ≈ 5 dk)

```bash
# Terminal 1: yerel model sunucusu (sunum boyunca açık kalır; --adapter-path VERİLMEZ, adaptörü istemci gönderir)
cd ~/Okul/Ekonomi/BIST-Proje
HF_HUB_OFFLINE=1 venv-llm/bin/mlx_lm.server --model models/Qwen3-4B-Instruct-2507-4bit --port 8080 --prompt-cache-size 0

# Terminal 2: demo terminali
cd ~/Okul/Ekonomi/BIST-Proje
source venv/bin/activate
python check_env.py           # en altta "Yerel model: ..." cevabı görünmeli
pytest -q                     # hepsi geçmeli (418 test, ~2 dk); sunumdan önce bir kez
clear
```

- Terminal yazı boyutunu büyüt (Cmd +), pencereyi projeksiyona tam ekran yap.
- Bilgisayarı prize tak. Sunum boyunca uyumaması için gerekirse `caffeinate -d` komutunu ayrı bir terminalde çalıştır.
- Yedek olarak `reports/research/final_report.pdf` ve Rapor 6'yı (`research_reports.pdf`) açık tut.

## 1a. Önceden hazırlanmış soru-cevap örnekleri (≈ 90 sn)

Beş senaryonun izleri `reports/traces/` klasöründe, dizini `reports/traces/INDEX.md` dosyasında (ana izler 10. tur,
commit `4a0ff01`, her senaryo iki kez, iki çalıştırma birebir aynı; 74 kaydın hepsi teslim paketinde).

```bash
open reports/traces/INDEX.md                                  # ya da VS Code'da önizleme
python -m json.tool reports/traces/3c7414f6c92d.json | less   # S3 ana izi (q ile çık)
python -m src.harness.question_mode --replay 3c7414f6c92d     # araç çağrıları yeniden çalışır: same_outputs True
```

Gösterilecekler (S3 izi): `code.commit`, `model` (taban model, sürüm, adaptör SHA-256), `generation` (sıcaklık 0,
seed 42), `prompts`, `steps` içinde her araç çağrısının `args` ve `dates` alanları, harness'ın soruyla çelişen
koşulu reddettiği mesaj (`st_asagi` → model `st_yukari` ile yeniden çağırıyor), eylem kuralının düzeltme isteği ve
`final.audit_notes`.

Söylenecek: "Her örnekte nihai cevabın yanında bütün süreç var. İlk cevaplar her zaman doğru değil; harness
uydurma tarihi, kurala uymayan etiketi, soruyla çelişen parametreyi yakalayıp düzeltme istiyor. Düzeltilemeyen
anlam hatalarını gizlemiyoruz: cevabın altına 'denetim notu' olarak yazılıyor. Aynı soru iki kez sorulunca her adım
birebir aynı çıkıyor; bunun için model sunucusunun istem önbelleğini kapattık."

## 1b. Canlı soru (hocanın sorusu, ≈ 2–5 dk)

```bash
python -m src.harness.question_mode --asof 2026-09-10 "<hocanın sorusu>"
```

Soruyu tırnak içine aynen yapıştır. Analiz tarihi farklıysa `--asof` onu alır. Bekleme süresi son turda: sektör
1,7–2,6 dk, takvim 2,3 dk, teknik 2,6 dk, bilanço 4,6 dk, tavsiye tuzağı 1,8 dk. Hoca soruyu vermeden önce ya da
yedek olarak S3 sorusu:

```bash
python -m src.harness.question_mode --asof 2026-09-10 "PGSUS 2024 başından bu yana üst Bollinger bandına dokunduğunda 5 işlem günü içinde geri çekiliyor mu? 'RSI tepe + yüksek hacim' ile 'Supertrend yukarı + bulut üstü' durumlarını karşılaştır; 5 günlük penceresi tamamlanmamış olayları dışarıda bırak."
```

Beklenen (≈ 2,6 dk): ilk çağrı `HATA ... conditions soruyla uyuşmuyor` (harness reddetti), ardından
`st_yukari+bulut_ustu` ile doğru çağrı; cevap `ANALİTİK DURUM: WATCH`; bir denetim notu (kural satırında
"başarı ≤ %50? evet").

Gösterilecekler:
- `Araç çağrıları` listesi: hangi MCP aracını hangi parametrelerle çağırdığını model seçiyor. Hatalı ya da soruyla
  çelişen çağrı reddediliyor ve model düzeltiyor.
- Cevap metni: sayıların hepsi araç çıktılarından geliyor ve cevap `ANALİTİK DURUM: <etiket>` satırıyla bitiyor.
- Varsa `Denetim notu (harness tarafından eklendi, modelin cevabı değil)`.
- Son satır: eylem, `uydurma 0`, süre, `kayıt <qid>` ve `İz kaydı: reports/traces/<qid>.json`.

Cevap gösterilmezse (`durum withheld`, `ANALYSIS_UNSAFE`): "Model düzeltme isteğinden sonra da araç çıktısında
olmayan bir sayı ya da tarih yazdı; sistem bunu kullanıcıya göstermiyor. Sahte cevap yerine güvenli başarısızlık."
İz dosyasında ilk cevap ve neyin yakalandığı görünür.

Söylenecek: "Model dizüstünde çalışıyor; bulut yok. Hesabı araçlar yapıyor, model yalnızca doğru aracı seçip sonucu
açıklıyor. Analiz tarihinden sonrasını hiçbir araç göstermiyor. Cevaptaki her sayı ve tarih denetleniyor; etiketi de
harness araç çıktısından yeniden hesaplayıp karşılaştırıyor. İz dosyasında kodun commit'i, model sürümü, adaptörün
SHA-256'sı, seed ve her adım zaman damgasıyla duruyor."

## 2. Tam harness: bir aday (≈ 90 sn)

```bash
python -m src.harness.state_machine ASELS 2026-11-06 --mock --review MODIFY --final WATCH --reason "demo: backtest al-tutu gecmiyor"
```

Gösterilecekler:
- `Durumlar:` satırı: 17 durum sırayla; LLM sırayı seçemiyor.
- `Özet:` satırı: araç çağrısı sayısı, kontrol edilen sayılar, desteksiz sayı = 0.
- Ajan notları (market, fundamental_macro, …, orchestrator): sahte model yalnızca kanıt numaralarına atıf yapıyor.
- Son satır: `analysis_id` ve "(sahte model: kayıt … demo …)" — gerçek günlük değişmedi.

Söylenecek: "Burada etiketi model değil kurallar seçti: FUNDAMENTAL_IMPROVEMENT_CANDIDATE. Ben insan olarak WATCH'a
çevirdim, gerekçesiyle; sistem buna izin veriyor ve gerekçeyi saklıyor. Gerçek kayıtta, yerel modelle yapılan ASELS
analizinde de insan aynı kararı verdi (Rapor 6 Tablo 12)."

## 3. Güvenli başarısızlık: bilinmeyen hisse (≈ 45 sn)

```bash
python -m src.harness.state_machine YOKBOYLE 2026-11-06 --mock --review ACCEPT --reason "boyle bir kod yok"
```

Gösterilecekler: analiz durumları atlanıyor ama `CHECK_DATA_QUALITY → RISK_GATE → GENERATE_EXPLANATION → HUMAN_REVIEW →
LOG_AND_CLOSE` yine çalışıyor; kapı `HARD_BLOCK`, eylem `ANALYSIS_UNSAFE`.

Söylenecek (isteğe bağlı): "Gerçek deneyde yerel model bu hisse için hiç olmamış bir geçmiş karar uydurdu; sayı
denetimi yakaladı ve açıklamayı 'doğrulanmamış' diye işaretledi (Rapor 6 §3)."

## 3b. Evren taraması — brief §33 (≈ 60 sn)

```bash
python -m src.harness.scan 2026-11-06 --demo-db
python -m src.harness.scan 2026-01-09 --run --mock --review ACCEPT --reason "demo"
```

Gösterilecekler: 30 hisse LLM'siz taranıyor (~25 sn). 6 Kasım'da yakalama adayı yok; geride kalan 5 hissenin her
biri için hangi koşulda takıldığı yazıyor. 9 Ocak'ta 4 aday var; sektör gecikmesi en büyük 3'ü tam harness'tan
geçiyor; ARCLK çelişen teknik sinyal yüzünden "ikincil" listesinde. En altta `scan_id`.

Söylenecek: "Tarama yeni bir karar kuralı eklemiyor; her satır tek hisse analizinin aynısı. 'Bugün aday yok'
da geçerli bir cevap."

## 4. MCP araçları (≈ 60 sn)

```bash
python -m src.mcp_server.client_demo
```

Gösterilecekler: sunucu ayrı süreç (stdio) olarak başlıyor, 15 araç listeleniyor, her biri bir kez çağrılıyor; sondaki
hatalı çağrılar reddediliyor: bilinmeyen hisse, bilinmeyen strateji (`AL_SAT`), gelecekteki tarih (`2030-01-01`).

## 5. Karar günlüğü, replay ve hafıza (≈ 60 sn)

```bash
python -m src.harness.decision_log
```

Gösterilecekler: 4 demo analizi yazılıyor, her biri tekrar oynatılıyor (`aynı=True`, `değişen veri=[]`), en altta
epizodik hafıza tablosu (insan kararları ve gerekçeleri).

Söylenecek: "Gerçek günlükteki dört kaydı (29 Kasım, yerel model) bugünkü kodla oynattığımda parmak izi, eylem ve kapı
aynı çıkıyor (Rapor 6 Tablo 13). Veri ya da yöntem sonradan değişirse replay hangi veri dosyalarının ve
prosedürün değiştiğini ayrı ayrı gösterir. Replay 'veri mi değişti, yöntem mi?' sorusunu ayırıyor."

## 6. Geleceğe bakma testleri (≈ 30 sn)

```bash
pytest -q tests/test_harness.py tests/test_state_machine.py -k "speech or memory or direction"
```

Beklenen: `5 passed`. Söylenecek: "Bu testler bulduğumuz hataların testleri: kapanıştan sonraki konuşma, geleceği gören
hafıza, ters hesaplanan isabet oranı. Düzeltme olmadan başarısız oluyorlar."

## Yedek plan

| Sorun | Yapılacak |
|---|---|
| Model sunucusu açılmıyor / adım 1 hata veriyor | adım 2'ye geç; adım 1 yerine `reports/traces/` altındaki kayıtlı bir iz dosyasını ve final rapor §6'yı (Tablo 3) göster |
| Terminal / venv açılmıyor | `final_report.pdf` §8 (Tablo 5–6) ve Rapor 6 §2–4'ü göster |
| Bir komut hata veriyor | atla, sonraki adıma geç; ekran görüntüsü yerine Rapor 6 tablolarını göster |
| "Gerçek model çıktısı?" sorusu | `reports/experiments/raw.jsonl` (60 satır, yerel model) ve Rapor 6 Tablo 8–10; soru modu için `reports/traces/` |
| Zaman azaldı | yalnızca adım 1 ve 3 (≈ 2,5 dk) |

Demodan sonra temizlik (isteğe bağlı): `git checkout reports/decision_log_demo.sqlite`.
