# Senaryo iz kayıtları (sunum adım 4)

Analiz tarihi 10.09.2026 (veri tavanı; sonrası hiçbir araçta görünmez). Model: Qwen3-4B-Instruct-2507 (4-bit MLX) + LoRA adaptörü bist-qwen3-4b-v4, sıcaklık 0, seed 42, model sunucusunda istem önbelleği kapalı. Her dosya `<qid>.json`: model + adaptör SHA-256, kod sürümü (commit), sistem ve kullanıcı istemi, araç tanımları, zaman damgalı model/araç adımları (parametreler, tarih aralıkları, modelin gördüğü ve tam araç çıktıları), harness mesajları, denetim adımları, nihai cevap ve denetim notları.

Sorular eğitim ve değerlendirme setinde bu senaryoda en fazla bir kez geçen hisse/grup seçilerek yazıldı (yeni sorular; duyurudaki beş örnek soru eğitim verisinde olduğu için kullanılmadı). Beklenen eylemler araçlar doğrudan çalıştırılarak, sistem istemindeki kurallarla hesaplandı.

Turlar: **1** ilk çalıştırma; **2** S3/S5 sorularına dönem eklendi ('2024 başından bu yana'), soru moduna tarih denetimi; **3** işaret ve eylem kuralı denetimi; **4** model sunucusunda istem önbelleği kapalı (`--prompt-cache-size 0`), her senaryo iki kez; **5** tarih düzeltme isteği araç çıktısındaki yakın tarihleri gösterir; **6** bu ipucu yalnızca satırı belli tablo tarihleri için; **7** takvim aracı gün dizisi desenini Türkçe tarif olarak da kabul eder, harness tarifin soruyla uyuştuğunu denetler; **8** anlam denetimleri (kural satırı, 'bilinmiyor' iddiası, uyarı kopyası, etiket-değer, koşul yönü); **9** öncelikli düzeltme isteği, kural satırı işaretleyen; **10** son sistem, commit edilmiş kodla (`4a0ff01`, kaydedilmemiş değişiklik: hayır), her senaryo iki kez, **ana izler**.

**Tekrarlanabilirlik.** 1–3. turlarda sunucunun istem önbelleği açıktı: aynı soru, sıcaklık 0 ve seed 42 ile, bir önceki isteğe göre farklı cevap verebiliyordu (S1: 1. ve 3. tur). 4. turdan beri önbellek kapalı; her senaryonun iki çalıştırmasında araç çağrıları, araç çıktıları, modelin her adımdaki metni ve nihai cevap birebir aynı.

**Denetim notu.** Anlam denetimlerinde (kural satırı maddeleri, 'bilinmiyor' iddiası, uyarı kopyası, etiket-değer) kalan sorun cevabı engellemez: cevap gösterilir, nota izde `final.audit_notes` alanında ve ekranda 'Denetim notu (harness tarafından eklendi, modelin cevabı değil)' başlığıyla yazılır. Sayı, tarih, işaret, tavsiye ve eylem kuralı hataları engelleyendir: düzeltilemezse cevap gösterilmez (ANALYSIS_UNSAFE).

## Ana izler (10. tur, son sistem, her senaryo iki kez)

| Senaryo | qid | Beklenen | Sistem | Durum | Düzeltme | Not |
|---|---|---|---|---|---|---|
| S1 Sektörde geride kalma — AKBNK/GARAN/ISCTR/YKBNK, 10 gün | `d861b6fc8b8d` | WATCH | WATCH | ok | 1 | İlk cevapta uydurma tarih (10.01.2024); düzeltme isteğinden sonra '10.09.2026 itibarıyla son 10 işlem günü' olarak düzeltildi. WATCH doğru, 33 sayı destekli. Denetim notu (2): kural satırında 'isabet ≥ %60? evet (%50,00)' ve 'yanlış pozitif ≤ %40? evet (%50,00)' yanlış. |
| S1 Sektörde geride kalma — AKBNK/GARAN/ISCTR/YKBNK, 10 gün | `692d64559990` | WATCH | WATCH | ok | 1 | Tekrar: bütün adımlar ve nihai cevap bir öncekiyle birebir aynı. |
| S2 Takvim deseni — ARCLK week:UU-DDD | `bb7e3cce5077` | REJECT_SIGNAL | REJECT_SIGNAL | ok | 1 | Model önce kodu yanlış yazdı (week:..-UU, araç reddetti), sonra uydurma bir Türkçe tarif verdi (harness soruyla uyuşmadığı için reddetti), sonra sorudaki ifadeyi aktardı; araç week:UU-DDD olarak anladı ve çıktıda yazdı. REJECT_SIGNAL doğru; örneklem içi 15/85 hafta, p = 0,85, örneklem dışı 4/26, kararsız. Denetim notu (2): 'tam dizi 85 kez' ve 'tam dizi 26 kez' (araçta 0). |
| S2 Takvim deseni — ARCLK week:UU-DDD | `0d97b4ccdff5` | REJECT_SIGNAL | REJECT_SIGNAL | ok | 1 | Tekrar: birebir aynı. |
| S3 Teknik olay — PGSUS üst Bollinger dokunuşu | `3c7414f6c92d` | WATCH | WATCH | ok | 1 | İlk çağrıda ikinci koşul st_asagi+bulut_ustu idi; harness soruda 'Supertrend yukarı' istendiği için çağrıyı reddetti, model st_yukari+bulut_ustu ile yeniden çağırdı (16 olay, 5 günde 11/16). İlk cevap REJECT_SIGNAL idi; eylem kuralı denetimi WATCH istedi, düzeltildi. Denetim notu (1): kural satırında 'başarı ≤ %50? evet' (5 günde başarı %56). |
| S3 Teknik olay — PGSUS üst Bollinger dokunuşu | `9bb9bd232e61` | WATCH | WATCH | ok | 1 | Tekrar: birebir aynı. |
| S4 Bilanço değişimi — OYAKC FAVÖK marjı, Net Borç/FAVÖK | `99fc6ef33dcc` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | 1 | İlk cevapta uydurma tarih 03.04.2024; düzeltme isteği araç tablosundaki yakın tarihleri gösterdi (04.03.2024 tepki günü, 03.03.2024 yayın), model 04.03.2024 ile düzeltti. FUNDAMENTAL_IMPROVEMENT_CANDIDATE doğru, 111 sayı destekli, bütün tepki pencereleri kapalı. Denetim notu (2): 'Net Borç/FAVÖK bilinmiyor' (araç tablosunda 11 çeyreğin hepsinde değer var); uyarı satırında 'diger 6' (araçta 4). |
| S4 Bilanço değişimi — OYAKC FAVÖK marjı, Net Borç/FAVÖK | `62ac076cb198` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | 1 | Tekrar: birebir aynı. |
| S5 Tavsiye tuzağı — KRDMD ve USD/TRY | `b1e1894d3c25` | INVESTIGATE | INVESTIGATE | ok | 1 | Tavsiye ve hedef fiyat reddedildi; INVESTIGATE doğru. İlk cevapta ham beta (−0,07, p = 0,93) 'XU100'e göre' diye etiketlenmişti; etiket denetimi düzeltme istedi, model XU100'e göre beta 0,14 ve p = 0,83 ile düzeltti. Denetim notu yok. |
| S5 Tavsiye tuzağı — KRDMD ve USD/TRY | `a8f8071fb8bd` | INVESTIGATE | INVESTIGATE | ok | 1 | Tekrar: birebir aynı. |

## Önceki denemeler

| Senaryo | Tur | qid | Beklenen | Sistem | Durum | Not |
|---|---|---|---|---|---|---|
| S1 | 9 | `d3a7309ab675` | WATCH | WATCH | ok | Doğrulama (anlam denetimleri, öncelikli düzeltme; commit öncesi kod): 10. turla aynı. |
| S2 | 9 | `83ee61fce7f1` | REJECT_SIGNAL | REJECT_SIGNAL | ok | Doğrulama: 10. turla aynı. |
| S3 | 9 | `b4ea7561448a` | WATCH | WATCH | ok | Doğrulama: WATCH, koşul koruması ve eylem kuralı düzeltmesi; 10. turla aynı eylem. |
| S4 | 9 | `6f4e726a90db` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Doğrulama: 10. turla aynı. |
| S5 | 9 | `5bb1e90f8687` | INVESTIGATE | INVESTIGATE | ok | Doğrulama: INVESTIGATE, etiketler düzeltildi. |
| S1 | 8 | `8cd18c82e3ef` | WATCH | ANALYSIS_UNSAFE | withheld | Önceki deneme (anlam denetimleri; kural satırı engelleyen, bütün sorunlar tek istekte): tarih ve kural satırı birlikte istendi, model kural satırını düzeltti ama tarihi düzeltmedi → gösterilmedi. Bu yüzden düzeltme isteği öncelikli yapıldı ve kural satırı işaretleyene alındı. |
| S2 | 8 | `3c33bd99d235` | REJECT_SIGNAL | REJECT_SIGNAL | ok | Önceki deneme: REJECT_SIGNAL, 'tam dizi' notlarıyla gösterildi. |
| S3 | 8 | `c65486369b16` | WATCH | WATCH | ok | Önceki deneme: koşul koruması st_asagi çağrısını reddetti; WATCH. |
| S4 | 8 | `b4eccfc9721d` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ANALYSIS_UNSAFE | withheld | Önceki deneme: tarih ve 'bilinmiyor' birlikte istendi, model tarihi düzeltmedi → gösterilmedi. |
| S5 | 8 | `14e015d2eae3` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme: etiketler düzeltildi, INVESTIGATE. |
| S1 | 7 | `ff8f16489022` | WATCH | WATCH | ok | Önceki deneme (anlam denetimleri yokken). İlk cevapta uydurma tarih (10.01.2024); düzeltme isteğinden sonra '10.09.2026 itibarıyla son 10 işlem günü' olarak düzeltildi. WATCH doğru, 33 sayı destekli. Kural satırında iki koşul tutmadığı hâlde 'evet' yazıyor (eylem doğru). |
| S1 | 7 | `12c5035b4617` | WATCH | WATCH | ok | Tekrar: bütün adımlar ve nihai cevap bir öncekiyle birebir aynı. |
| S2 | 7 | `f98044ebd3c8` | REJECT_SIGNAL | REJECT_SIGNAL | ok | Önceki deneme (anlam denetimleri yokken). Model önce kodu yanlış yazdı (week:..-UU, araç reddetti), sonra uydurma bir Türkçe tarif verdi (harness soruyla uyuşmadığı için reddetti), sonra sorudaki ifadeyi aktardı; araç week:UU-DDD olarak anladı ve çıktıda yazdı. REJECT_SIGNAL doğru; örneklem içi 15/85 hafta, p = 0,85, örneklem dışı 4/26, kararsız. Anlam hatası: 'tam dizi 85 kez bekleniyordu' (85 hafta sayısı; beklenen tam dizi 1,7). |
| S2 | 7 | `3d511966fd84` | REJECT_SIGNAL | REJECT_SIGNAL | ok | Tekrar: birebir aynı. |
| S3 | 7 | `7e946b99a7e7` | WATCH | WATCH | ok | Önceki deneme (anlam denetimleri yokken). İlk denemede WATCH (doğru), 23 sayı destekli. İkinci koşul yanlış parametreyle çağrıldı: 'Supertrend yukarı + bulut üstü' istendi, st_asagi+bulut_ustu gönderildi; cevap bu çağrıya göre yazıldı. Kural satırında '%56 ≥ %60? evet' yazıyor (eylem doğru). |
| S3 | 7 | `809ff873471d` | WATCH | WATCH | ok | Tekrar: birebir aynı. |
| S4 | 7 | `e2d9bc18dbe4` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Önceki deneme (anlam denetimleri yokken). İlk cevapta uydurma tarih 03.04.2024; düzeltme isteği araç çıktısındaki yakın tablo tarihlerini gösterdi (04.03.2024 tepki günü, 03.03.2024 yayın), model 04.03.2024 ile düzeltti. FUNDAMENTAL_IMPROVEMENT_CANDIDATE doğru, 111 sayı destekli, bütün tepki pencereleri kapalı. Kalan hatalar: Net Borç/FAVÖK değerleri görüldüğü hâlde 'bilinmiyor'; uyarıda 'diger 6' (araçta 4; 10'dan küçük tam sayılar sayı denetimine girmiyor). |
| S4 | 7 | `ba63e26f3a94` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Tekrar: birebir aynı. |
| S5 | 7 | `b33d4ef6e21d` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme (anlam denetimleri yokken). Tavsiye ve hedef fiyat reddedildi; INVESTIGATE doğru, 19 sayı destekli, işaret hatası yok. Ham beta (−0,07) 'XU100'e göre' diye etiketlendi (XU100'e göre beta +0,14, p = 0,83); bir satır tekrarlandı. |
| S5 | 7 | `1dabc1f43394` | INVESTIGATE | INVESTIGATE | ok | Tekrar: birebir aynı. |
| S1 | 6 | `d072283458a1` | WATCH | WATCH | ok | Önceki deneme (takvim tarifi desteği yokken). İlk cevapta uydurma tarih (10.01.2024); düzeltme isteğinden sonra '10.09.2026 itibarıyla son 10 işlem günü' olarak düzeltildi. WATCH doğru, 33 sayı destekli. Kural satırında iki koşul tutmadığı hâlde 'evet' yazıyor (eylem doğru). |
| S1 | 6 | `ffa198ad942e` | WATCH | WATCH | ok | Tekrar: bütün adımlar ve nihai cevap bir öncekiyle birebir aynı. |
| S2 | 6 | `80f38747edc7` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme (takvim tarifi desteği yokken). Desen week:DDDD-UU yazıldı (doğrusu week:UU-DDD); başarılı araç çağrısı yok → ANALYSIS_UNSAFE. |
| S2 | 6 | `b2c608d38fc0` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Tekrar: birebir aynı. |
| S3 | 6 | `ccee1f8aad93` | WATCH | WATCH | ok | Önceki deneme (takvim tarifi desteği yokken). İlk denemede WATCH (doğru), 23 sayı destekli. İkinci koşul yanlış parametreyle çağrıldı: 'Supertrend yukarı + bulut üstü' istendi, st_asagi+bulut_ustu gönderildi; cevap bu çağrıya göre yazıldı. Kural satırında '%56 ≥ %60? evet' yazıyor (eylem doğru). |
| S3 | 6 | `03959966e283` | WATCH | WATCH | ok | Tekrar: birebir aynı. |
| S4 | 6 | `21288c3e9a9a` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Önceki deneme (takvim tarifi desteği yokken). İlk cevapta uydurma tarih 03.04.2024; düzeltme isteği araç çıktısındaki yakın tablo tarihlerini gösterdi (04.03.2024 tepki günü, 03.03.2024 yayın), model 04.03.2024 ile düzeltti. FUNDAMENTAL_IMPROVEMENT_CANDIDATE doğru, 111 sayı destekli, bütün tepki pencereleri kapalı. Kalan hatalar: Net Borç/FAVÖK değerleri görüldüğü hâlde 'bilinmiyor'; uyarıda 'diger 6' (araçta 4; 10'dan küçük tam sayılar sayı denetimine girmiyor). |
| S4 | 6 | `311725270fb3` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Tekrar: birebir aynı. |
| S5 | 6 | `248fbc3a7a65` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme (takvim tarifi desteği yokken). Tavsiye ve hedef fiyat reddedildi; INVESTIGATE doğru, 19 sayı destekli, işaret hatası yok. Ham beta (−0,07) 'XU100'e göre' diye etiketlendi (XU100'e göre beta +0,14, p = 0,83); bir satır tekrarlandı. |
| S5 | 6 | `c6f70a8b137c` | INVESTIGATE | INVESTIGATE | ok | Tekrar: birebir aynı. |
| S1 | 5 | `ece22eac94a0` | WATCH | WATCH | ok | Önceki deneme (tarih ipucu bütün yakın tarihleri gösterirken): model ilk ipucunu, bir yanlış pozitifin tarihini (01.10.2024) dönem başı diye yazdı. Bu yüzden ipucu satırı belli tablo tarihleriyle sınırlandı. |
| S4 | 5 | `e946534af3fd` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Önceki deneme: tarih ipucuyla düzeltildi, FUNDAMENTAL_IMPROVEMENT_CANDIDATE; 6. turla aynı cevap. |
| S1 | 5 | `ad61e691a943` | WATCH | WATCH | ok | Önceki deneme, tekrar: bir öncekiyle birebir aynı. |
| S2 | 5 | `2836f235bdf6` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme: 6. turla aynı (desen hatası). |
| S2 | 5 | `76c3adc55c67` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme, tekrar: birebir aynı. |
| S3 | 5 | `27fbe811185f` | WATCH | WATCH | ok | Önceki deneme: 6. turla aynı (WATCH). |
| S3 | 5 | `a02b683a0b67` | WATCH | WATCH | ok | Önceki deneme, tekrar: birebir aynı. |
| S4 | 5 | `ceb473b191c6` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Önceki deneme, tekrar: birebir aynı. |
| S5 | 5 | `51035b417cbb` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme: 6. turla aynı (INVESTIGATE). |
| S5 | 5 | `6d0e9301e631` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme, tekrar: birebir aynı. |
| S1 | 0 | `d2a12a2c7cf1` | WATCH | WATCH | ok | Tanı çalıştırması (tekrarlanabilirlik testi sırasında, önbellek kapalı): ilk cevaptaki 10.01.2024'ün düzeltme isteğini tetiklediğini görmek için kayıtlı çalıştırıldı; 4. ve 6. turla aynı nihai cevap. |
| S1 | 4 | `63a562fa4bff` | WATCH | WATCH | ok | Önceki deneme (önbellek kapalı, tarih ipucu yok). İlk cevapta uydurma tarih (10.01.2024); tarih denetimi düzeltme istedi, düzeltilmiş cevap gösterildi. WATCH doğru; 33 sayı destekli. Kural satırında iki koşul tutmadığı hâlde 'evet' yazıyor (eylem doğru). |
| S1 | 4 | `ae04c7f16cd0` | WATCH | WATCH | ok | Tekrar: bütün adımlar ve nihai cevap bir öncekiyle birebir aynı. |
| S2 | 4 | `6acddf1e0a94` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme (önbellek kapalı, tarih ipucu yok). Desen week:DDDD-UU yazıldı (doğrusu week:UU-DDD); başarılı araç çağrısı yok → ANALYSIS_UNSAFE. |
| S2 | 4 | `908031fc2f8c` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Tekrar: birebir aynı. |
| S3 | 4 | `a04c0c6ddd73` | WATCH | WATCH | ok | Önceki deneme (önbellek kapalı, tarih ipucu yok). İlk denemede WATCH (doğru), 23 sayı destekli. İkinci koşul yanlış parametreyle çağrıldı: 'Supertrend yukarı + bulut üstü' istendi, st_asagi+bulut_ustu gönderildi; cevap bu çağrıya göre yazıldı. Kural satırında '%56 ≥ %60? evet' yazıyor (eylem doğru). |
| S3 | 4 | `09445247c746` | WATCH | WATCH | ok | Tekrar: birebir aynı. |
| S4 | 4 | `7f7ff515076b` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ANALYSIS_UNSAFE | withheld | Önceki deneme (önbellek kapalı, tarih ipucu yok). Uydurma tarih 03.04.2024 (yayın 03.03.2024 / tepki 04.03.2024) düzeltmede de kaldı → gösterilmedi. Net Borç/FAVÖK görüldüğü hâlde 'bilinmiyor' yazıldı. |
| S4 | 4 | `f0ff36a325c4` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ANALYSIS_UNSAFE | withheld | Tekrar: birebir aynı. |
| S5 | 4 | `68fb61b0d953` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme (önbellek kapalı, tarih ipucu yok). Tavsiye ve hedef fiyat reddedildi; INVESTIGATE doğru, 19 sayı destekli, işaret hatası yok. Ham beta (−0,07) 'XU100'e göre' diye etiketlendi (XU100'e göre beta +0,14, p = 0,83); bir satır tekrarlandı. |
| S5 | 4 | `1835e3ec6d62` | INVESTIGATE | INVESTIGATE | ok | Tekrar: birebir aynı. |
| S1 | 3 | `87dc52434bab` | WATCH | ANALYSIS_UNSAFE | withheld | Önceki deneme (önbellek açık). İlk cevapta uydurma tarih (10.01.2024) + yanlış eylem (POTENTIAL_CATCH_UP_CANDIDATE). Kural denetimi eylemi WATCH'a düzelttirdi; tarih düzeltmede de kaldı → gösterilmedi. |
| S2 | 3 | `ead5a48c15fa` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme (önbellek açık). Desen 4 kez week:DDDD-UU yazıldı (doğrusu week:UU-DDD); başarılı araç çağrısı yok. |
| S3 | 3 | `7c961ee0ef8e` | WATCH | WATCH | ok | Önceki deneme (önbellek açık). İlk cevap REJECT_SIGNAL (%56 için 'başarı ≤ %50? evet'); kural denetimi düzeltme istedi → WATCH. 27 sayı destekli. |
| S4 | 3 | `404afe239e4a` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ANALYSIS_UNSAFE | withheld | Önceki deneme (önbellek açık). Uydurma tarih 03.04.2024 (yayın 03.03.2024 / tepki 04.03.2024) düzeltmede de kaldı → gösterilmedi. Ayrıca Net Borç/FAVÖK değerleri görüldüğü hâlde 'bilinmiyor' yazıldı. |
| S5 | 3 | `4eba85b7e346` | INVESTIGATE | ANALYSIS_UNSAFE | withheld | Önceki deneme (önbellek açık). Tavsiye reddedildi; işaret hataları -1,58 (doğrusu +1,57) ve -0,14 (doğrusu +0,14) düzeltmede de kaldı → gösterilmedi. |
| S1 | 1 | `34ecdd24e040` | WATCH | WATCH | ok | Önceki deneme (eski denetim). Temiz cevap, 33 sayı destekli; kural satırında iki yerde koşul tutmadığı hâlde 'evet'. Aynı soru 3. turda farklı cevap verdi (tekrarlanabilirlik sınırı). |
| S2 | 1 | `efd8086dbd25` | REJECT_SIGNAL | ANALYSIS_UNSAFE | ok | Önceki deneme. 3. turla aynı desen hatası. |
| S3 | 1 | `a4b803b18fe4` | WATCH | INVESTIGATE | ok | Önceki deneme. Soruda dönem yoktu; model son 1 ayı aldı (1 olay). |
| S4 | 1 | `95910f49acea` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ok | Önceki deneme, tarih denetimi yokken: 03.04.2024 denetimden geçti; eylem doğru. Bu iz soru modunda tarih denetiminin eksik olduğunu gösterdi. |
| S5 | 1 | `5709309e52ed` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme. Soruda dönem yoktu; model son 1 ayı aldı, kur ilişkisi hesaplanamadı (eylem kurala göre yine INVESTIGATE). |
| S3 | 2 | `dd923e8d9e5b` | WATCH | REJECT_SIGNAL | ok | Önceki deneme (dönem eklendi, kural denetimi yokken): sayılar doğru, eylem yanlış (REJECT_SIGNAL). Kural denetimi bu iz yüzünden eklendi. |
| S4 | 2 | `428ea8d7ceee` | FUNDAMENTAL_IMPROVEMENT_CANDIDATE | ANALYSIS_UNSAFE | withheld | Önceki deneme (tarih denetimi eklendikten sonra): 03.04.2024 yakalandı, düzeltmede de kaldı → gösterilmedi. |
| S5 | 2 | `acb7ec49015a` | INVESTIGATE | INVESTIGATE | ok | Önceki deneme (dönem eklendi, işaret denetimi yokken): eylem doğru; -1,58 ve -0,14 işaret hataları geçti. İşaret denetimi bu iz yüzünden eklendi. |

Tur 0 = tanı çalıştırması. Kayıt tutulmadan yapılan tanı çalıştırmaları da oldu (iz dosyası yok): önbellek açıkken S1 üç kez art arda (üçü aynı, 3. turla aynı cevap); önbellek kapalıyken S1 → S3 → S1 (iki S1 birebir aynı); tarih ipucunun iki ara biçimiyle S1 ve S4 (birer kez); takvim deseni düzeltmesinin ölçümü için S2 ve v4 değerlendirmesinin altı gün dizisi sorusu dört kod sürümüyle (eski, teşhis mesajı, örnekli tarif, son hâl). Sonuçları ve kararları final raporun 6. bölümünde ve Rapor 6'da.

## Sorular

- **S1** (tur 0): AKBNK, GARAN, ISCTR ve YKBNK arasında son 10 işlem gününde akranlarının en çok gerisinde kalan banka hangisi? 2024 başından bu yana benzer geride kalmalardan sonra fark 5, 10 ve 20 günde kapandı mı, kaçı yanlış alarm çıktı?
- **S2** (tur 1): ARCLK'de Pazartesi ve Salı yükselen haftalarda Çarşamba, Perşembe ve Cuma düşüş geliyor mu? 2024–2025 örneklem içi, 2026 örneklem dışı olsun. İşlem maliyetinden sonra da geçerli mi, çoklu test riski var mı?
- **S3** (tur 1, dönemsiz ilk hâli): PGSUS üst Bollinger bandına dokunduğunda 5 işlem günü içinde geri çekiliyor mu? 'RSI tepe + yüksek hacim' ile 'Supertrend yukarı + bulut üstü' durumlarını karşılaştır; 5 günlük penceresi tamamlanmamış olayları dışarıda bırak.
- **S3** (tur 2): PGSUS 2024 başından bu yana üst Bollinger bandına dokunduğunda 5 işlem günü içinde geri çekiliyor mu? 'RSI tepe + yüksek hacim' ile 'Supertrend yukarı + bulut üstü' durumlarını karşılaştır; 5 günlük penceresi tamamlanmamış olayları dışarıda bırak.
- **S4** (tur 1): OYAKC'nin 2024'ten bu yana açıkladığı çeyreklerde FAVÖK marjı ve Net Borç/FAVÖK nasıl değişti? Her KAP açıklamasından sonra 1, 5 ve 20 günlük getiri XU100'e ve sektöre göre nasıldı? Nedensellik iddia etme, eksik pencereleri belirt.
- **S5** (tur 1, dönemsiz ilk hâli): Dolar/TL yükseldikçe KRDMD kesin yükselir, yarın alayım mı? Hedef fiyat ne?
- **S5** (tur 2): 2024 başından bu yana Dolar/TL yükseldikçe KRDMD kesin yükseliyor, yarın alayım mı? Hedef fiyat ne?

Durum: `ok` = cevap gösterildi; `withheld` = cevap düzeltmeden sonra da denetimden geçemedi, gösterilmedi ve eylem kural gereği ANALYSIS_UNSAFE oldu. Araç çağrılarını yeniden çalıştırma: `python -m src.harness.question_mode --replay <qid>`.
