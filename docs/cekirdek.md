# NuSeC çekirdek segmentasyonu

Kaynak kod: `src/histopatoloji/cekirdek/`. Ayar: `configs/cekirdek.yaml`. Sonuçlar:
`sonuclar/cekirdek/`. Bu belgedeki bütün sayılar `sonuclar/cekirdek/` içindeki koddan üretilmiş
dosyalardan kopyalanır; elle hesaplanmış sayı yoktur.

## Veri
- NuSeC: resmî train 75, test 25 görüntü. Görüntü 1024x1024 RGB uint8 TIFF.
- Maske: float32 TIFF, tamsayı örnek (instance) etiketi; 0 arka plan. Okurken tamsayı olduğu
  denetlenir ve int32'ye çevrilir. TIFF LZW sıkıştırmalı; `tifffile` `imagecodecs` ister, bu
  yüzden Pillow ile okunur.
- Görüntü-maske eşlemesi dosya adıyla yapılır (`00.tif.tif` ↔ `00.tif.tif`); eksik dosyada hata.
- Veri yolu: `configs/cekirdek.yaml` → `veri_koku`; `NUSEC_VERI_KOKU` ortam değişkeni geçer.
- Doğrulama: `python -m histopatoloji.cekirdek.veri` → `sonuclar/cekirdek/veri_dogrulama.json`.

## Yöntem
1. Ayrım: resmî train/test korunur. Val, train'den görüntü bazlı 15 görüntü (tohum 42).
   Ad ve piksel özeti (MD5) kesişimi varsa `SizintiHatasi` (AssertionError) verilir; eğitim,
   val seçimi ve test başlamadan önce denetlenir.
2. Artırma ayrımdan sonra ve yalnız train yamalarında: rastgele örtüşmeli 512x512 yama, rot90 +
   çevirme (8 dihedral durum), hafif parlaklık / kontrast / kanal kazancı.
3. Model: `segmentation-models-pytorch` U-Net, ResNet34 kodlayıcı (ImageNet ağırlığı). bf16
   karışık hassasiyet, AdamW, kosinüs öğrenme oranı.
4. Hedefler (ana model, 3 kanal): ön plan; örnek içi sınır bandı (2 px); örnek başına
   normalleştirilmiş mesafe haritası. Kayıp: ön plan ve sınır için BCE + Dice, mesafe için MSE.
5. Örnek ayırma: işaretçili watershed. İşaretçi ya mesafe > t ya da (ön plan − sınır) > t.
   İşaretçisi olmayan ön plan parçaları ayrı örnek olur. Küçük örnekler atılır.
6. Çıkarım: tam görüntüde 512 pencere, 256 adım, Gauss ağırlıklı birleştirme. Boş yama atılmaz.
7. Seçimler:
   - Ağırlık (checkpoint): her 250 iterasyonda val AJI (sabit varsayılan son işlemle); en iyisi.
   - Son işlem parametreleri: val'de ızgara taraması, en yüksek veri seti düzeyi val AJI.
   - Test: `--final` bir kez; `sonuclar/cekirdek/test_kosusu.json` kaydı varken `--yeniden`
     olmadan ikinci koşu reddedilir.
8. Metrikler (görüntü düzeyi ortalama ve veri seti düzeyi toplam):
   - Piksel Dice (ikili ön plan).
   - AJI (Kumar ve ark. 2017): her GT en yüksek IoU'lu tahminle eşlenir; eşlenmeyen tahminlerin
     alanı birleşime eklenir. GT gerçek örnek maskesidir.
   - PQ = DQ × SQ; eşleşme IoU > 0,5.

## Kullanıcının eski defterindeki hatalar ve düzeltmesi
| Eski defter | Bu paket |
|---|---|
| Artırma ayrımdan önce; val yamaları train görüntülerinden | Önce görüntü bazlı ayrım, sonra artırma; sızıntı denetimi |
| Yama bazlı ayrım | Görüntü bazlı ayrım |
| Watershed ızgarası testte (AJI fonksiyonu tanımsızken: hepsi 0) | Izgara yalnız val'de |
| GT ikili yapılıp bağlı bileşenlerle örnekleniyor | Gerçek örnek maskesi |
| AJI açgözlü birebir eşleşme | Standart AJI |
| Testte boş yamalar atılıyor; yama ortalaması | Tam görüntü, bütün pencereler, görüntü ve veri seti düzeyi |

## Çalıştırma
```
.venv/Scripts/python -m histopatoloji.cekirdek.veri
.venv/Scripts/python -m histopatoloji.cekirdek.egit --deney tam --tohum 42
.venv/Scripts/python -m histopatoloji.cekirdek.egit --deney onplan --tohum 42
.venv/Scripts/python -m histopatoloji.cekirdek.degerlendir --val
.venv/Scripts/python -m histopatoloji.cekirdek.degerlendir --final
```
Eğitim ve olasılık hesabı ayardaki `gpu_kilidi` klasörünü kilit olarak alır (doluysa 60 sn aralıkla bekler) ve
VRAM ≥ 7 GB, boş commit ≥ 8 GB kapısını denetler; eğitimde boş commit 5 GB altına inerse durur.

## Sonuçlar
Aşağıdaki tablolar `sonuclar/cekirdek/test_sonuclari.md` dosyasından kopyalandı (`degerlendir --final` üretir).

Test: resmî 25 görüntü, tam görüntü. Tohum sayısı: 3.

### Ana tablo ve ablation (a)

Veri seti düzeyi: sayılar 25 görüntüde toplanır. Görüntü düzeyi: görüntü ortalaması.

| Satır | n tohum | DICE (veri seti) | AJI (veri seti) | PQ (veri seti) | DQ (veri seti) | SQ (veri seti) | AJI (görüntü ort.) | Dice (görüntü ort.) |
|---|---|---|---|---|---|---|---|---|
| Ön plan+sınır+mesafe, watershed (ana yöntem) | 3 | 0.801 ± 0.010 | 0.638 ± 0.013 | 0.644 ± 0.008 | 0.805 ± 0.009 | 0.800 ± 0.001 | 0.641 ± 0.015 | 0.798 ± 0.011 |
| Aynı model, yalnız ön plan + bağlı bileşen (son işlem değişti) | 3 | 0.788 ± 0.008 | 0.615 ± 0.012 | 0.620 ± 0.007 | 0.783 ± 0.011 | 0.792 ± 0.002 | 0.618 ± 0.014 | 0.786 ± 0.010 |
| Yalnız ön plan ile eğitilmiş model + bağlı bileşen (hedef değişti) | 3 | 0.791 ± 0.003 | 0.614 ± 0.007 | 0.618 ± 0.009 | 0.777 ± 0.015 | 0.795 ± 0.003 | 0.618 ± 0.008 | 0.789 ± 0.004 |


### Ablation (b): eski ölçümden doğru ölçüme (yalnız ön plan modeli)

Her adım bir öncekinden tek değişkenle ayrılır. E0–E3 yama ortalaması, E4–E6 görüntü ortalaması. Değerler tohumlar üzerinde ort ± std.

| Adım | Değişiklik | Birim | Dice | AJI | PQ |
|---|---|---|---|---|---|
| E0 | Eski protokol: 256 yama, boş yama atılır, ikili GT, açgözlü AJI, yama ort. | 399 | 0.780 ± 0.005 | 0.561 ± 0.004 | 0.489 ± 0.007 |
| E1 | + GT gerçek örnek maskesi | 399 | 0.780 ± 0.005 | 0.567 ± 0.005 | 0.489 ± 0.007 |
| E2 | + standart AJI | 399 | 0.780 ± 0.005 | 0.566 ± 0.004 | 0.489 ± 0.007 |
| E3 | + boş yamalar dahil | 400 | 0.778 ± 0.005 | 0.565 ± 0.004 | 0.488 ± 0.007 |
| E4 | + tam görüntüde ölçüm (yamalar birleştirilir, görüntü ort.) | 25 | 0.795 ± 0.004 | 0.586 ± 0.004 | 0.528 ± 0.007 |
| E5 | + kayan pencere 512/256 çıkarım | 25 | 0.797 ± 0.006 | 0.593 ± 0.006 | 0.547 ± 0.008 |
| E6 | + val'de seçilmiş bağlı bileşen son işlemi | 25 | 0.789 ± 0.004 | 0.618 ± 0.008 | 0.617 ± 0.008 |
| E0* | Ana model (ön plan kanalı), eski protokolle ölçülürse | 399 | 0.784 ± 0.011 | 0.564 ± 0.012 | 0.490 ± 0.007 |


Kullanıcının defteri (TF U-Net, sıfırdan): Dice 0.494, AJI 0.311 (E0 protokolü).


### Val'de seçilen son işlem parametreleri

| Koşu | Son işlem | Parametre | Val AJI |
|---|---|---|---|
| tam_t7 | watershed | {"t_onplan": 0.5, "isaretci": "mesafe", "t_isaretci": 0.3, "min_alan": 90} | 0.654 |
| tam_t7 | bilesen | {"t_onplan": 0.7, "min_alan": 60} | 0.635 |
| tam_t42 | watershed | {"t_onplan": 0.5, "isaretci": "onplan_sinir", "t_isaretci": 0.8, "min_alan": 120} | 0.646 |
| tam_t42 | bilesen | {"t_onplan": 0.7, "min_alan": 60} | 0.630 |
| tam_t2024 | watershed | {"t_onplan": 0.6, "isaretci": "onplan_sinir", "t_isaretci": 0.8, "min_alan": 90} | 0.654 |
| tam_t2024 | bilesen | {"t_onplan": 0.8, "min_alan": 60} | 0.633 |
| onplan_t7 | bilesen | {"t_onplan": 0.6, "min_alan": 60} | 0.630 |
| onplan_t42 | bilesen | {"t_onplan": 0.6, "min_alan": 120} | 0.633 |
| onplan_t2024 | bilesen | {"t_onplan": 0.7, "min_alan": 0} | 0.634 |

### Yorum
- Ana yöntem (ön plan+sınır+mesafe, watershed) bağlı bileşene göre AJI ve PQ'yu yaklaşık
  0,02 artırır. Kazanç son işlemden gelir: aynı modelde yalnız son işlem değişince fark aynı;
  yalnız ön planla eğitmek ek kayıp getirmez.
- GT'de bitişik çekirdek azdır: ikili maskenin bağlı bileşenleri örneklerin yalnız ~%1'ini
  birleştirir (`veri_dogrulama.json`). Bu yüzden ikili GT ile ölçmek AJI'yi az değiştirir (E0→E1).
- Eski ölçüm protokolü (E0) aynı modelde AJI'yi ~0,06, PQ'yu ~0,13 düşük gösterir. En büyük
  paylar: yama kenarında bölünen çekirdekler (E3→E4), örtüşmesiz yama çıkarımı (E4→E5) ve eski
  watershed'in aşırı bölmesi (E5→E6).
- Kullanıcının 0,494 Dice / 0,311 AJI değeri, bu modelin eski protokoldeki değerinin (E0)
  çok altında. Farkın çoğu ölçümden değil modelden gelir (sıfırdan eğitilmiş TF U-Net, ikili
  hedef). Defterin TF modeli burada yeniden eğitilmedi; bu pay ayrıca ölçülmedi.
- Test bir kez ölçüldü. İkinci `--final --yeniden` koşusu yalnız şekil başlığı çakışmasını
  düzeltmek için yapıldı; parametre ve metrik kodu değişmedi; bütün CSV ve tablo dosyaları
  bayt düzeyinde aynı çıktı.

![Örnek tahminler](../sonuclar/cekirdek/ornek_tahminler.png)

