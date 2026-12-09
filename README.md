# Meme kanseri histopatoloji: mitoz tespiti ve çekirdek segmentasyonu

[![CI](https://github.com/rose-omer/Meme-Kanseri-Histopatoloji/actions/workflows/ci.yml/badge.svg)](https://github.com/rose-omer/Meme-Kanseri-Histopatoloji/actions/workflows/ci.yml)

Ankara Üniversitesi MiDeSeC ve NuSeC veri setleri üzerinde iki hat. Mitoz tespitinde YOLO11 kullanılır.
Çekirdek segmentasyonunda U-Net ve watershed kullanılır. İki hatta da test kümesi yalnız bir kez ölçülür.
Bütün tablolar koddan üretilir.

> **Uyarı.** Eğitim ve araştırma çalışmasıdır. Tıbbi teşhis için kullanılmaz.

Bu depo, aynı veri setinde yaptığım Kaggle sınav defterlerinin düzeltilmiş hâlidir. Eski defterlerdeki
hatalar ve düzeltmeleri aşağıda.

## Sonuçlar

Şekiller koddan üretilir: `sonuclar/mitoz/ornek_tahminler.png`, `sonuclar/cekirdek/ornek_tahminler.png`.

![Mitoz tespiti: test görüntülerinde örnek tahminler](sonuclar/mitoz/ornek_tahminler.png)

### Mitoz tespiti (MiDeSeC)

Resmî test: 15 görüntü, 48 mitoz. Eşleşme: merkez mesafesi ≤ 30 px, birebir. Eşik val'de seçildi.
3 tohum, ortalama ± std. Tam tablo: [sonuclar/mitoz/tablolar.md](sonuclar/mitoz/tablolar.md).

| Deney | Değişken | Test P | Test R | Test F1 | F1 %95 GA |
|---|---|---|---|---|---|
| yama_ham | ana model | 0.665 ± 0.137 | 0.458 ± 0.165 | 0.535 ± 0.156 | [0.471, 0.587] |
| tam_ham | 1024 px tam görüntü eğitimi | 0.872 ± 0.027 | 0.417 ± 0.042 | 0.562 ± 0.033 | [0.479, 0.631] |
| yama_reinhard | Reinhard boya normalizasyonu | 0.824 ± 0.143 | 0.403 ± 0.048 | 0.534 ± 0.011 | [0.436, 0.630] |
| yama_macenko | Macenko boya normalizasyonu | 0.712 ± 0.157 | 0.583 ± 0.116 | 0.624 ± 0.011 | [0.527, 0.706] |
| yama_ham_bulanik | + bulanık mantık yeniden puanlama | 0.605 ± 0.020 | 0.493 ± 0.197 | 0.528 ± 0.136 | [0.461, 0.584] |

- Güven aralıkları örtüşür. Test 15 görüntü; hiçbir değişken kesin üstün değildir.
- Macenko en yüksek ortalama F1'i ve en küçük tohum sapmasını verdi.
- Bulanık mantık katmanı testte ana modelden ayrılmadı.

### Çekirdek segmentasyonu (NuSeC)

Resmî test: 25 tam görüntü. Metrikler veri seti düzeyinde. 3 tohum, ortalama ± std.
Tam tablo: [sonuclar/cekirdek/test_sonuclari.md](sonuclar/cekirdek/test_sonuclari.md).

| Yöntem | Dice | AJI | PQ |
|---|---|---|---|
| Ön plan + sınır + mesafe, watershed (ana yöntem) | 0.801 ± 0.010 | 0.638 ± 0.013 | 0.644 ± 0.008 |
| Aynı model, yalnız ön plan + bağlı bileşen | 0.788 ± 0.008 | 0.615 ± 0.012 | 0.620 ± 0.007 |
| Yalnız ön planla eğitilmiş model + bağlı bileşen | 0.791 ± 0.003 | 0.614 ± 0.007 | 0.618 ± 0.009 |

- AJI ve PQ veri setindeki gerçek örnek maskeleriyle hesaplanır.
- Watershed, bitişik çekirdekleri ayırarak AJI'yi yaklaşık 2 puan artırdı.

## Eski defterlerde neyi yanlış yaptım

İki MiDeSeC defteri (`koseomer`, `omer38ksoft`) ve bir NuSeC defteri (`koseomer`) incelendi.

| Eski defter | Hata | Bu depoda |
|---|---|---|
| MiDeSeC | Train ve test birleştirilip yeniden karıştırıldı; bir sürümde resmî test hiç kullanılmadı | Resmî 35/15 ayrımı korunur; val yalnız train'den; sızıntı denetimi (stem ve MD5) |
| MiDeSeC | Val/test yamalarında yalnız mitozlu yamalar tutuldu | Test tam görüntüde; bütün pencereler modelden geçer |
| MiDeSeC | TP konuma bakmadan sayıdan hesaplandı; örtüşen yamalarda aynı mitoz birkaç kez sayıldı | Merkez mesafeli birebir eşleşme (Macar algoritması) |
| MiDeSeC | Eşik ve bulanık ağırlıklar testte seçildi | Hepsi val'de seçilir; test bir kez ölçülür, ikinci koşu reddedilir |
| MiDeSeC | Sonuç tabloları elle yazıldı ("0.9236" hiçbir hücrede üretilmiyor) | Bütün tablolar `rapor` komutuyla üretilir |
| MiDeSeC | "Hasta bazlı ayrım" yazıldı, yapılmadı | Dosya adında hasta kimliği yok; bu iddia kaldırıldı |
| NuSeC | Artırma ayrımdan önce yapıldı; aynı yamanın kopyaları train ve val'e düştü | Önce ayrım, sonra artırma |
| NuSeC | Watershed parametreleri test kümesinde arandı | Val'de seçilir |
| NuSeC | AJI ikili maskenin bağlı bileşenleriyle hesaplandı | Gerçek örnek maskesiyle standart AJI ve PQ |

Defterdeki mitoz F1'i 0.82 görünüyordu; doğru ölçümde 0.53–0.62. NuSeC defterinin Dice 0.494 / AJI 0.311
sonucu ise ölçümden çok modelden geliyordu: aynı eski protokolle bu depodaki model Dice 0.780, AJI 0.561
verir ([adım adım tablo](sonuclar/cekirdek/test_sonuclari.md)).

## Nasıl çalışır

1. **Ayrım.** Resmî train/test korunur. Val, train'den görüntü bazlı ayrılır (MiDeSeC 7, NuSeC 15
   görüntü). Kesişim varsa kod durur.
2. **Etiket.** MiDeSeC CSV'si başlıksızdır; her satır bir mitoz konturu. Kontur kutuya ve ağırlık
   merkezine çevrilir. NuSeC maskeleri örnek etiketlidir ve olduğu gibi kullanılır.
3. **Eğitim.** Mitoz: YOLO11s, 640 px örtüşmeli yamalar. Çekirdek: U-Net (ResNet34), ön plan, sınır ve
   mesafe çıkışları.
4. **Çıkarım.** Val ve test tam görüntüde yapılır: kayan pencere tahminleri birleştirilir.
5. **Seçim.** conf eşiği, bulanık ağırlık ve watershed parametreleri yalnız val'de seçilir.
6. **Test.** Resmî test bir kez ölçülür. Sonuç günlüğe yazılır; ikinci koşu `--yeniden` olmadan reddedilir.

Ayrıntı: [docs/mitoz.md](docs/mitoz.md), [docs/cekirdek.md](docs/cekirdek.md).

## Kurulum

1. Python 3.12 ve [uv](https://docs.astral.sh/uv/) kurun.
2. Depoyu klonlayıp ortamı kurun. Windows'ta CUDA 13.0 torch, Linux'ta CPU torch kurulur.

   ```bash
   git clone https://github.com/rose-omer/Meme-Kanseri-Histopatoloji.git
   cd Meme-Kanseri-Histopatoloji
   uv sync
   ```

3. Veri setini Kaggle'dan indirin: [sonianmty/nusec-and-midesec](https://www.kaggle.com/datasets/sonianmty/nusec-and-midesec).
   Arşivi depo kökünde `veri/` klasörüne açın (varsayılan yol `veri/Ankara University Datasets/`).
   Başka yerdeyse `MIDESEC_VERI_KOKU` ve `NUSEC_VERI_KOKU` ortam değişkenlerine yazın. Veri repoya
   girmez.

## Çalıştırma

```bash
# Mitoz (MiDeSeC)
uv run python -m histopatoloji.mitoz hazirla
uv run python -m histopatoloji.mitoz egit  --deney yama_ham --tohum 42
uv run python -m histopatoloji.mitoz val   --deney yama_ham --tohum 42
uv run python -m histopatoloji.mitoz final --deney yama_ham --tohum 42
uv run python -m histopatoloji.mitoz rapor
```

Çekirdek (NuSeC) komutları: [docs/cekirdek.md](docs/cekirdek.md).

Eğitim GPU ister. RTX 5070 Ti'de bir mitoz eğitimi 1–2,5 dakika, bir çekirdek eğitimi yaklaşık 4 dakika
sürdü.

## Test

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

Testler küçük sahte verilerle çalışır. GPU, veri ve eğitim gerekmez.

## Dosyalar

| Yol | İçerik |
|---|---|
| `src/histopatoloji/mitoz/` | veri, yama, metrik, boya normalizasyonu, bulanık mantık, eğitim, değerlendirme, rapor |
| `src/histopatoloji/cekirdek/` | veri, eğitim, çıkarım, watershed, AJI/PQ metrikleri |
| `configs/` | deney ayarları (YAML) |
| `sonuclar/` | koddan üretilen tablolar ve şekiller |
| `docs/` | yöntem ayrıntıları |
| `tests/` | pytest (sahte verilerle) |

## Veri ve atıf

Veri: Ankara Üniversitesi, TÜBİTAK 121E379 projesi. Kullanırken şu çalışmalara atıf yapın:

- Samet, R., Nemati, N., Hancer, E., Sak, S., Kirmizi, B. A., & Yildirim, Z. (2025). MiDeSeC: A Dataset
  for Mitosis Detection and Segmentation in Breast Cancer Histopathology Images. arXiv:2507.14271.
- Samet, R., Nemati, N., Hancer, E., Sak, S., & Kirmizi, B. A. (2025). NuSeC: A Dataset for Nuclei
  Segmentation in Breast Cancer Histopathology Images. arXiv:2507.14272.
- Nemati, N., Samet, R., Hançer, E., Sak, S. D., Kirmizi, A. B., & Yildirim, Z. (2025). Deep learning
  methodologies for nuclei segmentation and mitosis detection in histopathological images analysis.
  KSÜ Mühendislik Bilimleri Dergisi, 28(2), 785–801.

## Lisans

Kod [AGPL-3.0](LICENSE). Ultralytics YOLO AGPL-3.0 lisanslı olduğu için depo da bu lisansı kullanır.
Veri setinin kendi koşulları geçerlidir.
