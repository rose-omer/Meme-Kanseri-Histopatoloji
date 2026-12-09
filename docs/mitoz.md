# MiDeSeC mitoz tespiti

Kod: `src/histopatoloji/mitoz/`. Ayar: `configs/mitoz.yaml`. Sonuç: `sonuclar/mitoz/`.

## Çalıştırma

```bash
# Veri kökü ayardaki değerden farklıysa:
export MIDESEC_VERI_KOKU="/yol/Ankara University Datasets/MiDeSeC"

python -m histopatoloji.mitoz hazirla                       # ayrım, sızıntı denetimi, veri setleri
python -m histopatoloji.mitoz egit  --deney yama_ham --tohum 42
python -m histopatoloji.mitoz val   --deney yama_ham --tohum 42   # eşik val'de seçilir, dondurulur
python -m histopatoloji.mitoz final --deney yama_ham --tohum 42   # resmî test, bir kez
python -m histopatoloji.mitoz rapor                         # tablolar, şekiller, bu belgenin sonuç bölümü
```

- `final` ikinci kez çalışınca reddeder. Bilerek yinelemek için `--yeniden` gerekir. Her test
  koşusu `sonuclar/mitoz/test_gunlugu.csv` dosyasına eklenir.
- `HISTOPATOLOJI_GPU_KILIDI` tanımlıysa eğitim bu klasörü kilit olarak alır ve sonunda bırakır.
- Eğitimden önce boş VRAM ve boş RAM denetlenir (`kaynak_kapisi`). Eğitimde boş RAM 5 GB altına
  inerse eğitim durur.
- Ultralytics ayarları `calismalar/mitoz/ultralytics_ayar/` altına yönlenir; genel ayar dosyası
  değişmez.

## Veri ve ayrım

- Resmî ayrım korunur: train 35 görüntü (`P0_xx`), test 15 görüntü (`P00_xx`).
- Val, resmî train'den görüntü bazlı seçilir: 7 görüntü, tohum 42. Ayrım:
  `sonuclar/mitoz/ayrim.json`.
- Ayrım hasta bazlı değildir: dosya adında hasta kimliği yok.
- Her görüntünün `.bmp` ve `.jpg` kopyası var. `.bmp` seçildi: kayıpsız; `.jpg` aynı görüntünün
  kayıplı kopyası (ortalama piksel farkı ~2 gri düzey). Stem başına tek görüntü okunur.
- Sızıntı denetimi: train/val/test stem kesişimi ve dosya içeriği (MD5) kesişimi boş olmalı;
  değilse `SizintiHatasi`.
- CSV dosyalarında başlık yok; her satır bir mitoz konturu `x,y,x,y,...`. Satır sonunda boş
  alanlar (`,,,`) var. Okuyucu bunları atlar. pandas varsayılan başlıkla okursa ilk mitoz kaybolur.

## Etiket

- Kutu: kontur min/max + 4 px pay; kenar 24 px'ten kısaysa merkez etrafında büyütülür; görüntüye
  kırpılır. Ölçülen kontur genişliği ortancası 38 px.
- Değerlendirme noktası: kontur ağırlık merkezi (`cv2.moments`).

## Eğitim

- Model: YOLO11s (ultralytics, COCO ön eğitimli `yolo11s.pt`).
- Ana model (`yama_ham`): 640 px örtüşmeli yamalar, adım 480 px (%25 bindirme). 1024 px kenarda
  yama konumları 0 ve 384. Yalnız train'de mitozsuz yamaların %50'si tutulur; val yamalarının
  hepsi tutulur.
- Ortak hiperparametreler: 100 epoch, patience 30, AdamW, lr0 0,001, yatay ve dikey çevirme,
  mosaic. Bütün değerler `configs/mitoz.yaml` içinde.
- Ultralytics en iyi ağırlığı val mAP'ine göre seçer. Val yalnız train'den gelir.

## Çıkarım

- Val ve test tam 1024 px görüntü üzerinde değerlendirilir.
- Yama modeli: aynı yama ızgarası, bütün pencereler (boş olanlar dahil) modelden geçer. Pencere
  tahminleri görüntü koordinatına taşınır ve birleştirilir: skora göre açgözlü; IoU > 0,3 ya da
  merkez mesafesi < 12 px olan ikinci kutu atılır.
- Tam görüntü modeli: tek geçiş, imgsz 1024.

## Metrik

- Ana metrik: merkez mesafeli birebir eşleşme. Macar algoritması (`scipy linear_sum_assignment`)
  tahmin ve GT merkezlerini eşler. Mesafe ≤ 30 px olan çift TP. Eşleşmeyen tahmin FP, eşleşmeyen
  GT FN. P/R/F1 mikro (bütün görüntülerin toplamı).
- 30 px gerekçesi: ortanca mitoz yaklaşık 38 px; 30 px bir mitoz çapına yakın. MIDOG kuralı
  (7,5 µm; 0,25 µm/px'te 30 px) ile aynı büyüklükte. MiDeSeC piksel boyutu bu belgede
  doğrulanmadı.
- İkincil metrik: ultralytics mAP50 (tam görüntü, imgsz 1024). Yalnız bilgi.
- conf eşiği val'de F1'i en çoklayarak seçilir (0,05–0,95, adım 0,01). Eşitlikte düşük eşik.
  Eşik teste dondurulur.
- Test 15 görüntü: F1 için %95 bootstrap güven aralığı (görüntüler yeniden örneklenir, 2000 kez;
  her örnekte tohum F1'lerinin ortalaması).

## Ablation

Her satır ana modelden tek değişkenle ayrılır. Ayrım ve hiperparametre aynıdır.

| Deney | Değişken |
|---|---|
| `yama_ham` | ana model |
| `tam_ham` | 1024 px tam görüntü eğitimi (imgsz 1024, batch 8) |
| `yama_reinhard` | Reinhard boya normalizasyonu (LAB ortalama/std, referans: 28 train görüntüsü) |
| `yama_macenko` | Macenko boya normalizasyonu (referans: train görüntülerinin boya matrisi ortancası) |
| `yama_ham_bulanik` | ana model ağırlıkları + bulanık mantık yeniden puanlama |

- Boya referansı yalnız train görüntülerinden kestirilir; val/test aynı referansa taşınır.
- Bulanık mantık: 0. derece Sugeno. Girdiler: YOLO güveni, kutu alanı, kutu içi ortalama gri
  düzey. Alan ve gri düzey için "tipik" üyeliği train GT kutularının %5/%25/%75/%95
  yüzdeliklerinden kurulur. Skor = (1 − w) · güven + w · bulanık. w (0–1, adım 0,1) ve eşik
  val'de birlikte seçilir. w = 0 seçilirse katman katkı vermez.
- Tam görüntü ablation'ında imgsz ve batch eğitim türünün gereği olarak farklıdır.

## Sonuçlar

Aşağıdaki bölüm `python -m histopatoloji.mitoz rapor` ile üretilir. Elle sayı yazılmaz.
Şekiller: `sonuclar/mitoz/val_esik_egrisi.png`, `sonuclar/mitoz/ornek_tahminler.png`.

<!-- SONUCLAR_BASLA: rapor komutu yazar -->

### Veri

| bolum | goruntu | mitoz | mitozsuz_goruntu |
|---|---|---|---|
| train | 28 | 96 | 0 |
| val | 7 | 19 | 0 |
| test | 15 | 48 | 0 |

### Deney özeti (tohumlar üzerinde ortalama ± std)

| deney | tohum | esik (val) | val F1 | test P | test R | test F1 | F1 %95 GA | test mAP50 |
|---|---|---|---|---|---|---|---|---|
| yama_ham | 3 | 0.650 ± 0.078 | 0.677 ± 0.049 | 0.665 ± 0.137 | 0.458 ± 0.165 | 0.535 ± 0.156 | [0.471, 0.587] | 0.487 ± 0.177 |
| tam_ham | 3 | 0.577 ± 0.125 | 0.737 ± 0.023 | 0.872 ± 0.027 | 0.417 ± 0.042 | 0.562 ± 0.033 | [0.479, 0.631] | 0.620 ± 0.089 |
| yama_reinhard | 3 | 0.600 ± 0.193 | 0.705 ± 0.021 | 0.824 ± 0.143 | 0.403 ± 0.048 | 0.534 ± 0.011 | [0.436, 0.630] | 0.596 ± 0.043 |
| yama_macenko | 3 | 0.540 ± 0.200 | 0.706 ± 0.055 | 0.712 ± 0.157 | 0.583 ± 0.116 | 0.624 ± 0.011 | [0.527, 0.706] | 0.692 ± 0.003 |
| yama_ham_bulanik | 3 | 0.563 ± 0.118 | 0.705 ± 0.039 | 0.605 ± 0.020 | 0.493 ± 0.197 | 0.528 ± 0.136 | [0.461, 0.584] | — |

### Tohum başına sonuçlar

| deney | tohum | esik | w | val_f1 | tp | fp | fn | p | r | f1 | map50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yama_ham | 42 | 0.56 | 0.0 | 0.684 | 25 | 18 | 23 | 0.581 | 0.521 | 0.549 | 0.481 |
| yama_ham | 7 | 0.69 | 0.0 | 0.722 | 28 | 6 | 20 | 0.824 | 0.583 | 0.683 | 0.668 |
| yama_ham | 2024 | 0.7 | 0.0 | 0.625 | 13 | 9 | 35 | 0.591 | 0.271 | 0.371 | 0.313 |
| tam_ham | 42 | 0.72 | 0.0 | 0.75 | 18 | 2 | 30 | 0.9 | 0.375 | 0.529 | 0.632 |
| tam_ham | 7 | 0.52 | 0.0 | 0.75 | 22 | 4 | 26 | 0.846 | 0.458 | 0.595 | 0.701 |
| tam_ham | 2024 | 0.49 | 0.0 | 0.71 | 20 | 3 | 28 | 0.87 | 0.417 | 0.563 | 0.526 |
| yama_reinhard | 42 | 0.82 | 0.0 | 0.727 | 18 | 1 | 30 | 0.947 | 0.375 | 0.537 | 0.644 |
| yama_reinhard | 7 | 0.46 | 0.0 | 0.686 | 18 | 3 | 30 | 0.857 | 0.375 | 0.522 | 0.561 |
| yama_reinhard | 2024 | 0.52 | 0.0 | 0.703 | 22 | 11 | 26 | 0.667 | 0.458 | 0.543 | 0.581 |
| yama_macenko | 42 | 0.49 | 0.0 | 0.769 | 27 | 13 | 21 | 0.675 | 0.562 | 0.614 | 0.696 |
| yama_macenko | 7 | 0.76 | 0.0 | 0.667 | 23 | 3 | 25 | 0.885 | 0.479 | 0.622 | 0.691 |
| yama_macenko | 2024 | 0.37 | 0.0 | 0.683 | 34 | 25 | 14 | 0.576 | 0.708 | 0.636 | 0.69 |
| yama_ham_bulanik | 42 | 0.49 | 0.4 | 0.703 | 27 | 16 | 21 | 0.628 | 0.562 | 0.593 | nan |
| yama_ham_bulanik | 7 | 0.5 | 0.4 | 0.744 | 31 | 21 | 17 | 0.596 | 0.646 | 0.62 | nan |
| yama_ham_bulanik | 2024 | 0.7 | 0.6 | 0.667 | 13 | 9 | 35 | 0.591 | 0.271 | 0.371 | nan |

Toplam eğitim süresi (GPU): 23.7 dk

<!-- SONUCLAR_BITIR -->

### Yorum

- Tohumlar arası fark büyük. Ana modelde bir tohum erken durdu ve belirgin düşük kaldı.
- Val 7 görüntü ve 19 mitoz içerir. Eşik seçimi bu yüzden gürültülü; tohumlar farklı eşik seçti.
- Ablation satırlarının güven aralıkları örtüşüyor. Hiçbir değişken kesin üstünlük göstermiyor.
- Macenko en yüksek ortalama test F1'ini ve tohumlar arası en küçük sapmayı verdi; fark yine de
  güven aralığı içinde.
- Tam görüntü eğitimi yüksek kesinlik, düşük duyarlılık verdi.
- Bulanık katman val'de w > 0 seçti. Testte ana modelden belirgin ayrılmadı.
- Test 15 görüntü ve 48 mitozdur. Sonuçlar küçük örneklem sınırını taşır.

## Önceki defterle karşılaştırma

Önceki Kaggle defteri (`ogrencino-2212101025-midesec`) şu sayıları verdi: F1 0,8199
(TP 107, FP 15, FN 32), Recall 0,7698, Precision 0,8770. Bu sayılar şu nedenlerle şişkindi:

- Train ve test birleştirilip yeniden karıştırıldı. "Test" resmî test değildi.
- Test yamalarından yalnız mitozlu olanlar tutuldu. Boş yamalardaki yanlış alarmlar sayılmadı.
- TP konuma bakmadan sayıdan hesaplandı: bir yamada tahmin sayısı GT sayısına eşitse hepsi TP
  sayıldı.
- Örtüşmeli yamalarda aynı mitoz birden çok yamada sayıldı: TP+FN = 139. 15 görüntüde ortalama
  ~49 mitoz beklenir (163 × 15/50); resmî testte 48.
- Bulanık mantık ağırlıkları ve eşik test üzerinde denendi.
- "Hasta bazlı ayrım" dendi; hasta kimliği olmadığı için yapılamazdı.

Aynı defterde resmî test üzerinde ultralytics çıktısı: P 0,719, R 0,320, mAP50 0,530. Bu paket
mitozları tam görüntüde, konumla eşleştirerek ve eşiği val'de dondurarak ölçer.
