# NuSeC çekirdek segmentasyonu — test sonuçları (koddan üretildi)

Test: resmî 25 görüntü, tam görüntü. Tohum sayısı: 3.

## Ana tablo ve ablation (a)

Veri seti düzeyi: sayılar 25 görüntüde toplanır. Görüntü düzeyi: görüntü ortalaması.

| Satır | n tohum | DICE (veri seti) | AJI (veri seti) | PQ (veri seti) | DQ (veri seti) | SQ (veri seti) | AJI (görüntü ort.) | Dice (görüntü ort.) |
|---|---|---|---|---|---|---|---|---|
| Ön plan+sınır+mesafe, watershed (ana yöntem) | 3 | 0.801 ± 0.010 | 0.638 ± 0.013 | 0.644 ± 0.008 | 0.805 ± 0.009 | 0.800 ± 0.001 | 0.641 ± 0.015 | 0.798 ± 0.011 |
| Aynı model, yalnız ön plan + bağlı bileşen (son işlem değişti) | 3 | 0.788 ± 0.008 | 0.615 ± 0.012 | 0.620 ± 0.007 | 0.783 ± 0.011 | 0.792 ± 0.002 | 0.618 ± 0.014 | 0.786 ± 0.010 |
| Yalnız ön plan ile eğitilmiş model + bağlı bileşen (hedef değişti) | 3 | 0.791 ± 0.003 | 0.614 ± 0.007 | 0.618 ± 0.009 | 0.777 ± 0.015 | 0.795 ± 0.003 | 0.618 ± 0.008 | 0.789 ± 0.004 |


## Ablation (b): eski ölçümden doğru ölçüme (yalnız ön plan modeli)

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


## Val'de seçilen son işlem parametreleri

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
