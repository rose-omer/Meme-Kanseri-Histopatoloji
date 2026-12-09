"""Örnek segmentasyonu metrikleri: piksel Dice, AJI (Kumar 2017), PQ (Kirillov 2019).

Her fonksiyon toplanabilir sayılar döndürür; veri seti düzeyi değer sayıların toplamından,
görüntü düzeyi değer her görüntünün kendi oranından hesaplanır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def sirali_etiket(etiket: np.ndarray) -> np.ndarray:
    """Etiketleri 1..N yapar (0 arka plan kalır)."""
    degerler, ters = np.unique(etiket, return_inverse=True)
    ters = ters.reshape(etiket.shape)
    if degerler[0] != 0:
        return (ters + 1).astype(np.int32)
    return ters.astype(np.int32)


def kesisim_matrisi(gt: np.ndarray, tahmin: np.ndarray):
    """(n_gt, n_tahmin) kesişim matrisi ve alanlar. Etiketler 1..N sıralı olmalı."""
    n_g = int(gt.max())
    n_t = int(tahmin.max())
    g = gt.ravel().astype(np.int64)
    t = tahmin.ravel().astype(np.int64)
    ortak = (g > 0) & (t > 0)
    kes = np.bincount((g[ortak] - 1) * n_t + (t[ortak] - 1), minlength=n_g * n_t)
    kes = kes.reshape(n_g, n_t)
    alan_g = np.bincount(g, minlength=n_g + 1)[1:]
    alan_t = np.bincount(t, minlength=n_t + 1)[1:]
    return kes, alan_g, alan_t


@dataclass
class Sayilar:
    """Bir görüntünün toplanabilir sayıları."""

    dice_kes: int = 0
    dice_top: int = 0
    aji_c: int = 0
    aji_u: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    iou_top: float = 0.0

    def __add__(self, o: Sayilar) -> Sayilar:
        return Sayilar(*(getattr(self, k) + getattr(o, k) for k in self.__dataclass_fields__))

    def oranlar(self) -> dict[str, float]:
        dice = 2 * self.dice_kes / self.dice_top if self.dice_top else 1.0
        aji = self.aji_c / self.aji_u if self.aji_u else 1.0
        payda = self.tp + 0.5 * self.fp + 0.5 * self.fn
        dq = self.tp / payda if payda else 1.0
        sq = self.iou_top / self.tp if self.tp else 0.0
        return {"dice": dice, "aji": aji, "pq": dq * sq, "dq": dq, "sq": sq}


def dice_sayilari(gt_ikili: np.ndarray, tahmin_ikili: np.ndarray) -> tuple[int, int]:
    g = gt_ikili.astype(bool)
    t = tahmin_ikili.astype(bool)
    return int((g & t).sum()), int(g.sum() + t.sum())


def aji_sayilari(gt: np.ndarray, tahmin: np.ndarray) -> tuple[int, int]:
    """Standart AJI (Kumar ve ark. 2017).

    Her GT örneği en yüksek IoU'lu tahminle eşlenir (bir tahmin birden çok GT'ye eşlenebilir).
    Kesişimi olmayan GT'nin alanı birleşime eklenir. Hiçbir GT'ye eşlenmeyen tahminlerin alanı
    birleşime eklenir. AJI = C / U.
    """
    gt = sirali_etiket(gt)
    tahmin = sirali_etiket(tahmin)
    kes, alan_g, alan_t = kesisim_matrisi(gt, tahmin)
    if kes.shape[0] == 0:
        return 0, int(alan_t.sum())
    if kes.shape[1] == 0:
        return 0, int(alan_g.sum())
    birlesim = alan_g[:, None] + alan_t[None, :] - kes
    iou = kes / np.maximum(birlesim, 1)
    eslesen = iou.argmax(axis=1)
    var = iou.max(axis=1) > 0
    satir = np.arange(len(alan_g))
    c = int(kes[satir[var], eslesen[var]].sum())
    u = int(birlesim[satir[var], eslesen[var]].sum()) + int(alan_g[~var].sum())
    kullanilan = np.zeros(len(alan_t), dtype=bool)
    kullanilan[eslesen[var]] = True
    u += int(alan_t[~kullanilan].sum())
    return c, u


def pq_sayilari(gt: np.ndarray, tahmin: np.ndarray) -> tuple[int, int, int, float]:
    """IoU > 0.5 eşleşmesi (tekil olduğu kanıtlıdır): TP, FP, FN, TP IoU toplamı."""
    gt = sirali_etiket(gt)
    tahmin = sirali_etiket(tahmin)
    kes, alan_g, alan_t = kesisim_matrisi(gt, tahmin)
    n_g, n_t = len(alan_g), len(alan_t)
    if n_g == 0 or n_t == 0:
        return 0, n_t, n_g, 0.0
    iou = kes / np.maximum(alan_g[:, None] + alan_t[None, :] - kes, 1)
    eslesme = iou > 0.5
    tp = int(eslesme.sum())
    return tp, n_t - tp, n_g - tp, float(iou[eslesme].sum())


def goruntu_sayilari(gt: np.ndarray, tahmin: np.ndarray) -> Sayilar:
    """Tek görüntü için bütün sayılar. gt ve tahmin örnek etiketli."""
    dk, dt = dice_sayilari(gt > 0, tahmin > 0)
    c, u = aji_sayilari(gt, tahmin)
    tp, fp, fn, iou = pq_sayilari(gt, tahmin)
    return Sayilar(dk, dt, c, u, tp, fp, fn, iou)


def ozetle(liste: list[Sayilar]) -> dict[str, float]:
    """Veri seti düzeyi (sayı toplamı) ve görüntü düzeyi (ortalama ± std) metrikler."""
    toplam = Sayilar()
    for s in liste:
        toplam = toplam + s
    sonuc = {f"{k}_veriseti": v for k, v in toplam.oranlar().items()}
    tek = [s.oranlar() for s in liste]
    for k in tek[0]:
        degerler = np.array([d[k] for d in tek])
        sonuc[f"{k}_goruntu_ort"] = float(degerler.mean())
        sonuc[f"{k}_goruntu_std"] = float(degerler.std())
    return sonuc


# --- Eski defterin ölçümü (yalnız ablation'da taklit için) -----------------------------------


def eski_aji(gt: np.ndarray, tahmin: np.ndarray) -> float:
    """Kullanıcının defterindeki AJI: açgözlü birebir eşleşme, boşsa 1/0 döner.

    GT ikili ise 8-komşulukla bağlı bileşenlere ayrılır. Standart AJI değildir.
    """
    if len(np.unique(gt)) <= 2:
        gt, _ = ndi.label(gt.astype(bool), structure=np.ones((3, 3)))
    gt = sirali_etiket(gt)
    tahmin = sirali_etiket(tahmin)
    n_g, n_t = int(gt.max()), int(tahmin.max())
    if n_g == 0 and n_t == 0:
        return 1.0
    if n_g == 0 or n_t == 0:
        return 0.0
    kes, alan_g, alan_t = kesisim_matrisi(gt, tahmin)
    birlesim = alan_g[:, None] + alan_t[None, :] - kes
    iou = kes / np.maximum(birlesim, 1)
    kullanilan = np.zeros(n_t, dtype=bool)
    c = u = 0
    for i in range(n_g):
        aday = np.where(kullanilan, -1.0, iou[i])
        j = int(aday.argmax())
        if aday[j] > 0:
            c += kes[i, j]
            u += birlesim[i, j]
            kullanilan[j] = True
        else:
            u += alan_g[i]
    u += alan_t[~kullanilan].sum()
    return float(c / u) if u else 0.0


def eski_dice(gt_ikili: np.ndarray, tahmin_ikili: np.ndarray, duz: float = 1e-6) -> float:
    """Defterdeki Dice: yumuşatma terimli; boş GT ve boş tahminde 1 döner."""
    g = gt_ikili.astype(np.float64).ravel()
    t = tahmin_ikili.astype(np.float64).ravel()
    return float((2 * (g * t).sum() + duz) / (g.sum() + t.sum() + duz))
