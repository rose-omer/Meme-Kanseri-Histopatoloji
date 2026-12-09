"""Merkez mesafeli birebir eşleşme (Macar algoritması), P/R/F1, eşik seçimi ve bootstrap GA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

_YASAK = 1e9


@dataclass
class Eslesme:
    tp: int
    fp: int
    fn: int
    tahmin_tp: np.ndarray  # her tahmin için TP mi (bool)
    gt_bulundu: np.ndarray  # her GT için eşleşti mi (bool)


def eslestir(tahmin: np.ndarray, gt: np.ndarray, yaricap: float) -> Eslesme:
    """Tahmin ve GT merkezlerini birebir eşler; mesafe <= yaricap olan çiftler TP.

    Macar algoritması yarıçap dışı çiftlere büyük maliyet verir; böylece önce eşleşme
    sayısı, sonra toplam mesafe en iyilenir. Bir GT en çok bir tahminle eşleşir.
    """
    tahmin = np.asarray(tahmin, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    tahmin_tp = np.zeros(len(tahmin), dtype=bool)
    gt_bulundu = np.zeros(len(gt), dtype=bool)
    if len(tahmin) and len(gt):
        d = cdist(tahmin, gt)
        maliyet = np.where(d <= yaricap, d, _YASAK)
        satir, sutun = linear_sum_assignment(maliyet)
        gecerli = d[satir, sutun] <= yaricap
        tahmin_tp[satir[gecerli]] = True
        gt_bulundu[sutun[gecerli]] = True
    tp = int(tahmin_tp.sum())
    return Eslesme(tp, len(tahmin) - tp, len(gt) - tp, tahmin_tp, gt_bulundu)


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    """Mikro kesinlik, duyarlılık, F1. Payda sıfırsa 0."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def sayimlar(
    tahminler: list[tuple[np.ndarray, np.ndarray]],
    gtler: list[np.ndarray],
    esik: float,
    yaricap: float,
) -> np.ndarray:
    """Görüntü başına [tp, fp, fn]. tahminler: (merkezler, skorlar) listesi."""
    satirlar = []
    for (merkez, skor), gt in zip(tahminler, gtler, strict=True):
        secili = np.asarray(skor) >= esik
        e = eslestir(np.asarray(merkez).reshape(-1, 2)[secili], gt, yaricap)
        satirlar.append((e.tp, e.fp, e.fn))
    return np.asarray(satirlar, dtype=np.int64).reshape(-1, 3)


def esik_tara(
    tahminler: list[tuple[np.ndarray, np.ndarray]],
    gtler: list[np.ndarray],
    esikler: np.ndarray,
    yaricap: float,
) -> list[dict]:
    """Her eşik için toplam TP/FP/FN ve P/R/F1."""
    tablo = []
    for esik in esikler:
        tp, fp, fn = sayimlar(tahminler, gtler, float(esik), yaricap).sum(axis=0)
        p, r, f1 = prf(tp, fp, fn)
        tablo.append(
            {"esik": round(float(esik), 4), "tp": int(tp), "fp": int(fp), "fn": int(fn)}
            | {"p": p, "r": r, "f1": f1}
        )
    return tablo


def en_iyi_esik(tablo: list[dict]) -> dict:
    """F1'i en yüksek satır; eşitlikte en düşük eşik (daha yüksek duyarlılık)."""
    return max(tablo, key=lambda s: (round(s["f1"], 12), -s["esik"]))


def esik_izgarasi(baslangic: float, bitis: float, adim: float) -> np.ndarray:
    return np.round(np.arange(baslangic, bitis + adim / 2, adim), 4)


def bootstrap_f1_ga(
    sayim_kumeleri: list[np.ndarray], n: int, tohum: int, alfa: float = 0.05
) -> tuple[float, float]:
    """Görüntüler yeniden örneklenir; her örnekte tohum başına F1 hesaplanıp ortalanır.

    sayim_kumeleri: tohum başına (görüntü_sayısı, 3) [tp, fp, fn] dizileri; aynı görüntü sırası.
    """
    rng = np.random.default_rng(tohum)
    n_goruntu = len(sayim_kumeleri[0])
    degerler = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, n_goruntu, n_goruntu)
        degerler[i] = np.mean([prf(*s[idx].sum(axis=0))[2] for s in sayim_kumeleri])
    alt, ust = np.quantile(degerler, [alfa / 2, 1 - alfa / 2])
    return float(alt), float(ust)
