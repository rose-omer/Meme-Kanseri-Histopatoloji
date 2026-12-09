"""Örtüşmeli yama konumları, yama etiketleri ve yama tahminlerinin birleştirilmesi."""

from __future__ import annotations

import numpy as np


def eksen_konumlari(uzunluk: int, boyut: int, bindirme: float) -> list[int]:
    """Bir eksende yama başlangıçları; son yama kenara dayanır, kenar boşta kalmaz."""
    if uzunluk <= boyut:
        return [0]
    adim = max(1, round(boyut * (1 - bindirme)))
    konumlar = list(range(0, uzunluk - boyut + 1, adim))
    if konumlar[-1] != uzunluk - boyut:
        konumlar.append(uzunluk - boyut)
    return konumlar


def yama_konumlari(
    genislik: int, yukseklik: int, boyut: int, bindirme: float
) -> list[tuple[int, int]]:
    """(x0, y0) yama sol üst köşeleri; görüntünün her pikseli en az bir yamada."""
    return [
        (x0, y0)
        for y0 in eksen_konumlari(yukseklik, boyut, bindirme)
        for x0 in eksen_konumlari(genislik, boyut, bindirme)
    ]


def yama_kutulari(
    kutular: np.ndarray, x0: int, y0: int, boyut: int, en_az_gorunurluk: float
) -> np.ndarray:
    """Görüntü kutularını yama koordinatına taşır ve kırpar.

    Kırpılmış alanın özgün alana oranı en_az_gorunurluk'tan azsa kutu atılır.
    """
    if len(kutular) == 0:
        return np.zeros((0, 4))
    k = kutular - np.array([x0, y0, x0, y0], dtype=np.float64)
    kirpik = np.clip(k, 0, boyut)
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    kirpik_alan = np.clip(kirpik[:, 2] - kirpik[:, 0], 0, None) * np.clip(
        kirpik[:, 3] - kirpik[:, 1], 0, None
    )
    tut = kirpik_alan >= en_az_gorunurluk * np.maximum(alan, 1e-9)
    return kirpik[tut]


def iou_bire_cok(kutu: np.ndarray, kutular: np.ndarray) -> np.ndarray:
    """Bir kutunun kutu dizisiyle IoU'su."""
    x1 = np.maximum(kutu[0], kutular[:, 0])
    y1 = np.maximum(kutu[1], kutular[:, 1])
    x2 = np.minimum(kutu[2], kutular[:, 2])
    y2 = np.minimum(kutu[3], kutular[:, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])
    b = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    return kesisim / np.maximum(a + b - kesisim, 1e-9)


def kutu_merkezleri(kutular: np.ndarray) -> np.ndarray:
    kutular = np.asarray(kutular).reshape(-1, 4)
    return np.stack([(kutular[:, 0] + kutular[:, 2]) / 2, (kutular[:, 1] + kutular[:, 3]) / 2], 1)


def birlestir(
    kutular: np.ndarray, skorlar: np.ndarray, iou_esik: float, yaricap: float
) -> np.ndarray:
    """Açgözlü birleştirme: skora göre sıralar; tutulan bir kutuyla IoU > iou_esik ya da
    merkez mesafesi < yaricap olan kutuyu atar. Tutulan indeksleri döndürür."""
    kutular = np.asarray(kutular, dtype=np.float64).reshape(-1, 4)
    skorlar = np.asarray(skorlar, dtype=np.float64)
    if len(kutular) == 0:
        return np.zeros(0, dtype=int)
    merkezler = kutu_merkezleri(kutular)
    sira = np.argsort(-skorlar, kind="stable")
    tutulan: list[int] = []
    for i in sira:
        if tutulan:
            t = np.asarray(tutulan)
            iou = iou_bire_cok(kutular[i], kutular[t])
            mesafe = np.linalg.norm(merkezler[t] - merkezler[i], axis=1)
            if (iou > iou_esik).any() or (mesafe < yaricap).any():
                continue
        tutulan.append(int(i))
    return np.asarray(tutulan, dtype=int)
