"""Olasılık haritalarından örnek etiketine: bağlı bileşen ve watershed."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.morphology import disk, remove_small_objects
from skimage.segmentation import watershed

from histopatoloji.cekirdek.metrikler import sirali_etiket

KOMSU4 = ndi.generate_binary_structure(2, 1)


def kucukleri_at(etiket: np.ndarray, min_alan: int) -> np.ndarray:
    """min_alan pikselden küçük örnekleri siler; etiketleri 1..N yapar."""
    if min_alan > 0 and etiket.max() > 0:
        alan = np.bincount(etiket.ravel())
        kucuk = alan < min_alan
        kucuk[0] = False
        etiket = np.where(kucuk[etiket], 0, etiket)
    return sirali_etiket(etiket)


def bilesen(p_onplan: np.ndarray, t_onplan: float = 0.5, min_alan: int = 0) -> np.ndarray:
    """Taban: ikili ön planın 4-komşu bağlı bileşenleri (bitişik çekirdekler birleşir)."""
    etiket, _ = ndi.label(p_onplan > t_onplan, structure=KOMSU4)
    return kucukleri_at(etiket, min_alan)


def watershed_ayir(
    p_onplan: np.ndarray,
    p_sinir: np.ndarray,
    p_mesafe: np.ndarray,
    t_onplan: float = 0.5,
    isaretci: str = "mesafe",
    t_isaretci: float = 0.5,
    min_alan: int = 0,
) -> np.ndarray:
    """İşaretçili watershed.

    isaretci="mesafe": işaretçi = mesafe > t, yükselti = 1 - mesafe.
    isaretci="onplan_sinir": işaretçi = (ön plan - sınır) > t, yükselti = sınır olasılığı.
    İşaretçisi olmayan ön plan bileşenleri kendi etiketini alır (kaybolmaz).
    """
    maske = p_onplan > t_onplan
    if isaretci == "mesafe":
        tohum = p_mesafe > t_isaretci
        yukselti = 1.0 - p_mesafe
    elif isaretci == "onplan_sinir":
        tohum = (p_onplan - p_sinir) > t_isaretci
        yukselti = p_sinir
    else:
        raise ValueError(f"Bilinmeyen işaretçi: {isaretci}")
    isaret, _ = ndi.label(tohum & maske, structure=KOMSU4)
    etiket = watershed(yukselti, isaret, mask=maske)
    # Tohumsuz kalan ön plan parçaları
    kalan, n_kalan = ndi.label(maske & (etiket == 0), structure=KOMSU4)
    if n_kalan:
        etiket = np.where(kalan > 0, kalan + etiket.max(), etiket)
    return kucukleri_at(etiket.astype(np.int32), min_alan)


def eski_watershed(
    ikili: np.ndarray, kucuk_nesne: int = 40, erozyon: int = 2, tepe_mesafe: int = 5
) -> np.ndarray:
    """Kullanıcının defterindeki son işlem (yalnız ablation için): erozyon + mesafe tepeleri."""
    ikili = ikili.astype(bool)
    if not ikili.any():
        return np.zeros(ikili.shape, dtype=np.int32)
    temiz = remove_small_objects(ikili, max_size=kucuk_nesne - 1)
    asinmis = ndi.binary_erosion(temiz, structure=disk(erozyon))
    uzaklik = ndi.distance_transform_edt(asinmis)
    tepeler = peak_local_max(uzaklik, min_distance=tepe_mesafe, labels=temiz.astype(np.int32))
    isaret = np.zeros(ikili.shape, dtype=np.int32)
    if len(tepeler):
        isaret[tepeler[:, 0], tepeler[:, 1]] = np.arange(1, len(tepeler) + 1)
    return watershed(-uzaklik, isaret, mask=temiz).astype(np.int32)


def sonisle(olasilik: np.ndarray, yontem: str, parametre: dict) -> np.ndarray:
    """olasilik: (C, H, W). yontem: 'watershed' (C=3) ya da 'bilesen'."""
    if yontem == "watershed":
        return watershed_ayir(olasilik[0], olasilik[1], olasilik[2], **parametre)
    if yontem == "bilesen":
        return bilesen(olasilik[0], **parametre)
    raise ValueError(f"Bilinmeyen son işlem: {yontem}")
