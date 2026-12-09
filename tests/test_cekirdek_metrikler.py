"""AJI, PQ ve Dice: elle hesaplanmış küçük örnekler."""

import numpy as np
import pytest

from histopatoloji.cekirdek.metrikler import (
    Sayilar,
    aji_sayilari,
    eski_aji,
    goruntu_sayilari,
    ozetle,
    pq_sayilari,
)


def _iki_bitisik():
    """İki 2x2 GT örneği; tahmin ikisini tek nesne olarak birleştirir (2x5)."""
    gt = np.zeros((4, 6), dtype=np.int32)
    gt[0:2, 0:2] = 1
    gt[0:2, 3:5] = 2
    tah = np.zeros_like(gt)
    tah[0:2, 0:5] = 7  # etiket değeri önemsiz
    return gt, tah


def test_aji_birlesen_tahmin_standart_tanim():
    gt, tah = _iki_bitisik()
    # Her GT aynı tahmine eşlenir: C = 4 + 4, U = 10 + 10
    assert aji_sayilari(gt, tah) == (8, 20)


def test_aji_eslesmeyen_tahmin_birlesime_eklenir():
    gt, tah = _iki_bitisik()
    tah[3, 0:3] = 9  # 3 piksellik yanlış pozitif
    c, u = aji_sayilari(gt, tah)
    assert (c, u) == (8, 23)


def test_aji_kesisimsiz_gt_alani_eklenir():
    gt, tah = _iki_bitisik()
    gt[3, 5] = 3  # tahminle kesişmeyen 1 piksellik GT
    assert aji_sayilari(gt, tah) == (8, 21)


def test_eski_aji_acgozlu_ve_farkli():
    gt, tah = _iki_bitisik()
    # Açgözlü: ikinci GT kullanılmış tahmini alamaz -> 4 / (10 + 4)
    assert eski_aji(gt, tah) == pytest.approx(4 / 14)
    # İkili GT verilirse bağlı bileşenlere ayrılır (burada ayrık oldukları için aynı)
    assert eski_aji(gt > 0, tah) == pytest.approx(4 / 14)


def test_pq_kaydirilmis_kare():
    gt = np.zeros((8, 8), dtype=np.int32)
    gt[0:4, 0:4] = 1
    tah = np.zeros_like(gt)
    tah[0:4, 1:5] = 1  # kesişim 12, birleşim 20, IoU 0.6
    tp, fp, fn, iou = pq_sayilari(gt, tah)
    assert (tp, fp, fn) == (1, 0, 0)
    assert iou == pytest.approx(0.6)
    o = goruntu_sayilari(gt, tah).oranlar()
    assert o["pq"] == pytest.approx(0.6)
    assert o["dq"] == pytest.approx(1.0)
    assert o["aji"] == pytest.approx(0.6)
    assert o["dice"] == pytest.approx(24 / 32)


def test_pq_iou_yarim_esik_disi():
    gt, tah = _iki_bitisik()  # IoU 0.4 < 0.5
    assert pq_sayilari(gt, tah) == (0, 1, 2, 0.0)
    assert goruntu_sayilari(gt, tah).oranlar()["pq"] == 0.0


def test_mukemmel_tahmin():
    gt, _ = _iki_bitisik()
    o = goruntu_sayilari(gt, gt * 5).oranlar()
    assert o == pytest.approx({"dice": 1.0, "aji": 1.0, "pq": 1.0, "dq": 1.0, "sq": 1.0})


def test_bos_tahmin():
    gt, _ = _iki_bitisik()
    o = goruntu_sayilari(gt, np.zeros_like(gt)).oranlar()
    assert o["aji"] == 0.0 and o["pq"] == 0.0 and o["dice"] == 0.0


def test_ozet_veriseti_ve_goruntu_duzeyi_farkli():
    a = Sayilar(dice_kes=1, dice_top=2, aji_c=1, aji_u=2, tp=1, iou_top=0.6)  # AJI 0.5
    b = Sayilar(dice_kes=9, dice_top=20, aji_c=9, aji_u=10, tp=1, iou_top=0.8)  # AJI 0.9
    o = ozetle([a, b])
    assert o["aji_veriseti"] == pytest.approx(10 / 12)
    assert o["aji_goruntu_ort"] == pytest.approx(0.7)
