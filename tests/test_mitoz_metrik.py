"""Merkez mesafeli eşleşme, P/R/F1, eşik seçimi, bootstrap ve bulanık puanlama."""

import numpy as np
import pytest

from histopatoloji.mitoz.bulanik import BulanikPuanlayici, karistir
from histopatoloji.mitoz.metrik import (
    bootstrap_f1_ga,
    en_iyi_esik,
    esik_izgarasi,
    esik_tara,
    eslestir,
    prf,
)


def test_eslestir_bilinen_ornek():
    gt = np.array([[100, 100], [200, 200], [300, 300]])
    tahmin = np.array([[105, 100], [110, 100], [400, 400], [290, 300]])
    e = eslestir(tahmin, gt, yaricap=30)
    # (105,100) ve (290,300) eşleşir; (110,100) aynı GT'ye ikinci kez sayılmaz.
    assert (e.tp, e.fp, e.fn) == (2, 2, 1)
    assert e.tahmin_tp.tolist() == [True, False, False, True]
    assert e.gt_bulundu.tolist() == [True, False, True]


def test_eslestir_macar_acgozluden_iyi():
    # Açgözlü eşleşme A1'i G1'e verirse G2 boşta kalır; Macar ikisini de eşler.
    gt = np.array([[0, 0], [20, 0]])
    tahmin = np.array([[10, 0], [-15, 0]])
    e = eslestir(tahmin, gt, yaricap=16)
    assert e.tp == 2


def test_eslestir_yaricap_siniri_ve_bos():
    assert eslestir(np.array([[0, 0]]), np.array([[30, 0]]), 30).tp == 1
    assert eslestir(np.array([[0, 0]]), np.array([[30.01, 0]]), 30).tp == 0
    e = eslestir(np.zeros((0, 2)), np.array([[1, 1]]), 30)
    assert (e.tp, e.fp, e.fn) == (0, 0, 1)
    e = eslestir(np.array([[1, 1]]), np.zeros((0, 2)), 30)
    assert (e.tp, e.fp, e.fn) == (0, 1, 0)


def test_prf():
    assert prf(2, 2, 1) == pytest.approx((0.5, 2 / 3, 4 / 7))
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_esik_tara_ve_secim():
    gt = [np.array([[50, 50]]), np.array([[10, 10], [80, 80]])]
    tahminler = [
        (np.array([[50, 52], [200, 200]]), np.array([0.9, 0.3])),
        (np.array([[11, 10], [80, 79]]), np.array([0.8, 0.2])),
    ]
    tablo = esik_tara(tahminler, gt, esik_izgarasi(0.1, 0.9, 0.1), 30)
    en_iyi = en_iyi_esik(tablo)
    # 0.1-0.2: TP3 FP1 (F1 6/7); 0.3: TP2 FP1 FN1; 0.4-0.8: TP2 FN1 (F1 0.8). Eşitlikte en düşük.
    assert en_iyi["esik"] == pytest.approx(0.1)
    assert en_iyi["f1"] == pytest.approx(6 / 7)


def test_bootstrap_ga_sinirli():
    rng = np.random.default_rng(0)
    sayim = np.column_stack(
        [rng.integers(0, 5, 15), rng.integers(0, 3, 15), rng.integers(0, 3, 15)]
    )
    alt, ust = bootstrap_f1_ga([sayim, sayim], n=200, tohum=0)
    f1 = prf(*sayim.sum(axis=0))[2]
    assert 0 <= alt <= f1 <= ust <= 1


def test_bulanik_puanlama_monoton_ve_karisim():
    p = BulanikPuanlayici([100, 200, 400, 800], [60, 80, 120, 150])
    guven = np.array([0.1, 0.5, 0.95])
    tipik = p.puanla(guven, np.array([300, 300, 300]), np.array([100, 100, 100]))
    atipik = p.puanla(guven, np.array([5000, 5000, 5000]), np.array([250, 250, 250]))
    assert np.all(np.diff(tipik) > 0)
    assert np.all(tipik >= atipik)
    np.testing.assert_allclose(karistir(guven, tipik, 0.0), guven)
