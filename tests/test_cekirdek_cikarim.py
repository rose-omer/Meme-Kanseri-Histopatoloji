"""Kayan pencere / birleştirme ve son işlem (GPU gerekmez)."""

import numpy as np
import pytest

from histopatoloji.cekirdek.cikarim import kayan_pencere, konumlar
from histopatoloji.cekirdek.sonislem import bilesen, eski_watershed, watershed_ayir


@pytest.mark.parametrize(
    ("uzunluk", "pencere", "adim"), [(1024, 512, 256), (100, 32, 24), (64, 64, 32)]
)
def test_konumlar_kenari_orter(uzunluk, pencere, adim):
    k = konumlar(uzunluk, pencere, adim)
    assert k[0] == 0 and k[-1] == uzunluk - pencere
    assert all(b - a <= pencere for a, b in zip(k, k[1:], strict=False))


@pytest.mark.parametrize(("boyut", "pencere", "adim"), [(64, 32, 16), (70, 32, 20), (64, 32, 32)])
def test_kayan_pencere_kimlikte_ayni_goruntu(boyut, pencere, adim):
    rng = np.random.default_rng(0)
    x = rng.random((2, boyut, boyut)).astype(np.float32)
    cagri = []

    def fn(yamalar):
        cagri.append(len(yamalar))
        return yamalar  # kimlik "modeli"

    y = kayan_pencere(x, fn, pencere, adim, batch=3)
    assert y.shape == x.shape
    np.testing.assert_allclose(y, x, rtol=1e-5, atol=1e-6)
    # Boş yama atılmaz: bütün konumlar tahmin edilir
    assert sum(cagri) == len(konumlar(boyut, pencere, adim)) ** 2


def test_kayan_pencere_yama_bagimsiz_birlestirme():
    """Örtüşmesiz pencerede her piksel tek yamanın çıktısını alır."""
    x = np.zeros((1, 64, 64), np.float32)

    def fn(yamalar):
        return np.ones_like(yamalar) * np.arange(len(yamalar))[:, None, None, None]

    y = kayan_pencere(x, fn, 32, 32, batch=4)
    assert set(np.unique(np.round(y, 4))) == {0.0, 1.0, 2.0, 3.0}
    np.testing.assert_allclose(y[0, :32, 32:], 1.0, rtol=1e-5)


def _bitisik_olasilik():
    """İki bitişik çekirdek: ön plan tek parça, mesafe iki tepe, sınır ortada."""
    onplan = np.zeros((20, 30), np.float32)
    onplan[5:15, 3:27] = 1
    mesafe = np.zeros_like(onplan)
    mesafe[8:12, 7:12] = 0.9
    mesafe[8:12, 18:23] = 0.9
    mesafe[(onplan > 0) & (mesafe == 0)] = 0.2
    sinir = np.zeros_like(onplan)
    sinir[5:15, 14:16] = 0.9
    return onplan, sinir, mesafe


def test_watershed_bitisikleri_ayirir_bilesen_birlestirir():
    onplan, sinir, mesafe = _bitisik_olasilik()
    assert bilesen(onplan).max() == 1
    ws = watershed_ayir(onplan, sinir, mesafe, isaretci="mesafe", t_isaretci=0.5)
    assert ws.max() == 2
    ws2 = watershed_ayir(onplan, sinir, mesafe, isaretci="onplan_sinir", t_isaretci=0.5)
    assert ws2.max() == 2
    # Ön plan pikseli kaybolmaz
    assert ((ws > 0) == (onplan > 0.5)).all()


def test_tohumsuz_bilesen_kaybolmaz_ve_min_alan():
    onplan, sinir, mesafe = _bitisik_olasilik()
    onplan[17:19, 0:2] = 1  # mesafe tohumu olmayan 4 piksellik parça
    ws = watershed_ayir(onplan, sinir, mesafe, t_isaretci=0.5)
    assert ws.max() == 3
    assert watershed_ayir(onplan, sinir, mesafe, t_isaretci=0.5, min_alan=10).max() == 2


def test_eski_watershed_bos_ve_dolu():
    assert eski_watershed(np.zeros((10, 10))).max() == 0
    ikili = np.zeros((40, 40), bool)
    ikili[5:20, 5:20] = True
    assert eski_watershed(ikili).max() >= 1
