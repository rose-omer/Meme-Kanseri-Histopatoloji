"""Yama konumları, yama etiketleri, birleştirme ve tek seferlik test koruması."""

import json
from pathlib import Path

import numpy as np
import pytest

from histopatoloji.mitoz.yama import (
    birlestir,
    eksen_konumlari,
    yama_konumlari,
    yama_kutulari,
)


def test_eksen_konumlari_kapsar():
    assert eksen_konumlari(1024, 640, 0.25) == [0, 384]
    assert eksen_konumlari(640, 640, 0.25) == [0]
    assert eksen_konumlari(500, 640, 0.25) == [0]
    k = eksen_konumlari(2000, 640, 0.25)
    assert k[0] == 0 and k[-1] == 2000 - 640
    assert all(b - a <= 480 for a, b in zip(k, k[1:], strict=False))


def test_yama_konumlari_her_pikseli_kapsar():
    kapsama = np.zeros((1024, 1024), dtype=int)
    for x0, y0 in yama_konumlari(1024, 1024, 640, 0.25):
        kapsama[y0 : y0 + 640, x0 : x0 + 640] += 1
    assert kapsama.min() >= 1


def test_yama_kutulari_kaydirma_ve_gorunurluk():
    kutular = np.array([[400, 400, 440, 440], [630, 100, 670, 140], [10, 10, 50, 50]], dtype=float)
    k = yama_kutulari(kutular, 384, 0, 640, 0.5)
    # İlk kutu yamada tam; ikincisi tam; üçüncüsü yama dışında.
    np.testing.assert_allclose(k, [[16, 400, 56, 440], [246, 100, 286, 140]])
    # Yarıdan azı görünen kutu atılır.
    kenar = np.array([[620, 0, 660, 40]], dtype=float)
    assert len(yama_kutulari(kenar, 0, 0, 640, 0.6)) == 0
    assert len(yama_kutulari(kenar, 0, 0, 640, 0.5)) == 1


def test_birlestir_yinelenen_tespitleri_atar():
    kutular = np.array(
        [
            [100, 100, 140, 140],  # A, 0.9
            [102, 101, 141, 139],  # A'nın komşu yamadan kopyası
            [130, 100, 150, 140],  # A'nın kırpık kopyası: IoU düşük, merkez yakın
            [500, 500, 540, 540],  # B
        ],
        dtype=float,
    )
    skorlar = np.array([0.9, 0.8, 0.7, 0.6])
    tut = birlestir(kutular, skorlar, iou_esik=0.3, yaricap=25)
    assert tut.tolist() == [0, 3]
    assert birlestir(np.zeros((0, 4)), np.zeros(0), 0.3, 25).size == 0


def test_final_ikinci_kosuyu_reddeder(tmp_path: Path, monkeypatch):
    from histopatoloji.mitoz import degerlendir
    from histopatoloji.mitoz.ayar import Ayar

    ayar = Ayar(ham={}, veri_koku=tmp_path, calisma=tmp_path / "c", sonuc=tmp_path / "s")
    dizin = tmp_path / "s" / "deneyler" / "yama_ham_s42"
    dizin.mkdir(parents=True)
    (dizin / "test.json").write_text(json.dumps({"f1": 0.5}), encoding="utf-8")
    with pytest.raises(degerlendir.TestTekrarHatasi):
        degerlendir.final(ayar, "yama_ham", 42)
