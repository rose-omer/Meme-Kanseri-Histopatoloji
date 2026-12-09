"""Mitoz veri katmanı: başlıksız CSV, kutu dönüşümü, ayrım ve sızıntı denetimi."""

from pathlib import Path

import numpy as np
import pytest

from histopatoloji.mitoz.veri import (
    Ornek,
    SizintiHatasi,
    kontur_kutusu,
    kontur_merkezi,
    kontur_oku,
    sizinti_denetle,
    train_val_ayir,
)


def test_kontur_oku_basliksiz_ve_bos_alanli(tmp_path: Path):
    yol = tmp_path / "a.csv"
    # İlk satır veri: başlık sanılırsa ilk mitoz kaybolur. Satır sonu boş alanlar atlanır.
    yol.write_text("10,20,30,20,30,40,10,40\n100,100,110,100,110,110,,,,\n\n", encoding="utf-8")
    konturlar = kontur_oku(yol)
    assert len(konturlar) == 2
    np.testing.assert_array_equal(konturlar[0][0], [10, 20])
    assert konturlar[1].shape == (3, 2)


def test_kontur_oku_tek_koordinat_hata(tmp_path: Path):
    yol = tmp_path / "b.csv"
    yol.write_text("1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        kontur_oku(yol)


def test_kontur_kutusu_pad_ve_kirpma():
    kare = np.array([[10, 20], [50, 20], [50, 60], [10, 60]], dtype=float)
    np.testing.assert_allclose(kontur_kutusu(kare, 4, 8, 1024, 1024), [6, 16, 54, 64])
    # Kenarda kırpılır.
    kenar = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=float)
    np.testing.assert_allclose(kontur_kutusu(kenar, 4, 8, 1024, 1024), [0, 0, 24, 24])


def test_kontur_kutusu_en_kucuk_kenar():
    kucuk = np.array([[100, 100], [104, 100], [104, 102], [100, 102]], dtype=float)
    kutu = kontur_kutusu(kucuk, 0, 24, 1024, 1024)
    np.testing.assert_allclose(kutu[2] - kutu[0], 24)
    np.testing.assert_allclose(kutu[3] - kutu[1], 24)
    np.testing.assert_allclose((kutu[0] + kutu[2]) / 2, 102)


def test_kontur_merkezi_kare():
    kare = np.array([[10, 20], [50, 20], [50, 60], [10, 60]], dtype=float)
    np.testing.assert_allclose(kontur_merkezi(kare), [30, 40])


def _ornekler(*stemler: str) -> list[Ornek]:
    return [Ornek(s, Path(f"{s}.bmp"), Path(f"{s}.csv")) for s in stemler]


def test_train_val_ayir_tekrarlanabilir_ve_ayrik():
    hepsi = _ornekler(*[f"P0_{i:02d}" for i in range(35)])
    t1, v1 = train_val_ayir(hepsi, 7, 42)
    t2, v2 = train_val_ayir(list(reversed(hepsi)), 7, 42)
    assert {o.stem for o in v1} == {o.stem for o in v2}
    assert len(t1) == 28 and len(v1) == 7
    assert not {o.stem for o in t1} & {o.stem for o in v1}


def test_sizinti_denetle():
    sizinti_denetle(_ornekler("a", "b"), _ornekler("c"), _ornekler("d"))
    with pytest.raises(SizintiHatasi):
        sizinti_denetle(_ornekler("a", "b"), _ornekler("b"), _ornekler("d"))
    with pytest.raises(SizintiHatasi):
        sizinti_denetle(_ornekler("a"), _ornekler("c"), _ornekler("a"))
