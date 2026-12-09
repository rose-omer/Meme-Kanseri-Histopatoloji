"""Maske okuma, eşleme, görüntü bazlı ayrım, sızıntı denetimi ve hedefler."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from histopatoloji.cekirdek.ayar import ayar_yukle
from histopatoloji.cekirdek.veri import (
    SizintiHatasi,
    ayrim_denetle,
    ciftleri_listele,
    hedefler,
    maske_oku,
    resmi_ayrim,
    sizinti_denetle,
)


def _yaz(klasor: Path, ad: str, rgb: np.ndarray, maske: np.ndarray, maske_klasor: Path):
    klasor.mkdir(parents=True, exist_ok=True)
    maske_klasor.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(klasor / ad)
    Image.fromarray(maske.astype(np.float32), mode="F").save(maske_klasor / ad)


def _sahte_veri(kok: Path, n_train=10, n_test=3) -> Path:
    rng = np.random.default_rng(0)
    for i in range(n_train):
        m = np.zeros((16, 16), np.float32)
        m[2:6, 2:6] = 1
        m[8:12, 8:12] = 2
        rgb = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
        _yaz(kok / "tr", f"{i:02d}.tif.tif", rgb, m, kok / "trm")
    for i in range(n_test):
        rgb = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
        _yaz(kok / "te", f"image_{i:02d}.tif.tif", rgb, np.zeros((16, 16)), kok / "tem")
    return kok


def _ayar(tmp_path: Path, kok: Path):
    ham = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "cekirdek.yaml").read_text(encoding="utf-8")
    )
    ham["veri_koku"] = str(kok)
    ham["klasorler"] = {
        "train_goruntu": "tr",
        "train_maske": "trm",
        "test_goruntu": "te",
        "test_maske": "tem",
    }
    ham["ayrim"] = {"val_sayisi": 3, "tohum": 42}
    yol = tmp_path / "ayar.yaml"
    yol.write_text(yaml.safe_dump(ham, allow_unicode=True), encoding="utf-8")
    return yol


def test_maske_oku_float_tif_tamsayi_ornek(tmp_path):
    m = np.zeros((8, 8), np.float32)
    m[1:3, 1:3] = 5
    Image.fromarray(m, mode="F").save(tmp_path / "m.tif")
    okunan = maske_oku(tmp_path / "m.tif")
    assert okunan.dtype == np.int32
    assert set(np.unique(okunan)) == {0, 5}


def test_maske_oku_tamsayi_olmayani_reddeder(tmp_path):
    Image.fromarray(np.full((4, 4), 0.5, np.float32), mode="F").save(tmp_path / "m.tif")
    with pytest.raises(ValueError):
        maske_oku(tmp_path / "m.tif")


def test_eslesmeyen_dosya_hata(tmp_path):
    kok = _sahte_veri(tmp_path / "v", n_train=2, n_test=1)
    (kok / "trm" / "01.tif.tif").unlink()
    with pytest.raises(ValueError):
        ciftleri_listele(kok / "tr", kok / "trm", "train")


def test_resmi_ayrim_goruntu_bazli_ve_tekrarlanabilir(tmp_path, monkeypatch):
    kok = _sahte_veri(tmp_path / "v")
    monkeypatch.delenv("NUSEC_VERI_KOKU", raising=False)
    ayar = ayar_yukle(_ayar(tmp_path, kok))
    a1, a2 = resmi_ayrim(ayar), resmi_ayrim(ayar)
    assert len(a1.train) == 7 and len(a1.val) == 3 and len(a1.test) == 3
    assert [o.ad for o in a1.val] == [o.ad for o in a2.val]
    assert not {o.ad for o in a1.train} & {o.ad for o in a1.val}
    ayrim_denetle(a1, piksel=True)  # hata vermemeli


def test_ortam_degiskeni_veri_kokunu_gecer(tmp_path, monkeypatch):
    kok = _sahte_veri(tmp_path / "v")
    yol = _ayar(tmp_path, Path("C:/olmayan/yol"))
    monkeypatch.setenv("NUSEC_VERI_KOKU", str(kok))
    assert ayar_yukle(yol).veri_koku == kok


def test_sizinti_ad_kesisimi():
    with pytest.raises(SizintiHatasi):
        sizinti_denetle({"train": ["01", "02"], "val": ["02"]})


def test_sizinti_piksel_kesisimi(tmp_path, monkeypatch):
    kok = _sahte_veri(tmp_path / "v")
    monkeypatch.delenv("NUSEC_VERI_KOKU", raising=False)
    ayrim = resmi_ayrim(ayar_yukle(_ayar(tmp_path, kok)))
    # Bir test görüntüsünü train görüntüsünün kopyası yap
    Image.open(ayrim.train[0].goruntu).save(ayrim.test[0].goruntu)
    with pytest.raises(SizintiHatasi):
        ayrim_denetle(ayrim, piksel=True)


def test_hedefler_sinir_ve_mesafe():
    e = np.zeros((12, 12), np.int32)
    e[1:7, 1:7] = 1
    e[1:7, 7:11] = 2  # bitişik iki örnek
    h = hedefler(e, kalinlik=1)
    onplan, sinir, mesafe = h
    assert onplan.sum() == (e > 0).sum()
    assert np.all(sinir <= onplan)
    # İki örneğin değdiği sütunlar sınır olmalı
    assert sinir[3, 6] == 1 and sinir[3, 7] == 1
    assert mesafe.min() >= 0 and mesafe.max() == pytest.approx(1.0)
    assert mesafe[e == 1].max() == pytest.approx(1.0) and mesafe[e == 2].max() == pytest.approx(1.0)
    assert np.all(mesafe[e == 0] == 0)
