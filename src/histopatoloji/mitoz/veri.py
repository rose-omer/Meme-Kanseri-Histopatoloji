"""MiDeSeC verisini okur: kontur CSV'leri, kutular, merkezler, ayrım ve sızıntı denetimi."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


class SizintiHatasi(AssertionError):  # noqa: N818
    """Ayrımlar arasında ortak görüntü bulununca atılır."""


def kontur_oku(csv_yolu: str | Path) -> list[np.ndarray]:
    """Başlıksız kontur CSV'sini okur; her satır bir mitoz: x,y,x,y,...

    Satır sonlarındaki boş alanlar (",,,") atlanır. pandas varsayılan başlıkla okursa
    ilk satırı (ilk mitozu) başlık sanar; bu yüzden düz metin okunur.
    """
    konturlar = []
    for no, satir in enumerate(Path(csv_yolu).read_text(encoding="utf-8").splitlines(), 1):
        parcalar = [p for p in satir.split(",") if p.strip()]
        if not parcalar:
            continue
        if len(parcalar) % 2:
            raise ValueError(f"{csv_yolu}:{no}: tek sayıda koordinat ({len(parcalar)})")
        konturlar.append(np.asarray(parcalar, dtype=np.float64).reshape(-1, 2))
    return konturlar


def kontur_merkezi(kontur: np.ndarray) -> np.ndarray:
    """Çokgen ağırlık merkezi (x, y); alan sıfırsa nokta ortalaması."""
    m = cv2.moments(kontur.astype(np.float32))
    if abs(m["m00"]) < 1e-9:
        return kontur.mean(axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def kontur_kutusu(
    kontur: np.ndarray, pad: int, en_kucuk_kenar: int, genislik: int, yukseklik: int
) -> np.ndarray:
    """Konturu [x1, y1, x2, y2] kutusuna çevirir: min/max + pad, en az kenar, görüntüye kırpma."""
    x1, y1 = kontur.min(axis=0) - pad
    x2, y2 = kontur.max(axis=0) + pad
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    yarim_w = max(x2 - x1, en_kucuk_kenar) / 2
    yarim_h = max(y2 - y1, en_kucuk_kenar) / 2
    kutu = np.array([cx - yarim_w, cy - yarim_h, cx + yarim_w, cy + yarim_h])
    kutu[[0, 2]] = np.clip(kutu[[0, 2]], 0, genislik)
    kutu[[1, 3]] = np.clip(kutu[[1, 3]], 0, yukseklik)
    return kutu


@dataclass
class Ornek:
    """Bir görüntü ve etiketleri."""

    stem: str
    goruntu_yolu: Path
    csv_yolu: Path
    kutular: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    merkezler: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @property
    def mitoz_sayisi(self) -> int:
        return len(self.merkezler)


def ornek_olustur(
    goruntu_yolu: Path, csv_yolu: Path, pad: int, en_kucuk_kenar: int, boyut: tuple[int, int]
) -> Ornek:
    """CSV'den kutu ve merkezleri hesaplar. boyut = (genişlik, yükseklik)."""
    konturlar = kontur_oku(csv_yolu)
    w, h = boyut
    kutular = np.array([kontur_kutusu(k, pad, en_kucuk_kenar, w, h) for k in konturlar])
    merkezler = np.array([kontur_merkezi(k) for k in konturlar])
    return Ornek(
        stem=csv_yolu.stem,
        goruntu_yolu=goruntu_yolu,
        csv_yolu=csv_yolu,
        kutular=kutular.reshape(-1, 4),
        merkezler=merkezler.reshape(-1, 2),
    )


def klasor_oku(klasor: Path, uzanti: str, pad: int, en_kucuk_kenar: int) -> list[Ornek]:
    """Klasördeki her CSV için bir örnek döndürür (stem başına bir görüntü)."""
    ornekler = []
    for csv_yolu in sorted(klasor.glob("*.csv")):
        goruntu_yolu = csv_yolu.with_suffix(uzanti)
        if not goruntu_yolu.exists():
            raise FileNotFoundError(f"Görüntü yok: {goruntu_yolu}")
        h, w = cv2.imread(str(goruntu_yolu), cv2.IMREAD_GRAYSCALE).shape
        ornekler.append(ornek_olustur(goruntu_yolu, csv_yolu, pad, en_kucuk_kenar, (w, h)))
    stemler = [o.stem for o in ornekler]
    if len(stemler) != len(set(stemler)):
        raise ValueError(f"{klasor}: yinelenen stem var")
    return ornekler


def train_val_ayir(
    ornekler: list[Ornek], val_sayisi: int, tohum: int
) -> tuple[list[Ornek], list[Ornek]]:
    """Resmî train'i görüntü bazlı böler (hasta kimliği yok; hasta bazlı değil)."""
    stemler = sorted(o.stem for o in ornekler)
    val_stem = set(random.Random(tohum).sample(stemler, val_sayisi))
    train = [o for o in ornekler if o.stem not in val_stem]
    val = [o for o in ornekler if o.stem in val_stem]
    return train, val


def dosya_ozeti(yol: Path) -> str:
    return hashlib.md5(Path(yol).read_bytes()).hexdigest()


def sizinti_denetle(
    train: list[Ornek], val: list[Ornek], test: list[Ornek], icerik: bool = False
) -> None:
    """Stem (ve istenirse dosya içeriği) kesişimi boş değilse SizintiHatasi atar."""
    kumeler = {"train": train, "val": val, "test": test}
    adlar = list(kumeler)
    for i, a in enumerate(adlar):
        for b in adlar[i + 1 :]:
            ortak = {o.stem for o in kumeler[a]} & {o.stem for o in kumeler[b]}
            if ortak:
                raise SizintiHatasi(f"{a} ile {b} ortak stem: {sorted(ortak)}")
            if icerik:
                ozet_a = {dosya_ozeti(o.goruntu_yolu) for o in kumeler[a]}
                ozet_b = {dosya_ozeti(o.goruntu_yolu) for o in kumeler[b]}
                if ozet_a & ozet_b:
                    raise SizintiHatasi(f"{a} ile {b} arasında aynı içerikli görüntü var")


def goruntu_oku(yol: Path) -> np.ndarray:
    """BGR uint8 görüntü."""
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(yol)
    return img
