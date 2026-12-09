"""Boya (stain) normalizasyonu: Reinhard (LAB istatistiği) ve Macenko (boya matrisi).

Referans yalnız train görüntülerinden kestirilir; val/test görüntüleri aynı referansa taşınır.
Görüntüler BGR uint8 alınır ve döndürülür.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class Normalizator:
    ad = "ham"

    def uygula(self, img: np.ndarray) -> np.ndarray:
        return img

    def kaydet(self, yol: Path) -> None:
        yol.write_text(json.dumps({"ad": self.ad}), encoding="utf-8")


class Reinhard(Normalizator):
    ad = "reinhard"

    def __init__(self, ort: np.ndarray, std: np.ndarray):
        self.ort = np.asarray(ort, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @staticmethod
    def _istatistik(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        return lab.mean(axis=0), lab.std(axis=0)

    @classmethod
    def uydur(cls, goruntuler: list[np.ndarray]) -> Reinhard:
        ist = [cls._istatistik(g) for g in goruntuler]
        return cls(np.mean([o for o, _ in ist], 0), np.mean([s for _, s in ist], 0))

    def uygula(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        ort, std = self._istatistik(img)
        lab = (lab - ort) / np.maximum(std, 1e-6) * self.std + self.ort
        bgr = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR)
        return np.clip(bgr * 255.0, 0, 255).astype(np.uint8)

    def kaydet(self, yol: Path) -> None:
        veri = {"ad": self.ad, "ort": self.ort.tolist(), "std": self.std.tolist()}
        yol.write_text(json.dumps(veri), encoding="utf-8")


class Macenko(Normalizator):
    """Macenko ve ark. (2009). Io=240, alfa=1 yüzdelik, beta=0,15 OD eşiği."""

    ad = "macenko"
    IO, ALFA, BETA = 240.0, 1.0, 0.15

    def __init__(self, he: np.ndarray, maks_c: np.ndarray):
        self.he = np.asarray(he, dtype=np.float64)  # (3, 2) RGB OD uzayında H ve E
        self.maks_c = np.asarray(maks_c, dtype=np.float64)

    @classmethod
    def _od(cls, img: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float64)
        return -np.log((rgb + 1) / cls.IO)

    @classmethod
    def _boya_kestir(cls, od: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        doku = od[(od > cls.BETA).all(axis=1)]
        if len(doku) < 100:
            raise ValueError("Boya kestirimi için yeterli doku pikseli yok")
        _, vektorler = np.linalg.eigh(np.cov(doku.T))
        duzlem = vektorler[:, 1:3]
        aci = np.arctan2(doku @ duzlem[:, 1], doku @ duzlem[:, 0])
        a_min, a_max = np.percentile(aci, [cls.ALFA, 100 - cls.ALFA])
        v1 = duzlem @ np.array([np.cos(a_min), np.sin(a_min)])
        v2 = duzlem @ np.array([np.cos(a_max), np.sin(a_max)])
        v1, v2 = (v * np.sign(v.sum() + 1e-12) for v in (v1, v2))  # OD pozitif yön
        # Hematoksilin kırmızı kanalda daha çok soğurur: ilk sütun H.
        he = np.stack([v1, v2], 1) if v1[0] > v2[0] else np.stack([v2, v1], 1)
        c = np.linalg.lstsq(he, od.T, rcond=None)[0]
        maks_c = np.percentile(c, 99, axis=1)
        return he, maks_c

    @classmethod
    def uydur(cls, goruntuler: list[np.ndarray]) -> Macenko:
        """Referans: train görüntülerinin tek tek kestirimlerinin ortancası.

        Bütün pikselleri tek havuzda kestirmek eozin derişimini şişirdi (görüntüler arası
        boya farkı açıyı genişletiyor); ortanca daha kararlı.
        """
        kestirimler = [cls._boya_kestir(cls._od(g)) for g in goruntuler]
        he = np.median([h for h, _ in kestirimler], axis=0)
        he /= np.linalg.norm(he, axis=0, keepdims=True)
        maks_c = np.median([m for _, m in kestirimler], axis=0)
        return cls(he, maks_c)

    def uygula(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        od = self._od(img)
        try:
            he, maks_c = self._boya_kestir(od)
        except (ValueError, np.linalg.LinAlgError):
            return img
        c = np.linalg.lstsq(he, od.T, rcond=None)[0]
        c *= (self.maks_c / np.maximum(maks_c, 1e-6))[:, None]
        rgb = self.IO * np.exp(-(self.he @ c))
        rgb = np.clip(rgb.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def kaydet(self, yol: Path) -> None:
        veri = {"ad": self.ad, "he": self.he.tolist(), "maks_c": self.maks_c.tolist()}
        yol.write_text(json.dumps(veri), encoding="utf-8")


def normalizator_uydur(ad: str, train_goruntuleri: list[np.ndarray]) -> Normalizator:
    if ad == "ham":
        return Normalizator()
    if ad == "reinhard":
        return Reinhard.uydur(train_goruntuleri)
    if ad == "macenko":
        return Macenko.uydur(train_goruntuleri)
    raise ValueError(f"Bilinmeyen renk normalizasyonu: {ad}")


def normalizator_yukle(yol: Path) -> Normalizator:
    veri = json.loads(Path(yol).read_text(encoding="utf-8"))
    if veri["ad"] == "reinhard":
        return Reinhard(veri["ort"], veri["std"])
    if veri["ad"] == "macenko":
        return Macenko(veri["he"], veri["maks_c"])
    return Normalizator()
