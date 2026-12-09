"""Bulanık mantık yeniden puanlama (0. derece Sugeno).

Girdiler: YOLO güveni, kutu alanı, kutu içi ortalama gri düzey (koyuluk).
Alan ve koyuluk "tipik" üyeliği train GT kutularının yüzdeliklerinden kurulur (yalnız train).
Karışım ağırlığı w ve eşik val'de seçilir: skor = (1 - w) * güven + w * bulanık.
w = 0 seçilirse bulanık katman katkı vermez.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import skfuzzy as fuzz

YUZDELIKLER = (5, 25, 75, 95)


def kutu_ozellikleri(gri: np.ndarray, kutular: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kutu alanı (px²) ve kutu içi ortalama gri düzey."""
    kutular = np.asarray(kutular).reshape(-1, 4)
    alan = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    h, w = gri.shape
    koyuluk = np.empty(len(kutular))
    for i, (x1, y1, x2, y2) in enumerate(kutular):
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(w, max(x1 + 1, x2))), int(min(h, max(y1 + 1, y2)))
        koyuluk[i] = gri[y1:y2, x1:x2].mean()
    return alan, koyuluk


@dataclass
class BulanikPuanlayici:
    alan_yuzdelik: list[float]
    koyuluk_yuzdelik: list[float]

    @classmethod
    def uydur(cls, alanlar: np.ndarray, koyuluklar: np.ndarray) -> BulanikPuanlayici:
        return cls(
            np.percentile(alanlar, YUZDELIKLER).tolist(),
            np.percentile(koyuluklar, YUZDELIKLER).tolist(),
        )

    @staticmethod
    def _tipik(x: np.ndarray, p: list[float]) -> np.ndarray:
        """p5..p25 artan, p25..p75 tam, p75..p95 azalan yamuk."""
        a, b, c, d = p
        a, b = min(a, b - 1e-6), b
        c, d = c, max(d, c + 1e-6)
        return fuzz.trapmf(np.asarray(x, dtype=np.float64), [a, b, c, d])

    def puanla(self, guven: np.ndarray, alan: np.ndarray, koyuluk: np.ndarray) -> np.ndarray:
        guven = np.clip(np.asarray(guven, dtype=np.float64), 0, 1)
        if len(guven) == 0:
            return guven
        dusuk = fuzz.trapmf(guven, [0, 0, 0.2, 0.4])
        orta = fuzz.trimf(guven, [0.2, 0.5, 0.8])
        yuksek = fuzz.trapmf(guven, [0.6, 0.8, 1, 1])
        tipik = np.minimum(
            self._tipik(alan, self.alan_yuzdelik), self._tipik(koyuluk, self.koyuluk_yuzdelik)
        )
        atipik = 1 - tipik
        # (kural ateşleme gücü, çıktı düzeyi)
        kurallar = [
            (yuksek, 1.0),
            (np.minimum(orta, tipik), 0.8),
            (np.minimum(orta, atipik), 0.3),
            (np.minimum(dusuk, tipik), 0.4),
            (np.minimum(dusuk, atipik), 0.0),
        ]
        guc = np.stack([g for g, _ in kurallar])
        cikti = np.array([c for _, c in kurallar])[:, None]
        return (guc * cikti).sum(0) / np.maximum(guc.sum(0), 1e-9)

    def kaydet(self, yol: Path) -> None:
        yol.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def yukle(cls, yol: Path) -> BulanikPuanlayici:
        return cls(**json.loads(Path(yol).read_text(encoding="utf-8")))


def karistir(guven: np.ndarray, bulanik: np.ndarray, w: float) -> np.ndarray:
    return (1 - w) * np.asarray(guven) + w * np.asarray(bulanik)


def gri(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
