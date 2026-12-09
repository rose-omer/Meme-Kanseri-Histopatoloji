"""Çekirdek ayar dosyasını okur ve yolları çözer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEPO_KOKU = Path(__file__).resolve().parents[3]
VARSAYILAN_AYAR = DEPO_KOKU / "configs" / "cekirdek.yaml"
VERI_KOKU_ORTAM = "NUSEC_VERI_KOKU"


@dataclass
class Ayar:
    """Ham sözlük ile çözülmüş yolları birlikte taşır."""

    ham: dict[str, Any]
    veri_koku: Path
    calisma: Path
    sonuc: Path
    gpu_kilidi: Path

    def __getitem__(self, anahtar: str) -> Any:
        return self.ham[anahtar]

    def deney(self, ad: str) -> dict[str, Any]:
        try:
            return self.ham["deneyler"][ad]
        except KeyError as e:
            raise KeyError(f"Bilinmeyen deney: {ad}") from e


def _coz(yol: str | Path) -> Path:
    yol = Path(yol)
    return yol if yol.is_absolute() else (DEPO_KOKU / yol).resolve()


def ayar_yukle(yol: str | Path | None = None) -> Ayar:
    """YAML ayarını okur; veri kökünü NUSEC_VERI_KOKU ortam değişkeni geçer."""
    yol = Path(yol) if yol else VARSAYILAN_AYAR
    ham = yaml.safe_load(yol.read_text(encoding="utf-8"))
    veri_koku = Path(os.environ.get(VERI_KOKU_ORTAM) or ham["veri_koku"])
    return Ayar(
        ham=ham,
        veri_koku=veri_koku,
        calisma=_coz(ham["calisma_dizini"]),
        sonuc=_coz(ham["sonuc_dizini"]),
        gpu_kilidi=_coz(ham["gpu_kilidi"]),
    )
