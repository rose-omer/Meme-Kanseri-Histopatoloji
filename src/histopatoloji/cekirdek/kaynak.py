"""GPU kilidi ile VRAM ve RAM kapıları (ortak makinede güvenli eğitim)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil


class KaynakYetersiz(RuntimeError):  # noqa: N818
    """Bellek kapısı geçilemedi."""


def bos_ram_gb() -> float:
    """Boş commit GB; Win32 FreeVirtualMemory ile aynı (GlobalMemoryStatusEx.ullAvailPageFile)."""
    if sys.platform == "win32":

        class _Durum(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (ad, ctypes.c_ulonglong)
                for ad in (
                    "ullTotalPhys",
                    "ullAvailPhys",
                    "ullTotalPageFile",
                    "ullAvailPageFile",
                    "ullTotalVirtual",
                    "ullAvailVirtual",
                    "ullAvailExtendedVirtual",
                )
            ]

        d = _Durum()
        d.dwLength = ctypes.sizeof(_Durum)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(d))
        return d.ullAvailPageFile / 1024**3
    return psutil.virtual_memory().available / 1024**3


def bos_vram_gb() -> float:
    cikti = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()[0]
    kullanilan, toplam = (float(v) for v in cikti.split(","))
    return (toplam - kullanilan) / 1024


def kapi_denetle(kapi: dict) -> dict[str, float]:
    ram = bos_ram_gb()
    vram = bos_vram_gb()
    if ram < kapi["bos_ram_gb_baslangic"]:
        raise KaynakYetersiz(f"Boş RAM {ram:.1f} GB < {kapi['bos_ram_gb_baslangic']} GB")
    if vram < kapi["bos_vram_gb"]:
        raise KaynakYetersiz(f"Boş VRAM {vram:.1f} GB < {kapi['bos_vram_gb']} GB")
    return {"bos_ram_gb": round(ram, 1), "bos_vram_gb": round(vram, 1)}


@contextmanager
def gpu_kilidi(yol: Path, bekleme_sn: int = 60) -> Iterator[None]:
    """mkdir ile atomik kilit. Doluysa bekleme_sn aralıkla dener; çıkışta her durumda bırakır."""
    while True:
        try:
            yol.mkdir()
            break
        except FileExistsError:
            print(f"GPU kilidi dolu ({yol}); {bekleme_sn} sn sonra yeniden denenecek.", flush=True)
            time.sleep(bekleme_sn)
    try:
        yield
    finally:
        yol.rmdir()
