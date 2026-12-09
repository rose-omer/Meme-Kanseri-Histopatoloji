"""YOLO11 eğitimi ve tam görüntü üzerinde kayan pencere çıkarımı."""

from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from histopatoloji.mitoz.ayar import Ayar
from histopatoloji.mitoz.hazirla import veri_seti_dizini
from histopatoloji.mitoz.yama import birlestir, yama_konumlari

GPU_KILIDI_ORTAM = "HISTOPATOLOJI_GPU_KILIDI"


class KaynakHatasi(RuntimeError):  # noqa: N818
    """GPU ya da RAM kapısı geçilemezse atılır."""


def bos_commit_gb() -> float:
    """Windows'ta boş commit (FreeVirtualMemory karşılığı); başka sistemde boş RAM."""
    if sys.platform == "win32":

        class _Durum(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        d = _Durum()
        d.dwLength = ctypes.sizeof(_Durum)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(d))
        return d.ullAvailPageFile / 1024**3
    import psutil

    return psutil.virtual_memory().available / 1024**3


def kaynak_denetle(ayar: Ayar) -> None:
    import torch

    k = ayar["kaynak_kapisi"]
    if not torch.cuda.is_available():
        raise KaynakHatasi("CUDA yok")
    bos, _ = torch.cuda.mem_get_info()
    if bos / 1024**3 < k["bos_vram_gb"]:
        raise KaynakHatasi(f"Boş VRAM {bos / 1024**3:.1f} GB < {k['bos_vram_gb']} GB")
    if bos_commit_gb() < k["bos_ram_gb_baslangic"]:
        raise KaynakHatasi(f"Boş RAM {bos_commit_gb():.1f} GB < {k['bos_ram_gb_baslangic']} GB")


@contextmanager
def gpu_kilidi(bekleme_sn: int = 60):
    """HISTOPATOLOJI_GPU_KILIDI tanımlıysa klasör kilidi alır; hata olsa da bırakır."""
    yol = os.environ.get(GPU_KILIDI_ORTAM)
    if not yol:
        yield
        return
    while True:
        try:
            os.mkdir(yol)
            break
        except FileExistsError:
            print(f"GPU kilidi dolu ({yol}); {bekleme_sn} sn sonra yeniden denenecek", flush=True)
            time.sleep(bekleme_sn)
    try:
        yield
    finally:
        os.rmdir(yol)


def ultralytics_hazirla(ayar: Ayar):
    """Ultralytics ayarlarını depoya özel klasöre yönlendirir (genel ayar dosyası değişmez)."""
    ayar_dizini = ayar.calisma / "ultralytics_ayar"
    agirlik = ayar.calisma / "agirlik"
    ayar_dizini.mkdir(parents=True, exist_ok=True)
    agirlik.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ayar_dizini)
    os.environ.setdefault("YOLO_OFFLINE", "0")
    from ultralytics.utils import SETTINGS

    SETTINGS.update(
        {
            "weights_dir": str(agirlik),
            "runs_dir": str(ayar.calisma / "kosular"),
            "datasets_dir": str(ayar.calisma / "veri"),
            "sync": False,
            "clearml": False,
            "comet": False,
            "dvc": False,
            "mlflow": False,
            "raytune": False,
        }
    )
    os.chdir(agirlik)  # AMP denetiminin indirdiği küçük model buraya düşer
    from ultralytics import YOLO

    return YOLO


def kosu_adi(deney: str, tohum: int) -> str:
    return f"{deney}_s{tohum}"


def agirlik_yolu(ayar: Ayar, deney: str, tohum: int) -> Path:
    kaynak = ayar.deney(deney).get("agirlik_deneyi", deney)
    return ayar.calisma / "kosular" / kosu_adi(kaynak, tohum) / "weights" / "best.pt"


def egit(ayar: Ayar, deney: str, tohum: int) -> Path:
    """Bir deneyi bir tohumla eğitir; best.pt yolunu ve süre kaydını döndürür."""
    d = ayar.deney(deney)
    if "agirlik_deneyi" in d:
        raise ValueError(f"{deney} eğitilmez; {d['agirlik_deneyi']} ağırlığını kullanır")
    yolo_sinifi = ultralytics_hazirla(ayar)
    e = ayar["egitim"]
    tur = d["egitim_turu"]
    data = veri_seti_dizini(ayar, tur, d["renk"]) / "data.yaml"
    if not data.exists():
        raise FileNotFoundError(f"{data} yok; önce 'hazirla' çalıştır")
    model = yolo_sinifi(str(ayar.calisma / "agirlik" / e["model"]))

    def ram_denetle(egitici):
        if bos_commit_gb() < ayar["kaynak_kapisi"]["bos_ram_gb_durdur"]:
            egitici.stop = True
            print(f"Boş RAM {bos_commit_gb():.1f} GB: eğitim durduruldu", flush=True)

    model.add_callback("on_train_epoch_end", ram_denetle)
    with gpu_kilidi():
        kaynak_denetle(ayar)  # kilit alındıktan sonra: bekleme sırasında durum değişebilir
        baslangic = time.time()
        model.train(
            data=str(data),
            epochs=e["epoch"],
            patience=e["patience"],
            imgsz=e[f"imgsz_{tur}"],
            batch=e[f"batch_{tur}"],
            workers=e["workers"],
            optimizer=e["optimizer"],
            lr0=e["lr0"],
            flipud=e["flipud"],
            fliplr=e["fliplr"],
            degrees=e["degrees"],
            mosaic=e["mosaic"],
            seed=tohum,
            deterministic=True,
            project=str(ayar.calisma / "kosular"),
            name=kosu_adi(deney, tohum),
            exist_ok=True,
            plots=False,
            verbose=False,
        )
        sure = time.time() - baslangic
    kayit_dizini = ayar.sonuc / "deneyler" / kosu_adi(deney, tohum)
    kayit_dizini.mkdir(parents=True, exist_ok=True)
    (kayit_dizini / "egitim.json").write_text(
        json.dumps({"deney": deney, "tohum": tohum, "sure_sn": round(sure, 1)}, indent=2),
        encoding="utf-8",
    )
    return agirlik_yolu(ayar, deney, tohum)


def goruntu_tahmini(model, img: np.ndarray, tur: str, ayar: Ayar) -> tuple[np.ndarray, np.ndarray]:
    """Tam görüntü tahmini. yama: örtüşmeli pencereler + birleştirme; tam: tek geçiş.

    Boş yamalar atılmaz: her pencere modelden geçer.
    """
    c = ayar["cikarim"]
    ortak = {"conf": c["en_dusuk_conf"], "iou": c["nms_iou"], "verbose": False, "max_det": 300}
    if tur == "tam":
        sonuc = model.predict(img, imgsz=ayar["egitim"]["imgsz_tam"], **ortak)[0]
        return sonuc.boxes.xyxy.cpu().numpy(), sonuc.boxes.conf.cpu().numpy()
    y = ayar["yama"]
    h, w = img.shape[:2]
    konumlar = yama_konumlari(w, h, y["boyut"], y["bindirme"])
    parcalar = [img[y0 : y0 + y["boyut"], x0 : x0 + y["boyut"]] for x0, y0 in konumlar]
    sonuclar = model.predict(parcalar, imgsz=y["boyut"], **ortak)
    kutular, skorlar = [], []
    for (x0, y0), s in zip(konumlar, sonuclar, strict=True):
        kutular.append(s.boxes.xyxy.cpu().numpy() + np.array([x0, y0, x0, y0]))
        skorlar.append(s.boxes.conf.cpu().numpy())
    kutular = np.concatenate(kutular).reshape(-1, 4)
    skorlar = np.concatenate(skorlar)
    tut = birlestir(kutular, skorlar, c["birlestirme_iou"], c["birlestirme_yaricap"])
    return kutular[tut], skorlar[tut]
