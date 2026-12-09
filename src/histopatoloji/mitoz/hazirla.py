"""Ayrımı kurar, sızıntıyı denetler ve YOLO veri setlerini yazar."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

from histopatoloji.mitoz.ayar import Ayar
from histopatoloji.mitoz.bulanik import BulanikPuanlayici, gri, kutu_ozellikleri
from histopatoloji.mitoz.renk import Normalizator, normalizator_uydur, normalizator_yukle
from histopatoloji.mitoz.veri import (
    Ornek,
    goruntu_oku,
    klasor_oku,
    sizinti_denetle,
    train_val_ayir,
)
from histopatoloji.mitoz.yama import yama_konumlari, yama_kutulari

BOLUMLER = ("train", "val", "test")


def ayrimlari_yukle(ayar: Ayar, icerik_denetimi: bool = False) -> dict[str, list[Ornek]]:
    """Resmî train/test; val resmî train'den görüntü bazlı. Sızıntı denetlenir."""
    e = ayar["etiket"]
    uz = ayar["goruntu_uzantisi"]
    resmi_train = klasor_oku(
        ayar.veri_koku / ayar["train_klasoru"], uz, e["pad"], e["en_kucuk_kenar"]
    )
    test = klasor_oku(ayar.veri_koku / ayar["test_klasoru"], uz, e["pad"], e["en_kucuk_kenar"])
    train, val = train_val_ayir(resmi_train, ayar["ayrim"]["val_sayisi"], ayar["ayrim"]["tohum"])
    sizinti_denetle(train, val, test, icerik=icerik_denetimi)
    return {"train": train, "val": val, "test": test}


def yolo_satiri(kutu: np.ndarray, w: int, h: int) -> str:
    x1, y1, x2, y2 = kutu
    return (
        f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
    )


def _yaz(klasor: Path, ad: str, img: np.ndarray, kutular: np.ndarray) -> None:
    (klasor / "images").mkdir(parents=True, exist_ok=True)
    (klasor / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(klasor / "images" / f"{ad}.png"), img)
    h, w = img.shape[:2]
    satirlar = [yolo_satiri(k, w, h) for k in kutular]
    (klasor / "labels" / f"{ad}.txt").write_text("\n".join(satirlar), encoding="utf-8")


def _data_yaml(kok: Path, bolumler: list[str]) -> Path:
    veri = {"path": str(kok), "names": {0: "mitoz"}}
    for b in bolumler:
        veri[b] = f"{b}/images"
    yol = kok / "data.yaml"
    yol.write_text(yaml.safe_dump(veri, allow_unicode=True), encoding="utf-8")
    return yol


def veri_seti_dizini(ayar: Ayar, tur: str, renk: str) -> Path:
    return ayar.calisma / "veri" / f"{tur}_{renk}"


def normalizator_al(ayar: Ayar, renk: str, train: list[Ornek]) -> Normalizator:
    yol = ayar.calisma / "renk" / f"{renk}.json"
    if yol.exists():
        return normalizator_yukle(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    norm = normalizator_uydur(renk, [goruntu_oku(o.goruntu_yolu) for o in train])
    norm.kaydet(yol)
    return norm


def tam_veri_seti_yaz(ayar: Ayar, ayrimlar: dict[str, list[Ornek]], renk: str) -> Path:
    """Tam görüntü (1024) veri seti: train/val/test. Çıkarım ve mAP bu görüntülerden yapılır."""
    kok = veri_seti_dizini(ayar, "tam", renk)
    if (kok / "data.yaml").exists():
        return kok / "data.yaml"
    norm = normalizator_al(ayar, renk, ayrimlar["train"])
    for bolum in BOLUMLER:
        for o in ayrimlar[bolum]:
            _yaz(kok / bolum, o.stem, norm.uygula(goruntu_oku(o.goruntu_yolu)), o.kutular)
    _bulanik_uydur(ayar, ayrimlar["train"], kok, renk)
    return _data_yaml(kok, list(BOLUMLER))


def _bulanik_uydur(ayar: Ayar, train: list[Ornek], kok: Path, renk: str) -> None:
    """Bulanık üyelikleri train GT kutularından kurar (normalize edilmiş görüntüde)."""
    alanlar, koyuluklar = [], []
    for o in train:
        g = gri(cv2.imread(str(kok / "train" / "images" / f"{o.stem}.png")))
        a, k = kutu_ozellikleri(g, o.kutular)
        alanlar.append(a)
        koyuluklar.append(k)
    p = BulanikPuanlayici.uydur(np.concatenate(alanlar), np.concatenate(koyuluklar))
    p.kaydet(ayar.calisma / "renk" / f"bulanik_{renk}.json")


def yama_veri_seti_yaz(ayar: Ayar, ayrimlar: dict[str, list[Ornek]], renk: str) -> Path:
    """Örtüşmeli yamalar. train: pozitifler + boşların bir oranı; val: bütün yamalar."""
    kok = veri_seti_dizini(ayar, "yama", renk)
    if (kok / "data.yaml").exists():
        return kok / "data.yaml"
    tam = veri_seti_dizini(ayar, "tam", renk)
    y = ayar["yama"]
    rng = random.Random(y["bos_tohum"])
    sayac = {"train_pozitif": 0, "train_bos_tutulan": 0, "train_bos_atilan": 0, "val": 0}
    for bolum in ("train", "val"):
        for o in ayrimlar[bolum]:
            img = cv2.imread(str(tam / bolum / "images" / f"{o.stem}.png"))
            h, w = img.shape[:2]
            for x0, y0 in yama_konumlari(w, h, y["boyut"], y["bindirme"]):
                kutular = yama_kutulari(o.kutular, x0, y0, y["boyut"], y["en_az_gorunurluk"])
                if bolum == "train":
                    if len(kutular):
                        sayac["train_pozitif"] += 1
                    elif rng.random() < y["bos_oran"]:
                        sayac["train_bos_tutulan"] += 1
                    else:
                        sayac["train_bos_atilan"] += 1
                        continue
                else:
                    sayac["val"] += 1
                parca = img[y0 : y0 + y["boyut"], x0 : x0 + y["boyut"]]
                _yaz(kok / bolum, f"{o.stem}_x{x0}_y{y0}", parca, kutular)
    (kok / "yama_sayilari.json").write_text(json.dumps(sayac, indent=2), encoding="utf-8")
    return _data_yaml(kok, ["train", "val"])


def hazirla(ayar: Ayar, renkler: list[str]) -> dict[str, list[Ornek]]:
    """Ayrımı denetler, sayıları yazar ve istenen renk türleri için veri setlerini kurar."""
    ayrimlar = ayrimlari_yukle(ayar, icerik_denetimi=True)
    ayar.sonuc.mkdir(parents=True, exist_ok=True)
    ayrim_kaydi = {b: [o.stem for o in ayrimlar[b]] for b in BOLUMLER}
    ayrim_kaydi["goruntu_uzantisi"] = ayar["goruntu_uzantisi"]
    (ayar.sonuc / "ayrim.json").write_text(json.dumps(ayrim_kaydi, indent=2), encoding="utf-8")
    with open(ayar.sonuc / "veri_sayilari.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        yazici.writerow(["bolum", "goruntu", "mitoz", "mitozsuz_goruntu"])
        for b in BOLUMLER:
            ornekler = ayrimlar[b]
            yazici.writerow(
                [
                    b,
                    len(ornekler),
                    sum(o.mitoz_sayisi for o in ornekler),
                    sum(o.mitoz_sayisi == 0 for o in ornekler),
                ]
            )
    for renk in renkler:
        tam_veri_seti_yaz(ayar, ayrimlar, renk)
        yama_veri_seti_yaz(ayar, ayrimlar, renk)
    return ayrimlar
