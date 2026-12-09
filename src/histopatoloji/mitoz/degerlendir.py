"""Val'de eşik seçimi ve resmî testte tek seferlik son değerlendirme."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from histopatoloji.mitoz.ayar import Ayar
from histopatoloji.mitoz.bulanik import BulanikPuanlayici, gri, karistir, kutu_ozellikleri
from histopatoloji.mitoz.hazirla import ayrimlari_yukle, veri_seti_dizini
from histopatoloji.mitoz.metrik import esik_izgarasi, esik_tara, prf, sayimlar
from histopatoloji.mitoz.model import agirlik_yolu, goruntu_tahmini, kosu_adi, ultralytics_hazirla
from histopatoloji.mitoz.veri import Ornek
from histopatoloji.mitoz.yama import kutu_merkezleri


class TestTekrarHatasi(RuntimeError):  # noqa: N818
    """Test sonucu zaten varsa ve --yeniden verilmediyse atılır."""


def _onbellek(ayar: Ayar, deney: str, tohum: int, bolum: str) -> Path:
    kaynak = ayar.deney(deney).get("agirlik_deneyi", deney)
    return ayar.calisma / "tahmin" / f"{kosu_adi(kaynak, tohum)}_{bolum}.json"


def tahminleri_al(
    ayar: Ayar, deney: str, tohum: int, bolum: str, ornekler: list[Ornek], yenile: bool = False
) -> list[dict]:
    """Tam görüntü tahminleri (kutular, güven, alan, koyuluk); önbellekten ya da modelden."""
    yol = _onbellek(ayar, deney, tohum, bolum)
    if yol.exists() and not yenile:
        return json.loads(yol.read_text(encoding="utf-8"))
    d = ayar.deney(deney)
    yolo_sinifi = ultralytics_hazirla(ayar)
    model = yolo_sinifi(str(agirlik_yolu(ayar, deney, tohum)))
    klasor = veri_seti_dizini(ayar, "tam", d["renk"]) / bolum / "images"
    kayit = []
    for o in ornekler:
        img = cv2.imread(str(klasor / f"{o.stem}.png"))
        kutular, skorlar = goruntu_tahmini(model, img, d["egitim_turu"], ayar)
        alan, koyuluk = kutu_ozellikleri(gri(img), kutular)
        kayit.append(
            {
                "stem": o.stem,
                "kutular": np.round(kutular, 2).tolist(),
                "guven": np.round(skorlar, 5).tolist(),
                "alan": np.round(alan, 2).tolist(),
                "koyuluk": np.round(koyuluk, 3).tolist(),
            }
        )
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(kayit), encoding="utf-8")
    return kayit


def _skorlar(kayit: list[dict], puanlayici: BulanikPuanlayici | None, w: float) -> list:
    """(merkezler, skor) listesi; bulanık puanlayıcı varsa karışım skoru."""
    cikti = []
    for t in kayit:
        guven = np.asarray(t["guven"])
        if puanlayici is not None and w > 0:
            b = puanlayici.puanla(guven, np.asarray(t["alan"]), np.asarray(t["koyuluk"]))
            guven = karistir(guven, b, w)
        cikti.append((kutu_merkezleri(np.asarray(t["kutular"])), guven))
    return cikti


def _puanlayici(ayar: Ayar, deney: str) -> BulanikPuanlayici | None:
    d = ayar.deney(deney)
    if not d.get("bulanik"):
        return None
    return BulanikPuanlayici.yukle(ayar.calisma / "renk" / f"bulanik_{d['renk']}.json")


def _map50(ayar: Ayar, deney: str, tohum: int, bolum: str) -> float | None:
    """Ultralytics mAP50 (yalnız bilgi): tam görüntü, imgsz=1024. Bulanık deneyde yok."""
    d = ayar.deney(deney)
    if d.get("bulanik"):
        return None
    yolo_sinifi = ultralytics_hazirla(ayar)
    model = yolo_sinifi(str(agirlik_yolu(ayar, deney, tohum)))
    m = model.val(
        data=str(veri_seti_dizini(ayar, "tam", d["renk"]) / "data.yaml"),
        split=bolum,
        imgsz=ayar["egitim"]["imgsz_tam"],
        batch=4,
        workers=0,
        plots=False,
        verbose=False,
        project=str(ayar.calisma / "map"),
        name=f"{kosu_adi(deney, tohum)}_{bolum}",
        exist_ok=True,
    )
    return float(m.box.map50)


def _kayit_dizini(ayar: Ayar, deney: str, tohum: int) -> Path:
    yol = ayar.sonuc / "deneyler" / kosu_adi(deney, tohum)
    yol.mkdir(parents=True, exist_ok=True)
    return yol


def val_sec(ayar: Ayar, deney: str, tohum: int) -> dict:
    """conf eşiğini (bulanık deneyde w'yu da) val F1'ini en çoklayarak seçer ve dondurur."""
    val = ayrimlari_yukle(ayar)["val"]
    kayit = tahminleri_al(ayar, deney, tohum, "val", val)
    gtler = [o.merkezler for o in val]
    m = ayar["metrik"]
    esikler = esik_izgarasi(*m["conf_izgara"])
    puanlayici = _puanlayici(ayar, deney)
    agirliklar = ayar["bulanik"]["agirlik_izgara"] if puanlayici else [0.0]
    tablo = []
    for w in agirliklar:
        for s in esik_tara(_skorlar(kayit, puanlayici, w), gtler, esikler, m["yaricap"]):
            tablo.append({"w": w} | s)
    en_iyi = max(tablo, key=lambda s: (round(s["f1"], 12), -s["w"], -s["esik"]))
    dizin = _kayit_dizini(ayar, deney, tohum)
    with open(dizin / "val_tarama.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(tablo[0]))
        yazici.writeheader()
        yazici.writerows(tablo)
    secim = {
        "deney": deney,
        "tohum": tohum,
        "esik": en_iyi["esik"],
        "w": en_iyi["w"],
        "yaricap": m["yaricap"],
        "val": {k: en_iyi[k] for k in ("tp", "fp", "fn", "p", "r", "f1")},
        "val_map50": _map50(ayar, deney, tohum, "val"),
        "val_goruntu": len(val),
        "val_mitoz": int(sum(o.mitoz_sayisi for o in val)),
    }
    (dizin / "secim.json").write_text(json.dumps(secim, indent=2), encoding="utf-8")
    return secim


def final(ayar: Ayar, deney: str, tohum: int, yeniden: bool = False) -> dict:
    """Resmî test (15 görüntü) üzerinde dondurulmuş eşikle tek seferlik değerlendirme."""
    dizin = _kayit_dizini(ayar, deney, tohum)
    hedef = dizin / "test.json"
    if hedef.exists() and not yeniden:
        raise TestTekrarHatasi(
            f"{hedef} var: test bir kez koşulur. Bilerek yinelemek için --yeniden ver."
        )
    secim_yolu = dizin / "secim.json"
    if not secim_yolu.exists():
        raise FileNotFoundError(f"{secim_yolu} yok: önce 'val' ile eşik seç")
    secim = json.loads(secim_yolu.read_text(encoding="utf-8"))
    test = ayrimlari_yukle(ayar)["test"]
    kayit = tahminleri_al(ayar, deney, tohum, "test", test, yenile=True)
    puanlayici = _puanlayici(ayar, deney)
    tahminler = _skorlar(kayit, puanlayici, secim["w"])
    gtler = [o.merkezler for o in test]
    goruntu_sayim = sayimlar(tahminler, gtler, secim["esik"], secim["yaricap"])
    tp, fp, fn = goruntu_sayim.sum(axis=0)
    p, r, f1 = prf(tp, fp, fn)
    sonuc = {
        "deney": deney,
        "tohum": tohum,
        "esik": secim["esik"],
        "w": secim["w"],
        "yaricap": secim["yaricap"],
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "p": p,
        "r": r,
        "f1": f1,
        "map50": _map50(ayar, deney, tohum, "test"),
        "goruntu": {o.stem: s.tolist() for o, s in zip(test, goruntu_sayim, strict=True)},
        "zaman": datetime.now().isoformat(timespec="seconds"),
    }
    hedef.write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    gunluk = ayar.sonuc / "test_gunlugu.csv"
    yeni = not gunluk.exists()
    with open(gunluk, "a", newline="", encoding="utf-8") as f:
        yazici = csv.writer(f)
        if yeni:
            yazici.writerow(["zaman", "deney", "tohum", "esik", "w", "f1", "yeniden"])
        yazici.writerow(
            [sonuc["zaman"], deney, tohum, secim["esik"], secim["w"], f"{f1:.4f}", yeniden]
        )
    return sonuc
