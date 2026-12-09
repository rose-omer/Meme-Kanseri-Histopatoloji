"""Kayıtlı val/test sonuçlarından tablo ve şekilleri üretir (elle sayı yok)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from histopatoloji.mitoz.ayar import DEPO_KOKU, Ayar
from histopatoloji.mitoz.hazirla import ayrimlari_yukle, veri_seti_dizini
from histopatoloji.mitoz.metrik import bootstrap_f1_ga, eslestir
from histopatoloji.mitoz.model import kosu_adi
from histopatoloji.mitoz.yama import kutu_merkezleri


def _oku(yol: Path) -> dict | None:
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else None


def _kayitlar(ayar: Ayar) -> pd.DataFrame:
    satirlar = []
    for deney in ayar["deneyler"]:
        for tohum in ayar["egitim"]["tohumlar"]:
            dizin = ayar.sonuc / "deneyler" / kosu_adi(deney, tohum)
            secim, test, egitim = (
                _oku(dizin / f) for f in ("secim.json", "test.json", "egitim.json")
            )
            if secim is None:
                continue
            satir = {
                "deney": deney,
                "tohum": tohum,
                "esik": secim["esik"],
                "w": secim["w"],
                "val_f1": secim["val"]["f1"],
                "val_map50": secim["val_map50"],
                "egitim_sn": egitim["sure_sn"] if egitim else np.nan,
            }
            if test:
                satir |= {k: test[k] for k in ("tp", "fp", "fn", "p", "r", "f1", "map50")}
                satir["goruntu"] = test["goruntu"]
            satirlar.append(satir)
    return pd.DataFrame(satirlar)


def _ort_std(seri: pd.Series) -> str:
    seri = seri.dropna()
    if seri.empty:
        return "—"
    if len(seri) == 1:
        return f"{seri.iloc[0]:.3f}"
    return f"{seri.mean():.3f} ± {seri.std(ddof=1):.3f}"


def _md(df: pd.DataFrame) -> str:
    basliklar = [str(c) for c in df.columns]
    satirlar = ["| " + " | ".join(basliklar) + " |", "|" + "---|" * len(basliklar)]
    for _, s in df.iterrows():
        satirlar.append("| " + " | ".join(str(v) for v in s.values) + " |")
    return "\n".join(satirlar)


def _tablolar(ayar: Ayar, df: pd.DataFrame) -> str:
    m = ayar["metrik"]
    bolumler = []
    tohum_tablosu = df.drop(columns=["goruntu"], errors="ignore").copy()
    tohum_tablosu.to_csv(ayar.sonuc / "tohum_sonuclari.csv", index=False, float_format="%.4f")
    ozet = []
    testli = df[df["f1"].notna()] if "f1" in df else df.iloc[0:0]
    for deney, g in df.groupby("deney", sort=False):
        t = testli[testli["deney"] == deney]
        satir = {
            "deney": deney,
            "tohum": len(g),
            "esik (val)": _ort_std(g["esik"]),
            "val F1": _ort_std(g["val_f1"]),
        }
        if len(t):
            sayimlar = [np.array([t_ for t_ in r.values()]) for r in t["goruntu"]]
            alt, ust = bootstrap_f1_ga(sayimlar, m["bootstrap_sayisi"], m["bootstrap_tohum"])
            satir |= {
                "test P": _ort_std(t["p"]),
                "test R": _ort_std(t["r"]),
                "test F1": _ort_std(t["f1"]),
                "F1 %95 GA": f"[{alt:.3f}, {ust:.3f}]",
                "test mAP50": _ort_std(t["map50"].astype(float)),
            }
        ozet.append(satir)
    ozet_df = pd.DataFrame(ozet)
    ozet_df.to_csv(ayar.sonuc / "ablation.csv", index=False)
    bolumler.append("## Deney özeti (tohumlar üzerinde ortalama ± std)\n\n" + _md(ozet_df))
    sutunlar = [
        c
        for c in (
            "deney",
            "tohum",
            "esik",
            "w",
            "val_f1",
            "tp",
            "fp",
            "fn",
            "p",
            "r",
            "f1",
            "map50",
        )
        if c in tohum_tablosu
    ]
    bolumler.append("## Tohum başına sonuçlar\n\n" + _md(tohum_tablosu[sutunlar].round(3)))
    sure = df.drop_duplicates(["deney", "tohum"])["egitim_sn"].sum()
    bolumler.append(f"Toplam eğitim süresi (GPU): {sure / 60:.1f} dk")
    return "\n\n".join(bolumler)


def _veri_tablosu(ayar: Ayar) -> str:
    yol = ayar.sonuc / "veri_sayilari.csv"
    return "## Veri\n\n" + _md(pd.read_csv(yol)) if yol.exists() else ""


def _val_egrisi(ayar: Ayar, deney: str, tohum: int) -> None:
    yol = ayar.sonuc / "deneyler" / kosu_adi(deney, tohum) / "val_tarama.csv"
    if not yol.exists():
        return
    t = pd.read_csv(yol)
    t = t[t["w"] == t["w"].min()]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for ad, etiket in (("p", "Kesinlik"), ("r", "Duyarlılık"), ("f1", "F1")):
        ax.plot(t["esik"], t[ad], label=etiket)
    secim = _oku(yol.parent / "secim.json")
    ax.axvline(secim["esik"], color="gray", ls="--", lw=1)
    ax.set_xlabel("conf eşiği")
    ax.set_ylabel("değer")
    ax.set_title(f"Val: {deney} (tohum {tohum})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ayar.sonuc / "val_esik_egrisi.png", dpi=110)
    plt.close(fig)


def _ornek_gorseller(ayar: Ayar, deney: str, tohum: int, adet: int = 3) -> None:
    """Test görüntülerinde TP (yeşil), FP (kırmızı), FN (mavi) işaretli örnekler."""
    test_kaydi = _oku(ayar.sonuc / "deneyler" / kosu_adi(deney, tohum) / "test.json")
    onbellek = ayar.calisma / "tahmin" / f"{kosu_adi(deney, tohum)}_test.json"
    if test_kaydi is None or not onbellek.exists():
        return
    tahminler = {t["stem"]: t for t in json.loads(onbellek.read_text(encoding="utf-8"))}
    test = ayrimlari_yukle(ayar)["test"]
    # En çok mitozlu görüntüler: hata türleri birlikte görünür.
    secilen = sorted(test, key=lambda o: -o.mitoz_sayisi)[:adet]
    klasor = veri_seti_dizini(ayar, "tam", ayar.deney(deney)["renk"]) / "test" / "images"
    fig, eksenler = plt.subplots(1, adet, figsize=(5 * adet, 5.3))
    for ax, o in zip(np.atleast_1d(eksenler), secilen, strict=False):
        img = cv2.cvtColor(cv2.imread(str(klasor / f"{o.stem}.png")), cv2.COLOR_BGR2RGB)
        t = tahminler[o.stem]
        secili = np.asarray(t["guven"]) >= test_kaydi["esik"]
        merkez = kutu_merkezleri(np.asarray(t["kutular"]))[secili]
        e = eslestir(merkez, o.merkezler, test_kaydi["yaricap"])
        ax.imshow(img)
        r = test_kaydi["yaricap"]
        for (x, y), tp in zip(merkez, e.tahmin_tp, strict=True):
            ax.add_patch(plt.Circle((x, y), r, fill=False, color="lime" if tp else "red", lw=1.5))
        for (x, y), bulundu in zip(o.merkezler, e.gt_bulundu, strict=True):
            if not bulundu:
                ax.add_patch(plt.Circle((x, y), r, fill=False, color="dodgerblue", lw=1.5, ls="--"))
        ax.set_title(f"{o.stem}: TP {e.tp}  FP {e.fp}  FN {e.fn}")
        ax.axis("off")
    fig.suptitle("Yeşil: TP  Kırmızı: FP  Mavi kesik: FN (kaçırılan)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ayar.sonuc / "ornek_tahminler.png", dpi=80)
    plt.close(fig)


def rapor(ayar: Ayar) -> Path:
    df = _kayitlar(ayar)
    if df.empty:
        raise FileNotFoundError("Kayıtlı sonuç yok: önce 'val' ve 'final' çalıştır")
    ana = ayar["ana_deney"]
    ilk_tohum = ayar["egitim"]["tohumlar"][0]
    _val_egrisi(ayar, ana, ilk_tohum)
    _ornek_gorseller(ayar, ana, ilk_tohum)
    govde = "\n\n".join([_veri_tablosu(ayar), _tablolar(ayar, df)])
    baslik = (
        "# MiDeSeC mitoz tespiti: sonuçlar\n\n"
        "Bu dosya `python -m histopatoloji.mitoz rapor` ile üretilir; elle düzenleme."
    )
    yol = ayar.sonuc / "tablolar.md"
    yol.write_text(f"{baslik}\n\n{govde}\n", encoding="utf-8")
    _belgeye_yaz(DEPO_KOKU / "docs" / "mitoz.md", govde)
    return yol


BELGE_BASLA = "<!-- SONUCLAR_BASLA: rapor komutu yazar -->"
BELGE_BITIR = "<!-- SONUCLAR_BITIR -->"


def _belgeye_yaz(belge: Path, govde: str) -> None:
    """Belgedeki iki işaret arasını üretilen tablolarla değiştirir (başlıklar bir düzey iner)."""
    if not belge.exists():
        return
    metin = belge.read_text(encoding="utf-8")
    if BELGE_BASLA not in metin or BELGE_BITIR not in metin:
        return
    bas, kalan = metin.split(BELGE_BASLA, 1)
    _, son = kalan.split(BELGE_BITIR, 1)
    govde = ("\n" + govde).replace("\n## ", "\n### ").lstrip("\n")
    belge.write_text(f"{bas}{BELGE_BASLA}\n\n{govde}\n\n{BELGE_BITIR}{son}", encoding="utf-8")
