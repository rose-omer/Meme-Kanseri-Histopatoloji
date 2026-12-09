"""Val'de son işlem seçimi, tek seferlik test ölçümü, ablation, tablolar ve şekiller.

Çalıştır:
  python -m histopatoloji.cekirdek.degerlendir --val            # yalnız val; tekrar koşabilir
  python -m histopatoloji.cekirdek.degerlendir --final          # test bir kez
  python -m histopatoloji.cekirdek.degerlendir --final --yeniden  # bilerek ikinci test koşusu
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from histopatoloji.cekirdek.ayar import Ayar, ayar_yukle
from histopatoloji.cekirdek.cikarim import goruntu_tahmin, model_kur
from histopatoloji.cekirdek.egit import kosu_adi
from histopatoloji.cekirdek.kaynak import gpu_kilidi, kapi_denetle
from histopatoloji.cekirdek.metrikler import (
    Sayilar,
    eski_aji,
    eski_dice,
    goruntu_sayilari,
    ozetle,
    pq_sayilari,
)
from histopatoloji.cekirdek.sonislem import eski_watershed, kucukleri_at, sonisle
from histopatoloji.cekirdek.veri import ayrim_denetle, goruntu_oku, maske_oku, resmi_ayrim

METRIKLER = ["dice", "aji", "pq", "dq", "sq"]


# --- Yardımcılar ------------------------------------------------------------------------------


def kosular(ayar: Ayar) -> list[tuple[str, int]]:
    """Ağırlığı olan (deney, tohum) çiftleri; ana deney önce."""
    sonuc = []
    for deney in ayar["deneyler"]:
        for tohum in ayar["egitim"]["tohumlar"]:
            if (ayar.calisma / kosu_adi(deney, tohum) / "en_iyi.pt").exists():
                sonuc.append((deney, tohum))
    return sorted(sonuc, key=lambda k: (k[0] != ayar["ana_deney"], k[0], k[1]))


def model_yukle(ayar: Ayar, deney: str, tohum: int):
    paket = torch.load(
        ayar.calisma / kosu_adi(deney, tohum) / "en_iyi.pt", map_location="cuda", weights_only=True
    )
    model = model_kur(ayar["model"], len(paket["kanallar"]), agirlik_yukle=False).cuda()
    model.load_state_dict(paket["model"])
    return model.eval()


def olasiliklar(ayar, model, goruntuler, pencere=None, adim=None) -> list[np.ndarray]:
    p = ayar["cikarim"]
    pencere = pencere or p["pencere"]
    adim = adim or p["adim"]
    return [goruntu_tahmin(model, g, pencere, adim).astype(np.float16) for g in goruntuler]


def olasilik_topla(ayar: Ayar, goruntuler, eski_yama: bool = False) -> dict:
    """Bütün koşuların olasılıkları; GPU kilidi yalnız bu adımda tutulur."""
    kapi = ayar["kaynak_kapisi"]
    sonuc = {}
    with gpu_kilidi(ayar.gpu_kilidi, kapi["kilit_bekleme_sn"]):
        print("Kaynak:", kapi_denetle(kapi), flush=True)
        for deney, tohum in kosular(ayar):
            model = model_yukle(ayar, deney, tohum)
            kayan = olasiliklar(ayar, model, goruntuler)
            yama = None
            if eski_yama:
                y = ayar["eski_protokol"]["yama"]
                yama = olasiliklar(ayar, model, goruntuler, pencere=y, adim=y)
            sonuc[(deney, tohum)] = (kayan, yama)
            del model
            torch.cuda.empty_cache()
    return sonuc


def izgara(sozluk: dict) -> list[dict]:
    anahtarlar = list(sozluk)
    return [dict(zip(anahtarlar, d, strict=True)) for d in itertools.product(*sozluk.values())]


def _goruntu_izgara(args) -> list[Sayilar]:
    """Bir görüntünün bütün ızgara noktaları (süreç havuzunda koşar)."""
    olas, gt, yontem, noktalar = args
    olas = olas.astype(np.float32)
    sonuc = []
    # min_alan sonradan uygulanır: aynı watershed sonucu tekrar hesaplanmaz.
    onbellek: dict = {}
    for n in noktalar:
        anahtar = tuple((k, v) for k, v in n.items() if k != "min_alan")
        if anahtar not in onbellek:
            onbellek[anahtar] = sonisle(olas, yontem, {**dict(anahtar), "min_alan": 0})
        etiket = kucukleri_at(onbellek[anahtar], n["min_alan"])
        sonuc.append(goruntu_sayilari(gt, etiket))
    return sonuc


def izgara_tara(olas_listesi, gt_listesi, yontem, noktalar, isci=4) -> pd.DataFrame:
    gorevler = [(o, g, yontem, noktalar) for o, g in zip(olas_listesi, gt_listesi, strict=True)]
    with ProcessPoolExecutor(max_workers=isci) as havuz:
        goruntu_sonuclari = list(havuz.map(_goruntu_izgara, gorevler))
    satirlar = []
    for i, n in enumerate(noktalar):
        ozet = ozetle([gs[i] for gs in goruntu_sonuclari])
        satirlar.append({**n, **{k: ozet[f"{k}_veriseti"] for k in METRIKLER}})
    return pd.DataFrame(satirlar)


def md_tablo(df: pd.DataFrame) -> str:
    """tabulate olmadan basit Markdown tablo."""

    def hucre(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    satirlar = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    satirlar += ["| " + " | ".join(hucre(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(satirlar) + "\n"


def ort_std(seri: pd.Series) -> str:
    if len(seri) == 1:
        return f"{seri.iloc[0]:.3f}"
    return f"{seri.mean():.3f} ± {seri.std(ddof=1):.3f}"


# --- Val: son işlem seçimi ---------------------------------------------------------------------


def val_sec(ayar: Ayar) -> dict:
    ayrim = resmi_ayrim(ayar)
    ayrim_denetle(ayrim, piksel=True)
    val_g = [goruntu_oku(o.goruntu) for o in ayrim.val]
    val_gt = [maske_oku(o.maske) for o in ayrim.val]
    secim, izgara_dir = {}, ayar.sonuc / "val_izgara"
    izgara_dir.mkdir(parents=True, exist_ok=True)
    tum = olasilik_topla(ayar, val_g)
    for (deney, tohum), (olas, _) in tum.items():
        ad = kosu_adi(deney, tohum)
        # Tam modelde iki son işlem de taranır: ablation (a) aynı modelde son işlemi değiştirir.
        yontemler = ["watershed", "bilesen"] if len(olas[0]) == 3 else ["bilesen"]
        secim[ad] = {}
        for yontem in yontemler:
            df = izgara_tara(olas, val_gt, yontem, izgara(ayar["izgara"][yontem]))
            df.to_csv(izgara_dir / f"{ad}_{yontem}.csv", index=False, float_format="%.4f")
            en = df.sort_values("aji", ascending=False, kind="stable").iloc[0]
            parametre = {k: en[k] for k in ayar["izgara"][yontem]}
            # Ayardaki türe geri çevir (pandas satırı int'i float yapar)
            parametre = {k: type(ayar["izgara"][yontem][k][0])(v) for k, v in parametre.items()}
            secim[ad][yontem] = {
                "parametre": parametre,
                **{f"val_{k}": round(float(en[k]), 4) for k in METRIKLER},
            }
            print(ad, yontem, secim[ad][yontem], flush=True)
    yol = ayar.sonuc / "val_secim.json"
    yol.write_text(json.dumps(secim, ensure_ascii=False, indent=2), encoding="utf-8")
    return secim


# --- Eski protokol zinciri (ablation b) ------------------------------------------------------


def yamalar(boyut: int, yama: int):
    for i in range(0, boyut - yama + 1, yama):
        for j in range(0, boyut - yama + 1, yama):
            yield slice(i, i + yama), slice(j, j + yama)


def eski_zincir(
    ayar, olas_yama256, olas_kayan, gt_listesi, bilesen_param, tum_adimlar: bool = True
) -> list[dict]:
    """Defterin ölçümünden doğru ölçüme, her adımda tek değişken değişir (birikimli)."""
    e = ayar["eski_protokol"]
    t, ws = e["t_onplan"], e["watershed"]
    adimlar = [
        ("E0", "Eski protokol: 256 yama, boş yama atılır, ikili GT, açgözlü AJI, yama ort."),
        ("E1", "+ GT gerçek örnek maskesi"),
        ("E2", "+ standart AJI"),
        ("E3", "+ boş yamalar dahil"),
        ("E4", "+ tam görüntüde ölçüm (yamalar birleştirilir, görüntü ort.)"),
        ("E5", "+ kayan pencere 512/256 çıkarım"),
        ("E6", "+ val'de seçilmiş bağlı bileşen son işlemi"),
    ]
    if not tum_adimlar:
        adimlar = adimlar[:1]
    sonuc = []
    for kod, aciklama in adimlar:
        dice, aji, pq = [], [], []
        for o256, okay, gt in zip(olas_yama256, olas_kayan, gt_listesi, strict=True):
            if kod in ("E0", "E1", "E2", "E3"):
                ikili_tam = o256[0].astype(np.float32) > t
                for sl in yamalar(gt.shape[0], e["yama"]):
                    gt_y = gt[sl]
                    if kod != "E3" and gt_y.sum() <= e["bos_esik"]:
                        continue  # defterdeki filtre (örnek etiketlerinin toplamı)
                    tah_ikili = ikili_tam[sl]
                    tah = eski_watershed(tah_ikili, **ws)
                    gt_ref = (gt_y > 0) if kod == "E0" else gt_y
                    dice.append(eski_dice(gt_y > 0, tah_ikili))
                    if kod in ("E0", "E1"):
                        aji.append(eski_aji(gt_ref, tah))
                    else:
                        s = goruntu_sayilari(gt_y, tah)
                        aji.append(s.oranlar()["aji"])
                    pq.append(_pq(gt_y, tah))
            else:
                kaynak = o256 if kod == "E4" else okay
                ikili = kaynak[0].astype(np.float32) > t
                if kod == "E6":
                    tah = sonisle(kaynak.astype(np.float32), "bilesen", bilesen_param)
                else:
                    tah = eski_watershed(ikili, **ws)
                s = goruntu_sayilari(gt, tah).oranlar()
                dice.append(s["dice"])
                aji.append(s["aji"])
                pq.append(s["pq"])
        sonuc.append(
            {
                "adim": kod,
                "aciklama": aciklama,
                "birim_sayisi": len(dice),
                "dice": float(np.mean(dice)),
                "aji": float(np.mean(aji)),
                "pq": float(np.mean(pq)),
            }
        )
    return sonuc


def _pq(gt, tah) -> float:
    tp, fp, fn, iou = pq_sayilari(gt, tah)
    payda = tp + 0.5 * fp + 0.5 * fn
    if payda == 0:
        return 1.0
    return (tp / payda) * (iou / tp if tp else 0.0)


# --- Şekil ---------------------------------------------------------------------------------


def sekil_ciz(yol: Path, ornekler: list[dict], kirp: int = 384) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.color import label2rgb
    from skimage.segmentation import find_boundaries

    def kaplama(g, etiket):
        k = label2rgb(etiket, image=g, bg_label=0, alpha=0.3, image_alpha=1.0)
        k[find_boundaries(etiket, mode="inner")] = (1.0, 1.0, 0.0)
        return k

    basliklar = [
        "Görüntü",
        "GT (örnek)",
        "Ön plan + bağlı bileşen",
        "Ön plan+sınır+mesafe + watershed",
    ]
    fig, eks = plt.subplots(len(ornekler), 4, figsize=(16, 4 * len(ornekler)))
    eks = np.atleast_2d(eks)
    for r, o in enumerate(ornekler):
        h, w = o["goruntu"].shape[:2]
        sl = (slice((h - kirp) // 2, (h + kirp) // 2), slice((w - kirp) // 2, (w + kirp) // 2))
        g = o["goruntu"][sl]
        paneller = [
            g,
            kaplama(g, o["gt"][sl]),
            kaplama(g, o["bilesen"][sl]),
            kaplama(g, o["ws"][sl]),
        ]
        for c, p in enumerate(paneller):
            eks[r, c].imshow(p)
            eks[r, c].set_xticks([])
            eks[r, c].set_yticks([])
            if r == 0:
                eks[r, c].set_title(basliklar[c], fontsize=11)
        eks[r, 0].set_ylabel(
            f"{o['ad']}\nAJI: watershed {o['aji_ws']:.3f} / bileşen {o['aji_bil']:.3f}",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(yol, dpi=72)
    plt.close(fig)
    # Paletli PNG: dosya küçük kalır
    from PIL import Image

    Image.open(yol).convert("RGB").quantize(256).save(yol, optimize=True)


# --- Final test --------------------------------------------------------------------------------


def final(ayar: Ayar, yeniden: bool) -> None:
    kilit = ayar.sonuc / "test_kosusu.json"
    if kilit.exists() and not yeniden:
        sys.exit(f"Test zaten koşuldu ({kilit}). Bilerek tekrar için --yeniden ekleyin.")
    secim_yol = ayar.sonuc / "val_secim.json"
    if not secim_yol.exists():
        sys.exit("Önce --val koşun: son işlem parametreleri val'de seçilmeli.")
    secim = json.loads(secim_yol.read_text(encoding="utf-8"))
    ayrim = resmi_ayrim(ayar)
    ayrim_denetle(ayrim, piksel=True)
    test_g = [goruntu_oku(o.goruntu) for o in ayrim.test]
    test_gt = [maske_oku(o.maske) for o in ayrim.test]
    adlar = [o.ad for o in ayrim.test]

    ana_satirlar, goruntu_satirlari, zincir_satirlari, ornek_kaynak = [], [], [], {}
    eksik = [kosu_adi(*k) for k in kosular(ayar) if kosu_adi(*k) not in secim]
    if eksik:
        sys.exit(f"Val seçimi olmayan koşular: {eksik}; --val yeniden koşun.")
    tum = olasilik_topla(ayar, test_g, eski_yama=True)
    for (deney, tohum), (olas, olas256) in tum.items():
        ad = kosu_adi(deney, tohum)
        for yontem, bilgi in secim[ad].items():
            sayilar, etiketler = [], []
            for o, gt in zip(olas, test_gt, strict=True):
                et = sonisle(o.astype(np.float32), yontem, bilgi["parametre"])
                etiketler.append(et)
                sayilar.append(goruntu_sayilari(gt, et))
            ozet = ozetle(sayilar)
            ana_satirlar.append({"deney": deney, "sonislem": yontem, "tohum": tohum, **ozet})
            for gad, s in zip(adlar, sayilar, strict=True):
                goruntu_satirlari.append(
                    {"deney": deney, "sonislem": yontem, "tohum": tohum, "goruntu": gad}
                    | s.oranlar()
                )
            if tohum == ayar["egitim"]["tohumlar"][0] and deney == ayar["ana_deney"]:
                ornek_kaynak[yontem] = (etiketler, [s.oranlar()["aji"] for s in sayilar])
        # Ablation b: eski protokol zinciri; yalnız ön plan modeli + ana model için E0
        bil = secim[ad]["bilesen"]["parametre"]
        zincir = eski_zincir(ayar, olas256, olas, test_gt, bil, tum_adimlar=deney == "onplan")
        for z in zincir:
            zincir_satirlari.append({"deney": deney, "tohum": tohum, **z})
        print(ad, "tamam", flush=True)

    ana = pd.DataFrame(ana_satirlar)
    ana.to_csv(ayar.sonuc / "test_kosu_bazinda.csv", index=False, float_format="%.4f")
    pd.DataFrame(goruntu_satirlari).to_csv(
        ayar.sonuc / "test_goruntu_bazinda.csv", index=False, float_format="%.4f"
    )
    zdf = pd.DataFrame(zincir_satirlari)
    zdf.to_csv(ayar.sonuc / "ablation_eski_protokol.csv", index=False, float_format="%.4f")

    # Özet tablolar (tohumlar üzerinde ort ± std)
    md = ["# NuSeC çekirdek segmentasyonu — test sonuçları (koddan üretildi)\n"]
    md.append(f"Test: resmî 25 görüntü, tam görüntü. Tohum sayısı: {ana['tohum'].nunique()}.\n")
    md.append("## Ana tablo ve ablation (a)\n")
    md.append(
        "Veri seti düzeyi: sayılar 25 görüntüde toplanır. Görüntü düzeyi: görüntü ortalaması.\n"
    )
    satirlar = []
    sira = [("tam", "watershed"), ("tam", "bilesen"), ("onplan", "bilesen")]
    aciklama = {
        ("tam", "watershed"): "Ön plan+sınır+mesafe, watershed (ana yöntem)",
        ("tam", "bilesen"): "Aynı model, yalnız ön plan + bağlı bileşen (son işlem değişti)",
        ("onplan", "bilesen"): "Yalnız ön plan ile eğitilmiş model + bağlı bileşen (hedef değişti)",
    }
    for deney, yontem in sira:
        alt = ana[(ana["deney"] == deney) & (ana["sonislem"] == yontem)]
        if alt.empty:
            continue
        satir = {"Satır": aciklama[(deney, yontem)], "n tohum": len(alt)}
        for k in METRIKLER:
            satir[f"{k.upper()} (veri seti)"] = ort_std(alt[f"{k}_veriseti"])
        satir["AJI (görüntü ort.)"] = ort_std(alt["aji_goruntu_ort"])
        satir["Dice (görüntü ort.)"] = ort_std(alt["dice_goruntu_ort"])
        satirlar.append(satir)
    ozet_df = pd.DataFrame(satirlar)
    ozet_df.to_csv(ayar.sonuc / "test_ozet.csv", index=False)
    md.append(md_tablo(ozet_df))

    md.append("\n## Ablation (b): eski ölçümden doğru ölçüme (yalnız ön plan modeli)\n")
    md.append(
        "Her adım bir öncekinden tek değişkenle ayrılır. E0–E3 yama ortalaması, E4–E6 "
        "görüntü ortalaması. Değerler tohumlar üzerinde ort ± std.\n"
    )
    zsatir = []
    on = zdf[zdf["deney"] == "onplan"]
    for kod, grup in on.groupby("adim", sort=True):
        zsatir.append(
            {
                "Adım": kod,
                "Değişiklik": grup["aciklama"].iloc[0],
                "Birim": int(grup["birim_sayisi"].iloc[0]),
                "Dice": ort_std(grup["dice"]),
                "AJI": ort_std(grup["aji"]),
                "PQ": ort_std(grup["pq"]),
            }
        )
    ana_e0 = zdf[(zdf["deney"] == ayar["ana_deney"]) & (zdf["adim"] == "E0")]
    if not ana_e0.empty:
        zsatir.append(
            {
                "Adım": "E0*",
                "Değişiklik": "Ana model (ön plan kanalı), eski protokolle ölçülürse",
                "Birim": int(ana_e0["birim_sayisi"].iloc[0]),
                "Dice": ort_std(ana_e0["dice"]),
                "AJI": ort_std(ana_e0["aji"]),
                "PQ": ort_std(ana_e0["pq"]),
            }
        )
    zozet = pd.DataFrame(zsatir)
    zozet.to_csv(ayar.sonuc / "ablation_eski_protokol_ozet.csv", index=False)
    md.append(md_tablo(zozet))
    md.append(
        "\nKullanıcının defteri (TF U-Net, sıfırdan): Dice 0.494, AJI 0.311 (E0 protokolü).\n"
    )

    md.append("\n## Val'de seçilen son işlem parametreleri\n")
    vs = [
        {
            "Koşu": k,
            "Son işlem": y,
            "Parametre": json.dumps(b["parametre"]),
            "Val AJI": b["val_aji"],
        }
        for k, v in secim.items()
        for y, b in v.items()
    ]
    md.append(md_tablo(pd.DataFrame(vs)))
    (ayar.sonuc / "test_sonuclari.md").write_text("\n".join(md), encoding="utf-8")

    # Şekil: ana koşuda AJI'ye göre alt, orta, üst çeyrek görüntüleri
    if "watershed" in ornek_kaynak and "bilesen" in ornek_kaynak:
        ws_et, ws_aji = ornek_kaynak["watershed"]
        bil_et, bil_aji = ornek_kaynak["bilesen"]
        sira_idx = np.argsort(ws_aji)
        secilen = [sira_idx[len(sira_idx) // 4], sira_idx[len(sira_idx) // 2], sira_idx[-2]]
        ornekler = [
            {
                "ad": adlar[i],
                "goruntu": test_g[i],
                "gt": test_gt[i],
                "bilesen": bil_et[i],
                "ws": ws_et[i],
                "aji_ws": ws_aji[i],
                "aji_bil": bil_aji[i],
            }
            for i in secilen
        ]
        sekil_ciz(ayar.sonuc / "ornek_tahminler.png", ornekler)

    kilit.write_text(
        json.dumps(
            {"zaman": datetime.now().isoformat(timespec="seconds"), "kosular": list(secim)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print((ayar.sonuc / "test_sonuclari.md").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="NuSeC değerlendirme")
    grup = ap.add_mutually_exclusive_group(required=True)
    grup.add_argument("--val", action="store_true", help="Son işlemi val'de seç")
    grup.add_argument("--final", action="store_true", help="Testi bir kez ölç")
    ap.add_argument("--yeniden", action="store_true", help="Test kaydı varken yeniden ölç")
    ap.add_argument("--ayar", default=None)
    a = ap.parse_args()
    ayar = ayar_yukle(a.ayar)
    bas = time.time()
    if a.val:
        val_sec(ayar)
    else:
        final(ayar, a.yeniden)
    print(f"Süre: {(time.time() - bas) / 60:.1f} dk")


if __name__ == "__main__":
    main()
