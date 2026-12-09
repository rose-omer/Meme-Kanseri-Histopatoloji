"""U-Net (ResNet34) eğitimi. Model seçimi val AJI ile (sabit varsayılan son işlem).

Çalıştır: `python -m histopatoloji.cekirdek.egit --deney tam --tohum 42`
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time

import numpy as np
import torch
from torch.nn import functional as fn

from histopatoloji.cekirdek.ayar import Ayar, ayar_yukle
from histopatoloji.cekirdek.cikarim import IMAGENET_ORT, IMAGENET_STD, goruntu_tahmin, model_kur
from histopatoloji.cekirdek.kaynak import KaynakYetersiz, bos_ram_gb, gpu_kilidi, kapi_denetle
from histopatoloji.cekirdek.metrikler import goruntu_sayilari, ozetle
from histopatoloji.cekirdek.sonislem import sonisle
from histopatoloji.cekirdek.veri import (
    ayrim_denetle,
    goruntu_oku,
    hedefler,
    maske_oku,
    resmi_ayrim,
)


def tohum_ayarla(tohum: int) -> None:
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)


def kosu_adi(deney: str, tohum: int) -> str:
    return f"{deney}_t{tohum}"


class YamaOrnekleyici:
    """Train görüntülerinden örtüşmeli rastgele yamalar; artırma GPU'da, ayrımdan SONRA."""

    def __init__(self, goruntuler, hedef_listesi, yama, batch, renk, rng, cihaz="cuda"):
        self.g = goruntuler  # list[(H, W, 3) uint8]
        self.h = hedef_listesi  # list[(K, H, W) float16]
        self.yama, self.batch, self.renk, self.rng, self.cihaz = yama, batch, renk, rng, cihaz
        self.ort = torch.tensor(IMAGENET_ORT, device=cihaz).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=cihaz).view(1, 3, 1, 1)

    def __call__(self):
        xs, ys = [], []
        for _ in range(self.batch):
            k = self.rng.integers(len(self.g))
            h, w = self.g[k].shape[:2]
            i = self.rng.integers(0, h - self.yama + 1)
            j = self.rng.integers(0, w - self.yama + 1)
            xs.append(self.g[k][i : i + self.yama, j : j + self.yama])
            ys.append(self.h[k][:, i : i + self.yama, j : j + self.yama])
        x = torch.from_numpy(np.stack(xs)).to(self.cihaz).permute(0, 3, 1, 2).float() / 255
        y = torch.from_numpy(np.stack(ys)).to(self.cihaz).float()
        # Geometrik: rot90 + yatay çevirme (8 dihedral durum), görüntü ve hedefe aynı
        xl, yl = [], []
        for b in range(self.batch):
            r = int(self.rng.integers(4))
            cevir = bool(self.rng.integers(2))
            xb, yb = torch.rot90(x[b], r, (1, 2)), torch.rot90(y[b], r, (1, 2))
            if cevir:
                xb, yb = xb.flip(2), yb.flip(2)
            xl.append(xb)
            yl.append(yb)
        x, y = torch.stack(xl), torch.stack(yl)
        # Hafif renk: parlaklık, kontrast, kanal kazancı (yalnız görüntü)
        r = self.renk
        n = self.batch
        parl = torch.empty(n, 1, 1, 1, device=self.cihaz).uniform_(-r["parlaklik"], r["parlaklik"])
        kont = torch.empty(n, 1, 1, 1, device=self.cihaz).uniform_(
            1 - r["kontrast"], 1 + r["kontrast"]
        )
        kaz = torch.empty(n, 3, 1, 1, device=self.cihaz).uniform_(
            1 - r["kanal_kazanc"], 1 + r["kanal_kazanc"]
        )
        ort = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - ort) * kont + ort + parl) * kaz
        x = x.clamp(0, 1)
        return (x - self.ort) / self.std, y


def dice_kaybi(logit: torch.Tensor, hedef: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logit)
    kes = (p * hedef).sum()
    return 1 - (2 * kes + eps) / (p.sum() + hedef.sum() + eps)


def kayip(cikti: torch.Tensor, y: torch.Tensor, kanallar: list[str], mesafe_agirlik: float):
    toplam = 0.0
    for c, ad in enumerate(kanallar):
        if ad == "mesafe":
            toplam = toplam + mesafe_agirlik * fn.mse_loss(torch.sigmoid(cikti[:, c]), y[:, c])
        else:
            toplam = toplam + fn.binary_cross_entropy_with_logits(cikti[:, c], y[:, c])
            toplam = toplam + dice_kaybi(cikti[:, c], y[:, c])
    return toplam


def hedef_sec(tum: np.ndarray, kanallar: list[str]) -> np.ndarray:
    sira = {"onplan": 0, "sinir": 1, "mesafe": 2}
    return tum[[sira[k] for k in kanallar]]


def val_olc(model, val_goruntu, val_gt, ayar: Ayar, yontem: str, parametre: dict) -> dict:
    p = ayar["cikarim"]
    sayilar = []
    for g, gt in zip(val_goruntu, val_gt, strict=True):
        olas = goruntu_tahmin(model, g, p["pencere"], p["adim"])
        sayilar.append(goruntu_sayilari(gt, sonisle(olas, yontem, parametre)))
    return ozetle(sayilar)


def egit(ayar: Ayar, deney: str, tohum: int, iterasyon: int | None = None) -> dict:
    d = ayar.deney(deney)
    e = ayar["egitim"]
    kanallar = d["kanallar"]
    yontem = d["sonislem"]
    parametre = ayar["varsayilan_sonislem"][yontem]
    iterasyon = iterasyon or e["iterasyon"]
    kapi = ayar["kaynak_kapisi"]

    ayrim = resmi_ayrim(ayar)
    ayrim_denetle(ayrim, piksel=True)  # önce ayır, sonra artır
    train_g = [goruntu_oku(o.goruntu) for o in ayrim.train]
    kal = ayar["hedef"]["sinir_kalinlik"]
    train_h = [
        hedef_sec(hedefler(maske_oku(o.maske), kal), kanallar).astype(np.float16)
        for o in ayrim.train
    ]
    val_g = [goruntu_oku(o.goruntu) for o in ayrim.val]
    val_gt = [maske_oku(o.maske) for o in ayrim.val]

    kosu = ayar.calisma / kosu_adi(deney, tohum)
    kosu.mkdir(parents=True, exist_ok=True)
    tohum_ayarla(tohum)
    torch.backends.cudnn.benchmark = True
    model = model_kur(ayar["model"], len(kanallar)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=e["lr"], weight_decay=e["agirlik_curume"])
    isinma = 100
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / isinma) * 0.5 * (1 + np.cos(np.pi * min(s, iterasyon) / iterasyon))
        ),
    )
    ornekle = YamaOrnekleyici(
        train_g, train_h, e["yama"], e["batch"], e["renk"], np.random.default_rng(tohum)
    )

    gunluk = []
    en_iyi = {"val_aji": -1.0, "iterasyon": 0}
    baslangic = time.time()
    kayip_top, n = 0.0, 0
    for it in range(1, iterasyon + 1):
        model.train()
        x, y = ornekle()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            cikti = model(x)
        loss = kayip(cikti.float(), y, kanallar, e["mesafe_agirlik"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        plan.step()
        kayip_top += loss.item()
        n += 1
        if it % 50 == 0 and bos_ram_gb() < kapi["bos_ram_gb_durdur"]:
            raise KaynakYetersiz(f"Boş RAM {bos_ram_gb():.1f} GB; eğitim durduruldu")
        if it % e["val_her"] == 0 or it == iterasyon:
            m = val_olc(model, val_g, val_gt, ayar, yontem, parametre)
            satir = {
                "iterasyon": it,
                "kayip": round(kayip_top / n, 4),
                "val_dice": round(m["dice_veriseti"], 4),
                "val_aji": round(m["aji_veriseti"], 4),
                "val_pq": round(m["pq_veriseti"], 4),
                "sure_sn": round(time.time() - baslangic, 1),
            }
            gunluk.append(satir)
            print(json.dumps(satir), flush=True)
            kayip_top, n = 0.0, 0
            if m["aji_veriseti"] > en_iyi["val_aji"]:
                en_iyi = {"val_aji": m["aji_veriseti"], "iterasyon": it}
                torch.save(
                    {"model": model.state_dict(), "kanallar": kanallar, "iterasyon": it},
                    kosu / "en_iyi.pt",
                )

    ozet = {
        "deney": deney,
        "tohum": tohum,
        "iterasyon": iterasyon,
        "en_iyi_iterasyon": en_iyi["iterasyon"],
        "en_iyi_val_aji": round(en_iyi["val_aji"], 4),
        "egitim_suresi_dk": round((time.time() - baslangic) / 60, 1),
        "en_yuksek_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "val_adlari": [o.ad for o in ayrim.val],
    }
    (kosu / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), "utf-8")
    hedef_dir = ayar.sonuc / "egitim"
    hedef_dir.mkdir(parents=True, exist_ok=True)
    with open(hedef_dir / f"{kosu_adi(deney, tohum)}.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=list(gunluk[0]))
        yazici.writeheader()
        yazici.writerows(gunluk)
    (hedef_dir / f"{kosu_adi(deney, tohum)}.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), "utf-8"
    )
    return ozet


def main() -> None:
    ap = argparse.ArgumentParser(description="NuSeC U-Net eğitimi")
    ap.add_argument("--deney", required=True)
    ap.add_argument("--tohum", type=int, required=True)
    ap.add_argument("--iterasyon", type=int, default=None, help="Kısa deneme için")
    ap.add_argument("--ayar", default=None)
    a = ap.parse_args()
    ayar = ayar_yukle(a.ayar)
    kapi = ayar["kaynak_kapisi"]
    with gpu_kilidi(ayar.gpu_kilidi, kapi["kilit_bekleme_sn"]):
        print("Kaynak:", kapi_denetle(kapi), flush=True)
        ozet = egit(ayar, a.deney, a.tohum, a.iterasyon)
    print(json.dumps(ozet, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
