"""NuSeC okuma, görüntü bazlı ayrım, sızıntı denetimi ve eğitim hedefleri.

Çalıştır: `python -m histopatoloji.cekirdek.veri` -> veri doğrulama özetini yazar.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from histopatoloji.cekirdek.ayar import Ayar, ayar_yukle


class SizintiHatasi(AssertionError):  # noqa: N818
    """Train/val/test kümeleri kesişiyor."""


@dataclass
class Ornek:
    """Bir görüntü-maske çifti (yol düzeyinde)."""

    ad: str  # küme önekli tekil ad, ör. "train/00" ya da "test/image_00"
    goruntu: Path
    maske: Path


@dataclass
class Ayrim:
    train: list[Ornek]
    val: list[Ornek]
    test: list[Ornek] = field(default_factory=list)


def _kok_ad(yol: Path) -> str:
    """'00.tif.tif' -> '00'."""
    ad = yol.name
    while Path(ad).suffix.lower() in {".tif", ".tiff"}:
        ad = Path(ad).stem
    return ad


def ciftleri_listele(goruntu_dir: Path, maske_dir: Path, onek: str) -> list[Ornek]:
    """Görüntü ve maskeyi aynı dosya adıyla eşler; eksik ya da fazla dosyada hata verir."""
    goruntuler = {p.name: p for p in sorted(goruntu_dir.iterdir()) if p.is_file()}
    maskeler = {p.name: p for p in sorted(maske_dir.iterdir()) if p.is_file()}
    if set(goruntuler) != set(maskeler):
        eksik = sorted(set(goruntuler) ^ set(maskeler))
        raise ValueError(f"Görüntü-maske eşleşmiyor ({onek}): {eksik[:5]}")
    return [
        Ornek(f"{onek}/{_kok_ad(goruntuler[a])}", goruntuler[a], maskeler[a]) for a in goruntuler
    ]


def goruntu_oku(yol: Path) -> np.ndarray:
    """RGB uint8 (H, W, 3)."""
    dizi = np.array(Image.open(yol).convert("RGB"))
    return dizi.astype(np.uint8)


def maske_oku(yol: Path) -> np.ndarray:
    """Örnek etiketli maske: int32 (H, W), 0 arka plan. float32 TIFF tamsayı değil ise hata."""
    ham = np.array(Image.open(yol))
    if ham.ndim != 2:
        raise ValueError(f"Maske 2B değil: {yol} {ham.shape}")
    if not np.all(ham == np.round(ham)) or ham.min() < 0:
        raise ValueError(f"Maske tamsayı örnek etiketi değil: {yol}")
    return ham.astype(np.int32)


def piksel_ozeti(dizi: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(dizi).tobytes()).hexdigest()


def resmi_ayrim(ayar: Ayar) -> Ayrim:
    """Resmî train/test; val train'den görüntü bazlı ve tohumlu seçilir."""
    k = ayar["klasorler"]
    kok = ayar.veri_koku
    train_hepsi = ciftleri_listele(kok / k["train_goruntu"], kok / k["train_maske"], "train")
    test = ciftleri_listele(kok / k["test_goruntu"], kok / k["test_maske"], "test")
    rng = np.random.default_rng(ayar["ayrim"]["tohum"])
    sira = rng.permutation(len(train_hepsi))
    n_val = ayar["ayrim"]["val_sayisi"]
    val_idx = set(sira[:n_val].tolist())
    train = [o for i, o in enumerate(train_hepsi) if i not in val_idx]
    val = [o for i, o in enumerate(train_hepsi) if i in val_idx]
    return Ayrim(train=train, val=val, test=test)


def sizinti_denetle(
    kumeler: dict[str, list[str]], ozetler: dict[str, list[str]] | None = None
) -> None:
    """Kümeler arasında ad ya da piksel özeti kesişimi varsa SizintiHatasi verir."""
    adlar = list(kumeler)
    for i, a in enumerate(adlar):
        for b in adlar[i + 1 :]:
            ortak = set(kumeler[a]) & set(kumeler[b])
            if ortak:
                raise SizintiHatasi(f"{a} ile {b} ad kesişimi: {sorted(ortak)[:5]}")
            if ozetler is not None:
                ortak_oz = set(ozetler[a]) & set(ozetler[b])
                if ortak_oz:
                    raise SizintiHatasi(f"{a} ile {b} aynı piksel içeriği: {len(ortak_oz)} görüntü")


def ayrim_denetle(ayrim: Ayrim, piksel: bool = True) -> None:
    """Ayrımın ad ve (istenirse) piksel düzeyinde kesişmediğini doğrular."""
    kumeler = {
        "train": [o.ad.split("/", 1)[1] for o in ayrim.train],
        "val": [o.ad.split("/", 1)[1] for o in ayrim.val],
    }
    # Test adları 'image_' önekli: ad kesişimi train/val ile anlamsız; piksel özeti esastır.
    tam_adlar = {"train": [o.ad for o in ayrim.train], "val": [o.ad for o in ayrim.val]}
    tam_adlar["test"] = [o.ad for o in ayrim.test]
    sizinti_denetle(kumeler)
    ozetler = None
    if piksel:
        ozetler = {
            ad: [piksel_ozeti(goruntu_oku(o.goruntu)) for o in kume]
            for ad, kume in (("train", ayrim.train), ("val", ayrim.val), ("test", ayrim.test))
        }
    sizinti_denetle(tam_adlar, ozetler)


# --- Eğitim hedefleri -------------------------------------------------------------------------


def sinir_haritasi(etiket: np.ndarray, kalinlik: int = 2) -> np.ndarray:
    """Her örneğin iç sınır bandı (yalnız ön plan pikselleri). Bitişik çekirdekleri ayırır."""
    sinir = find_boundaries(etiket, mode="inner")
    if kalinlik > 1:
        sinir = ndi.binary_dilation(sinir, iterations=kalinlik - 1)
    return sinir & (etiket > 0)


def mesafe_haritasi(etiket: np.ndarray) -> np.ndarray:
    """Her örnekte kenara uzaklık / örnek içi en büyük uzaklık; [0, 1] float32."""
    cikti = np.zeros(etiket.shape, dtype=np.float32)
    for i, dilim in enumerate(ndi.find_objects(etiket), start=1):
        if dilim is None:
            continue
        # Kenarda sıfır mesafe için kutuyu 1 piksel genişlet.
        d = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in dilim)
        parca = etiket[d] == i
        uz = ndi.distance_transform_edt(parca)
        en = uz.max()
        if en > 0:
            cikti[d][parca] = (uz[parca] / en).astype(np.float32)
    return cikti


def hedefler(etiket: np.ndarray, kalinlik: int = 2) -> np.ndarray:
    """(3, H, W) float32: ön plan, sınır, mesafe."""
    return np.stack(
        [
            (etiket > 0).astype(np.float32),
            sinir_haritasi(etiket, kalinlik).astype(np.float32),
            mesafe_haritasi(etiket),
        ]
    )


# --- Veri doğrulama -------------------------------------------------------------------------


def dogrula(ayar: Ayar) -> dict:
    """Boyut, tür, örnek sayısı, eşleşme ve kesişim özetini döndürür."""
    ayrim = resmi_ayrim(ayar)
    rapor: dict = {"veri_koku": str(ayar.veri_koku), "kumeler": {}}
    for ad, kume in (("train", ayrim.train), ("val", ayrim.val), ("test", ayrim.test)):
        sayilar, boyutlar, onplan, bitisik_oran = [], set(), [], []
        for o in kume:
            g = goruntu_oku(o.goruntu)
            m = maske_oku(o.maske)
            if g.shape[:2] != m.shape:
                raise ValueError(f"Boyut uyuşmuyor: {o.ad} {g.shape} {m.shape}")
            boyutlar.add(f"{g.shape[0]}x{g.shape[1]}")
            n = len(np.unique(m)) - 1
            sayilar.append(n)
            onplan.append(float((m > 0).mean()))
            # İkili maskenin bağlı bileşen sayısı / gerçek örnek sayısı: bitişiklik ölçüsü.
            _, n_bilesen = ndi.label(m > 0, structure=np.ones((3, 3)))
            bitisik_oran.append(1 - n_bilesen / max(n, 1))
        rapor["kumeler"][ad] = {
            "goruntu": len(kume),
            "boyutlar": sorted(boyutlar),
            "ornek_toplam": int(np.sum(sayilar)),
            "ornek_goruntu_basina_ort": round(float(np.mean(sayilar)), 1),
            "ornek_min": int(np.min(sayilar)),
            "ornek_max": int(np.max(sayilar)),
            "onplan_orani_ort": round(float(np.mean(onplan)), 3),
            "ikili_baglanti_ile_kaybolan_ornek_orani": round(float(np.mean(bitisik_oran)), 3),
        }
    ornek_g = goruntu_oku(ayrim.train[0].goruntu)
    ornek_m = np.array(Image.open(ayrim.train[0].maske))
    rapor["tur"] = {"goruntu": str(ornek_g.dtype), "maske_dosya": str(ornek_m.dtype)}
    ayrim_denetle(ayrim, piksel=True)
    rapor["sizinti_denetimi"] = "geçti (ad ve piksel özeti kesişimi yok)"
    rapor["val_adlari"] = [o.ad for o in ayrim.val]
    return rapor


def main() -> None:
    ayar = ayar_yukle()
    rapor = dogrula(ayar)
    ayar.sonuc.mkdir(parents=True, exist_ok=True)
    yol = ayar.sonuc / "veri_dogrulama.json"
    yol.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
