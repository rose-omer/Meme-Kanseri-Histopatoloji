"""Model kurma ve tam görüntü çıkarımı (kayan pencere + Gauss ağırlıklı birleştirme)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

IMAGENET_ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def model_kur(ayar_model: dict, kanal_sayisi: int, agirlik_yukle: bool = True) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=ayar_model["encoder"],
        encoder_weights=ayar_model["agirliklar"] if agirlik_yukle else None,
        in_channels=3,
        classes=kanal_sayisi,
    )


def normalle(goruntu: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) -> float32 (3, H, W), ImageNet normalleştirmesi."""
    x = goruntu.astype(np.float32) / 255.0
    return ((x - IMAGENET_ORT) / IMAGENET_STD).transpose(2, 0, 1)


def konumlar(uzunluk: int, pencere: int, adim: int) -> list[int]:
    """Kenarı tam örten başlangıç noktaları; son pencere kenara dayanır."""
    if uzunluk <= pencere:
        return [0]
    nokta = list(range(0, uzunluk - pencere + 1, adim))
    if nokta[-1] != uzunluk - pencere:
        nokta.append(uzunluk - pencere)
    return nokta


def gauss_agirlik(pencere: int, sigma_oran: float = 0.25) -> np.ndarray:
    """Merkezde 1, kenarda küçük (0 değil) ağırlık."""
    eks = np.arange(pencere) - (pencere - 1) / 2
    g = np.exp(-(eks**2) / (2 * (sigma_oran * pencere) ** 2))
    w = np.outer(g, g)
    return np.maximum(w / w.max(), 1e-3).astype(np.float32)


def kayan_pencere(
    x: np.ndarray,
    tahmin_fn: Callable[[np.ndarray], np.ndarray],
    pencere: int,
    adim: int,
    batch: int = 8,
) -> np.ndarray:
    """x: (C, H, W). tahmin_fn: (B, C, p, p) -> (B, K, p, p) olasılık. Çıktı (K, H, W).

    Bütün pencereler tahmin edilir (boş yama atılmaz); örtüşen bölgeler ağırlıklı ortalanır.
    """
    _, h, w = x.shape
    if h < pencere or w < pencere:
        raise ValueError(f"Görüntü ({h}x{w}) pencereden ({pencere}) küçük")
    agirlik = gauss_agirlik(pencere)
    kutular = [(i, j) for i in konumlar(h, pencere, adim) for j in konumlar(w, pencere, adim)]
    toplam = None
    payda = np.zeros((h, w), dtype=np.float32)
    for b in range(0, len(kutular), batch):
        grup = kutular[b : b + batch]
        yamalar = np.stack([x[:, i : i + pencere, j : j + pencere] for i, j in grup])
        cikti = tahmin_fn(yamalar)
        if toplam is None:
            toplam = np.zeros((cikti.shape[1], h, w), dtype=np.float32)
        for (i, j), c in zip(grup, cikti, strict=True):
            toplam[:, i : i + pencere, j : j + pencere] += c * agirlik
            payda[i : i + pencere, j : j + pencere] += agirlik
    return toplam / payda


def torch_tahmin_fn(model: torch.nn.Module, cihaz: str = "cuda") -> Callable:
    """Modeli numpy -> numpy olasılık fonksiyonuna sarar (bf16 autocast, sigmoid)."""

    @torch.no_grad()
    def fn(yamalar: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(yamalar).to(cihaz)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cihaz == "cuda"):
            cikti = model(t)
        return torch.sigmoid(cikti.float()).cpu().numpy()

    return fn


def goruntu_tahmin(model, goruntu: np.ndarray, pencere: int, adim: int, cihaz="cuda"):
    """uint8 RGB görüntü -> (K, H, W) olasılık."""
    model.eval()
    return kayan_pencere(normalle(goruntu), torch_tahmin_fn(model, cihaz), pencere, adim)
