"""Komut satırı: python -m histopatoloji.mitoz <komut>

Komutlar:
  hazirla              ayrım + sızıntı denetimi + veri setleri
  egit   --deney --tohum   bir deneyi eğitir
  val    --deney --tohum   val tahmini, conf (ve bulanık w) seçimi
  final  --deney --tohum   resmî testte tek seferlik ölçüm (--yeniden ile yinelenir)
  rapor                tablolar ve şekiller
"""

from __future__ import annotations

import argparse
import json
import sys

from histopatoloji.mitoz.ayar import ayar_yukle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m histopatoloji.mitoz")
    ap.add_argument("komut", choices=["hazirla", "egit", "val", "final", "rapor"])
    ap.add_argument(
        "--ayar", default=None, help="YAML ayar dosyası (varsayılan configs/mitoz.yaml)"
    )
    ap.add_argument("--deney", default=None)
    ap.add_argument("--tohum", type=int, default=None)
    ap.add_argument("--yeniden", action="store_true", help="test sonucunu bilerek yeniden üret")
    ap.add_argument("--renkler", nargs="*", default=None, help="hazirla: renk türleri")
    a = ap.parse_args(argv)
    ayar = ayar_yukle(a.ayar)
    deney = a.deney or ayar["ana_deney"]
    tohum = a.tohum if a.tohum is not None else ayar["egitim"]["tohumlar"][0]

    if a.komut == "hazirla":
        from histopatoloji.mitoz.hazirla import hazirla

        renkler = a.renkler or sorted({d["renk"] for d in ayar["deneyler"].values()})
        ayrimlar = hazirla(ayar, renkler)
        for b, o in ayrimlar.items():
            print(f"{b}: {len(o)} görüntü, {sum(x.mitoz_sayisi for x in o)} mitoz")
    elif a.komut == "egit":
        from histopatoloji.mitoz.model import egit

        print(egit(ayar, deney, tohum))
    elif a.komut == "val":
        from histopatoloji.mitoz.degerlendir import val_sec

        print(json.dumps(val_sec(ayar, deney, tohum), indent=2, ensure_ascii=False))
    elif a.komut == "final":
        from histopatoloji.mitoz.degerlendir import TestTekrarHatasi, final

        try:
            sonuc = final(ayar, deney, tohum, yeniden=a.yeniden)
        except TestTekrarHatasi as e:
            print(f"Reddedildi: {e}", file=sys.stderr)
            return 2
        sonuc.pop("goruntu")
        print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    elif a.komut == "rapor":
        from histopatoloji.mitoz.rapor import rapor

        print(rapor(ayar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
