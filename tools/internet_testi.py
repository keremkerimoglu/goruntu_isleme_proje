"""Modelleri internet testinde (data/internet_test/<sinif>/, eğitimde hiç kullanılmayan görseller) karşılaştırır.

Bu görselleri tools/yeni_gorsel_aktar.py ayırır. Ölçülen: tek yemekli fotoğrafta ilk tahmin (top-1) ve ilk 5 tahmin
(top-5) doğruluğu, boş bölme sınıfı çıkarılarak. Yemekhane tepsilerindeki başarı ayrıca tools/gercek_karsilastir.py ile ölçülür.

Kullanım:
    python tools/internet_testi.py          # ciktilar/eski altındaki son arşiv ve şu anki model
    python tools/internet_testi.py --model v6=ciktilar/eski/v6_.../model/yemek_yolo_cls.onnx --model v7=models/yemek_yolo_cls.onnx
Çıktı: ciktilar/internet_testi.md
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tray_template import KOK  # noqa: E402
from src.yolo import BOS_SINIF, YoloSiniflandirici  # noqa: E402
from tools.gercek_karsilastir import varsayilan_modeller  # noqa: E402

TEST = KOK / "data" / "internet_test"
TABLO = KOK / "ciktilar" / "internet_testi.md"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", default=[], help="AD=YOL (birden çok verilebilir)")
    a = p.parse_args()
    yollar = dict(m.split("=", 1) for m in a.model) or dict(list(varsayilan_modeller().items())[-2:])
    dosyalar = sorted(TEST.glob("*/*.jpg"))
    if not dosyalar:
        sys.exit("data/internet_test boş: önce tools/yeni_gorsel_aktar.py")
    modeller = {ad: YoloSiniflandirici(yol) for ad, yol in yollar.items()}
    ilk1, ilk5 = ({ad: defaultdict(int) for ad in modeller} for _ in range(2))
    sayi = defaultdict(int)
    for f in dosyalar:
        g, sinif = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR), f.parent.name
        sayi[sinif] += 1
        for ad, m in modeller.items():
            o = m.olasiliklar(g)
            o.pop(BOS_SINIF, None)
            sirali = sorted(o, key=o.get, reverse=True)[:5]
            ilk1[ad][sinif] += sirali[0] == sinif
            ilk5[ad][sinif] += sinif in sirali
    n = len(dosyalar)
    md = [f"# İnternet testi ({n} görsel, {len(sayi)} yemek)", "", "Eğitimde kullanılmayan, tek yemekli internet fotoğrafları.", "",
          "| Model | İlk tahmin doğru | İlk 5'te |", "|---|---|---|"]
    for ad in modeller:
        t1, t5 = sum(ilk1[ad].values()), sum(ilk5[ad].values())
        md.append(f"| {ad} | %{100 * t1 / n:.1f} ({t1}/{n}) | %{100 * t5 / n:.1f} ({t5}/{n}) |")
        print(f"{ad}: ilk tahmin %{100 * t1 / n:.1f} ({t1}/{n}), ilk 5 %{100 * t5 / n:.1f} ({t5}/{n})")
    md += ["", "Yemek başına ilk tahmin:", "", "| Yemek | " + " | ".join(modeller) + " |", "|---|" + "---|" * len(modeller)]
    md += [f"| {s} | " + " | ".join(f"{ilk1[ad][s]}/{sayi[s]}" for ad in modeller) + " |" for s in sorted(sayi)]
    TABLO.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Tablo: {TABLO.relative_to(KOK)}")


if __name__ == "__main__":
    main()
