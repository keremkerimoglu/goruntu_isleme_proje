"""Ekmek-çorba karışıklığını ölçer (data/ekmek_testi/, eğitimde kullanılmayan görseller; tools/ekmek_aktar.py ayırır).

Sayılanlar: ekmeğe "ekmek" denmesi, ekmeğe herhangi bir çorba denmesi, çorbaya herhangi bir çorba denmesi, çorbaya ekmek denmesi.
Kullanım: python tools/ekmek_testi.py [--model v7=... --model v8=...]     Çıktı: ciktilar/ekmek_testi.md
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tray_template import KOK  # noqa: E402
from src.yolo import YoloSiniflandirici  # noqa: E402
from tools.gercek_karsilastir import varsayilan_modeller  # noqa: E402

TEST = KOK / "data" / "ekmek_testi"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", default=[], help="AD=YOL")
    a = p.parse_args()
    yollar = dict(m.split("=", 1) for m in a.model) or dict(list(varsayilan_modeller().items())[-2:])
    if not TEST.exists():
        sys.exit("data/ekmek_testi yok: önce tools/ekmek_aktar.py")
    gruplar = {"Açık ekmek": [f for f in sorted((TEST / "ekmek").glob("*.jpg")) if "_paketli" not in f.name],
               "Paketli ekmek": sorted((TEST / "ekmek").glob("*_paketli*.jpg")),
               "Kontrol (bizim paketli ekmek)": sorted((TEST / "kontrol").glob("*.jpg")),
               "Çorba": sorted((TEST / "corba").glob("*.jpg"))}
    md = ["# Ekmek testi", "", "Eğitimde kullanılmayan görseller. Kontrol fotoğrafı bağımsız değildir: aynı çekimin öbür kareleri eğitimdedir.", "",
          "| Model | Görsel | Sayı | \"ekmek\" dedi | Bir çorba dedi |", "|---|---|---|---|---|"]
    for ad, yol in yollar.items():
        m = YoloSiniflandirici(yol)
        for grup, dosyalar in gruplar.items():
            t = []
            for f in dosyalar:
                o = m.olasiliklar(cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR))
                t.append(max(o, key=o.get))
            e, c = t.count("ekmek"), sum(x.endswith("_corbasi") for x in t)
            md.append(f"| {ad} | {grup} | {len(t)} | {e} | {c} |")
            print(f"{ad} {grup}: {len(t)} görsel, ekmek {e}, çorba {c}")
    (KOK / "ciktilar" / "ekmek_testi.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
