"""Etiketli dolu bölmelerden her yemeğin tam porsiyon alanını ölçer (data/tepsi/tam_porsiyon.json).

Kalan yüzdenin paydası "o yemeğin tam porsiyonunun kapladığı alan"dır. Bir bölme hiçbir zaman
tamamen dolmaz ve her yemek farklı yayılır (şnitzel bölmenin yarısını, fasulye %80'ini kaplar);
bu yüzden oran yemek başına ölçülür. Piccoli vd. (2026) aynı fikri kütle için kullanır:
kütle = alan x yemeğe özgü katsayı, katsayı birkaç dolu tepsiden öğrenilir.

Girdi: data/gercek/etiketler.csv içinde doluluk = "dolu" olan bölmeler (varsayılan: yalnızca eğitim
ayrımı; test tepsileri tools/kalan_degerlendir.py ile ölçüm için ayrılır). Bir bölmede iki yemek varsa
("snitzel+patates_puresi") alan baskın olana (ilk yazılana) sayılır.

Her yemek için:
    oran = dolu bölmelerdeki (yemek pikseli / bölme pikseli) değerlerinin medyanı
    oran < --min-oran ise yemek "olculemeyen" listesine girer: bölütme bu yemeği çelikten
    ayıramıyor (pilav, yoğurt, açık renkli çorba) ve kalan yalnızca doluluk seviyesinden hesaplanır.
Ayrıca "kismen_yuzde": ölçülebilen yemeklerin "kısmen" etiketli bölmelerinde kalan yüzdenin medyanı;
ölçülemeyen yemeklerde "az yenmiş" seviyesinin karşılığı olarak kullanılır (src.kalan).

Kullanım:
    python tools/tam_porsiyon.py              # eğitim ayrımı
    python tools/tam_porsiyon.py --hepsi      # test tepsileri de (ölçüm yapılmayacaksa)
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.kalan import KISMEN_VARSAYILAN  # noqa: E402
from src.segment import TAM_PORSIYON_YOLU  # noqa: E402
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from tools.gercek_karsilastir import ETIKETLER, YEMEK_DISI, tepsi_hazirla  # noqa: E402


def etiketli_bolmeler(ayrimlar, seviyeler=("dolu", "kismen")):
    """[(foto, bolme, yemek, seviye)]: yemekli ve doluluğu etiketli bölmeler."""
    with open(ETIKETLER, encoding="utf-8", newline="") as f:
        return [(r["foto"], r["bolme"], r["sinif"].split("+")[0], r["doluluk"])
                for r in csv.DictReader(f)
                if r["ayrim"] in ayrimlar and r.get("doluluk") in seviyeler and r["sinif"] not in YEMEK_DISI]


def alan_oranlari(satirlar, bilgi=None, sablon=None, yazdir=True):
    """Her satır için bölütmenin bulduğu yemek alanının bölme alanına oranı."""
    bilgi = bilgi or bolmeleri_yukle()
    sablon = sablonu_yukle() if sablon is None else sablon
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    fotolar = defaultdict(list)
    for s in satirlar:
        fotolar[s[0]].append(s)
    sonuc = []
    for foto, ss in fotolar.items():
        _, _, maskeler = tepsi_hazirla(KOK / foto, bilgi, sablon)
        if maskeler is None:
            print("okunamadı:", foto)
            continue
        for foto_, bolme, yemek, seviye in ss:
            oran = float((maskeler[bolme] > 0).sum() / (bolmeler[bolme] > 0).sum())
            sonuc.append({"foto": foto_, "bolme": bolme, "yemek": yemek, "seviye": seviye, "oran": oran})
            if yazdir:
                print(f"  {Path(foto_).name:26s} {bolme:13s} {yemek:22s} {seviye:7s} alan={oran:.2f}")
    return sonuc


def hesapla(olcumler, min_oran=0.30):
    dolu = defaultdict(list)
    bolme_dolu = defaultdict(list)
    for o in olcumler:
        if o["seviye"] == "dolu":
            dolu[o["yemek"]].append(o["oran"])
            bolme_dolu[o["bolme"]].append(o["oran"])
    yemekler, olculemeyen, adet = {}, [], {}
    for y, v in sorted(dolu.items()):
        m = float(np.median(v))
        adet[y] = len(v)
        if m >= min_oran:
            yemekler[y] = round(m, 3)
        else:
            olculemeyen.append(y)
    kismen = [min(100.0, 100.0 * o["oran"] / yemekler[o["yemek"]])
              for o in olcumler if o["seviye"] == "kismen" and o["yemek"] in yemekler and o["oran"] > 0]
    return {
        "aciklama": "Tam porsiyonun bölme alanına oranı (yemek başına, dolu bölmelerin medyanı). "
                    "tools/tam_porsiyon.py ile üretildi.",
        "varsayilan_oran": 0.85,
        "min_oran": min_oran,
        "yemekler": yemekler,
        "olculemeyen": olculemeyen,
        "ornek_sayisi": adet,
        "bolmeler": {b: round(float(np.median(v)), 3) for b, v in sorted(bolme_dolu.items())
                     if np.median(v) >= min_oran},
        "kismen_yuzde": round(float(np.median(kismen)), 1) if kismen else KISMEN_VARSAYILAN,
        "kismen_ornek_sayisi": len(kismen),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hepsi", action="store_true", help="test ayrımını da kullan")
    p.add_argument("--min-oran", type=float, default=0.30)
    a = p.parse_args()
    ayrimlar = {"egitim", "test"} if a.hepsi else {"egitim"}
    olcumler = alan_oranlari(etiketli_bolmeler(ayrimlar))
    sonuc = hesapla(olcumler, a.min_oran)
    TAM_PORSIYON_YOLU.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nYazıldı:", TAM_PORSIYON_YOLU.relative_to(KOK))
    print("Ölçülebilen:", sonuc["yemekler"])
    print("Ölçülemeyen (yalnızca seviye):", sonuc["olculemeyen"])
    print(f"Kısmen yenmiş bölmelerin tipik kalanı: %{sonuc['kismen_yuzde']} ({sonuc['kismen_ornek_sayisi']} bölme)")


if __name__ == "__main__":
    main()
