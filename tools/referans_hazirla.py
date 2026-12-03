"""Referans yemek görsellerini kontrol eder ve %70 referans / %30 test olarak ayırır.

Klasör yapısı (sınıf adları menü veritabanındaki kimliklerdir, ör. mercimek_corbasi):
    data/referans/<sinif>/*.jpg         -> k-NN referansı (%70)
    data/referans/<sinif>/test/*.jpg    -> yalnızca değerlendirme (%30)

Her görsel için data/kaynaklar.csv dosyasına bir satır yazılmalıdır:
    sinif,dosya,kaynak_url,lisans,not

Kullanım:
    python tools/referans_hazirla.py 2026-12-10            # günün yemekleri için durum
    python tools/referans_hazirla.py 2026-12-10 --ayir     # %30'unu test/ klasörüne taşı
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.simulate import REFERANS_KLASORU, referans_gorselleri  # noqa: E402
from src.tray_template import KOK  # noqa: E402

KAYNAKLAR = KOK / "data" / "kaynaklar.csv"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tarih")
    p.add_argument("--ayir", action="store_true", help="görsellerin %30'unu test/ klasörüne taşı")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    db = menu_mod.baglan()
    yemekler = [m for m in menu_mod.gunun_menusu(db, a.tarih) if m["kategori"] != "icecek"]
    if not yemekler:
        sys.exit(f"{a.tarih} için menü yok.")
    kayitli = set()
    if KAYNAKLAR.exists():
        with open(KAYNAKLAR, encoding="utf-8") as f:
            kayitli = {(r["sinif"], r["dosya"]) for r in csv.DictReader(f)}

    rng = np.random.default_rng(a.tohum)
    print(f"{'Yemek':<22} {'klasör':<22} {'referans':>8} {'test':>5}  kaynaksız")
    for m in yemekler:
        klasor = REFERANS_KLASORU / m["sinif"]
        klasor.mkdir(parents=True, exist_ok=True)
        ref = referans_gorselleri(m["sinif"])
        if a.ayir and ref and not referans_gorselleri(m["sinif"], ayrim="test"):
            (klasor / "test").mkdir(exist_ok=True)
            secilen = rng.choice(len(ref), size=round(0.3 * len(ref)), replace=False)
            for i in secilen:
                shutil.move(str(ref[i]), str(klasor / "test" / ref[i].name))
            ref = referans_gorselleri(m["sinif"])
        test = referans_gorselleri(m["sinif"], ayrim="test")
        kaynaksiz = [p.name for p in ref + test if (m["sinif"], p.name) not in kayitli]
        print(f"{m['ad']:<22} {m['sinif']:<22} {len(ref):>8} {len(test):>5}  {len(kaynaksiz)}")
    print("\nHedef: her yemek için 30-50 görsel (planın D bölümü). Kaynaksız görsellerin "
          f"satırlarını {KAYNAKLAR.relative_to(KOK)} dosyasına ekleyin.")


if __name__ == "__main__":
    main()
