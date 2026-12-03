"""Bir tepsi fotoğrafını düzeltir, yönünü bulur ve bölmeleri üstüne çizer.

Kullanım:
    python tools/bolme_demo.py data/ornekler/artik_001.jpg            # elle köşeler
    python tools/bolme_demo.py data/ornekler/artik_001.jpg --otomatik # otomatik tespit

Elle modda köşeler <ad>.koseler.json dosyasından okunur (yoksa önce
tools/kose_sec.py ile işaretleyin veya --otomatik kullanın).
Otomatik modda elle köşe dosyası varsa, iki sonucun köşe farkı da yazdırılır.
Çıktı ciktilar/ klasörüne yazılır.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tray_detect import otomatik_duzelt  # noqa: E402
from src.tray_template import KOK, bolmeleri_ciz, tepsiyi_duzelt  # noqa: E402


def main():
    argumanlar = [a for a in sys.argv[1:] if not a.startswith("--")]
    otomatik = "--otomatik" in sys.argv
    if not argumanlar:
        print(__doc__)
        sys.exit(1)
    yol = Path(argumanlar[0])
    goruntu = cv2.imread(str(yol))
    kose_dosyasi = yol.with_suffix(".koseler.json")
    ek = ""

    if otomatik:
        duz, _, sonuc = otomatik_duzelt(goruntu)
        t = sonuc["tespit"]
        print("Aday sayıları:", t["aday_sayisi"])
        print(f"Kazanan aday: {t['kazanan_kaynak']}, benzerlik {t['benzerlik_ilk']} -> {t['benzerlik_ince_ayar']}")
        print("Bulunan köşeler:", sonuc["koseler"])
        if kose_dosyasi.exists():
            elle = np.float32(json.loads(kose_dosyasi.read_text())["koseler"])
            fark = [float(np.min(np.linalg.norm(elle - k, axis=1))) for k in np.float32(sonuc["koseler"])]
            print("Elle işaretlenen köşelere uzaklık (px):", [round(f, 1) for f in fark])
        ek = "_otomatik"
    else:
        if not kose_dosyasi.exists():
            sys.exit(f"Köşe dosyası yok: {kose_dosyasi}\nÖnce: python tools/kose_sec.py {yol}"
                     f"\nveya: python tools/bolme_demo.py {yol} --otomatik")
        koseler = json.loads(kose_dosyasi.read_text())["koseler"]
        duz, _, sonuc = tepsiyi_duzelt(goruntu, koseler)
        print("Yön skorları (NCC):", [round(s, 3) for s in sonuc["yon_skorlari"]])
        print("İnce ayar sonrası yön skorları:", [round(s, 3) for s in sonuc["inceltilmis_yon_skorlari"]])
        print(f"Seçilen yön: {sonuc['secilen_yon']}, NCC {sonuc['ncc_once']:.3f} -> {sonuc['ncc_sonra']:.3f}")
        print("Kullanılan köşeler:", sonuc["koseler"])

    cikti_klasoru = KOK / "ciktilar"
    cikti_klasoru.mkdir(exist_ok=True)
    cv2.imwrite(str(cikti_klasoru / f"{yol.stem}{ek}_duz.jpg"), duz)
    cv2.imwrite(str(cikti_klasoru / f"{yol.stem}{ek}_bolmeler.jpg"), bolmeleri_ciz(duz))
    print(f"Çıktılar: ciktilar/{yol.stem}{ek}_duz.jpg, ciktilar/{yol.stem}{ek}_bolmeler.jpg")


if __name__ == "__main__":
    main()
