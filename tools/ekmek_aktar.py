"""Kerem_Ekmek_Corba.zip paketini yerleştirir: ekmek yakın planları (açık ve paketli) eğitime, kontrol görselleri teste.

- 01_Tekli/train/ekmek -> data/referans/ekmek/ ve data/yolo_veri/train/ekmek/ (--tekrar kopya; küçük yuvarlak ve paketli
  ekmek eğitimde az olduğu için).
- 01_Tekli/val/ekmek, bütün çorbalar ve 03_Kontrol/tekli.jpg -> data/ekmek_testi/ (eğitime hiç girmez; tools/ekmek_testi.py).
  Çorbaların türü pakette yazmıyor ve bizim çorbalarımız türlerine göre ayrı: bu yüzden eğitime konmaz, yalnızca
  "çorbaya ekmek deniyor mu" kontrolünde kullanılır.
- 02_Tabldot (tam tepsi) kullanılmaz: birden çok yemek var, kutu etiketi yok; modelimiz görüntüye tek yemek adı verir.
Eldeki görsellerin kopyaları (dHash, eşik 4) eğitime alınmaz. Tekrar çalıştırılabilir.

Kullanım: python tools/ekmek_aktar.py --kaynak ../Downloads/Kerem_Ekmek_Corba.zip
"""
import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402
from tools.kopya_temizle import fark_karmasi  # noqa: E402
from tools.yeni_gorsel_aktar import EGITIM, ESIK, KAYNAKLAR, ONBELLEK, mevcut_karmalar, uzaklik  # noqa: E402

TEST = KOK / "data" / "ekmek_testi"
KLASOR = "Kerem_Ekmek_Corba/"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kaynak", required=True)
    p.add_argument("--tekrar", type=int, default=3)
    a = p.parse_args()
    z = zipfile.ZipFile(a.kaynak)
    bilgi = {r["dosya"]: r for r in csv.DictReader(
        io.StringIO(z.read(KLASOR + "Kaynaklar/gorseller.csv").decode("utf-8-sig"), newline=""))}
    onbellek = json.loads(ONBELLEK.read_text(encoding="utf-8")) if ONBELLEK.exists() else {}
    eski, _ = mevcut_karmalar(onbellek, 0)
    dizi = np.array([h for h in eski.values()], np.uint64)
    ham = KAYNAKLAR.read_bytes().decode("utf-8")
    ayrac = "\r\n" if "\r\n" in ham else "\n"
    kayitli = {tuple(r[:2]) for r in csv.reader(io.StringIO(ham, newline="")) if len(r) >= 2}
    tampon, sayi = io.StringIO(), Counter()
    yazici = csv.writer(tampon, lineterminator=ayrac)
    for uye in sorted(z.namelist()):
        yol = uye[len(KLASOR):]
        if not yol.lower().endswith(".jpg") or not yol.startswith(("01_Tekli/", "03_Kontrol/tekli")):
            continue
        g = cv2.imdecode(np.frombuffer(z.read(uye), np.uint8), cv2.IMREAD_COLOR)
        if max(g.shape[:2]) > 640:
            s = 640 / max(g.shape[:2])
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gri = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        kopya = min(uzaklik(fark_karmasi(x), dizi).min() for x in (gri, gri[:, ::-1].copy())) <= ESIK
        ad = f"yeni_ekmekcorba_{Path(yol).stem}.jpg"
        if yol.startswith("01_Tekli/train/ekmek/"):
            if kopya:
                sayi["eğitim: eldekinin kopyası, atlandı"] += 1
                continue
            hedefler = [REFERANS_KLASORU / "ekmek" / ad] + [EGITIM / "ekmek" / f"ref_{Path(ad).stem}_k{k}.jpg" for k in range(a.tekrar)]
            sayi["eğitim: ekmek"] += 1
        else:
            tur = "kontrol" if yol.startswith("03") else "corba" if "/corba/" in yol else "ekmek"
            if kopya and tur == "ekmek":
                sayi["test: eğitimdekinin kopyası, atlandı"] += 1
                continue
            hedefler = [TEST / tur / ad]
            sayi[f"test: {tur}"] += 1
        for h in hedefler:
            h.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(h))
        b = bilgi.get(yol, {})
        if yol.startswith("01_Tekli/train/ekmek/") and ("ekmek", ad) not in kayitli:
            yazici.writerow(["ekmek", ad, b.get("kaynak_sayfasi", ""), b.get("lisans_durumu", ""), f"Kerem_Ekmek_Corba.zip {yol}"])
    if tampon.getvalue():
        KAYNAKLAR.write_bytes(((ham if ham.endswith(ayrac) else ham + ayrac) + tampon.getvalue()).encode("utf-8"))
    print(dict(sayi))


if __name__ == "__main__":
    main()
