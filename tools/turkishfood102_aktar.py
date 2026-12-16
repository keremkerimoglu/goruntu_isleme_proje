"""TurkishCuisineNet (Kaggle) içindeki TurkishFood102 setinden menüdeki yemekleri data/referans/ altına aktarır.

TurkishFood102: 102 Türk yemeği, sınıf başına ~300-500 görsel (CC BY 4.0).
Kaynak: https://www.kaggle.com/datasets/bingolo/turkishcuisinenet
Kaynak gösterimi: Bingöl, Ö. (2025). Classification of Turkish cuisine food images
using transformer-based deep learning models. Gümüşhane Üniversitesi Fen Bilimleri
Dergisi, 15(2), 545-562. https://doi.org/10.17714/gumusfenbil.1666480

Zip'i açmaya gerek yoktur: script görselleri doğrudan zip'in içinden okur
(46 bin dosyayı diske çıkarmak çok uzun sürer). Çıkarılmış klasör de verilebilir.

Kullanım:
    python tools/turkishfood102_aktar.py --kaynak "C:/Users/<ad>/Downloads/archive.zip"
    python tools/turkishfood102_aktar.py --kaynak harici_veri/TurkishCuisineNet --adet 80
    python tools/turkishfood102_aktar.py --kaynak ".../archive.zip" --hepsi   # menüde olmayanlar da

--hepsi verilmezse yalnızca Aralık menüsündeki yemekler alınır. --hepsi ile setteki
diğer yemekler de kendi adlarıyla (tire yerine alt çizgi) ayrı sınıf olarak eklenir;
böylece model menüyü bilmeden, çok daha fazla yemek arasından karar vermeyi öğrenir.

Her menü yemeği için en fazla --adet görsel (varsayılan 50) şu adla kaydedilir:
    data/referans/<menu_sinifi>/tf102_<setteki_sinif>_<dosya>
Her görsel için data/kaynaklar.csv dosyasına bir satır eklenir. Script tekrar
çalıştırılırsa var olan dosyaları atlar. tools/kopya_temizle.py'nin yakın-kopya diye
harici_veri/kopyalar/ altına aldığı görseller geri getirilmez, yerine sıradaki görsel seçilir.
"""
import argparse
import csv
import sys
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402

VERI_SETI_URL = "https://www.kaggle.com/datasets/bingolo/turkishcuisinenet"
LISANS = "CC BY 4.0"
KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
KOPYA_KLASORU = KOK / "harici_veri" / "kopyalar"      # kopya_temizle.py'nin kenara aldıkları
KAYNAK_ALANLARI = ["sinif", "dosya", "kaynak_url", "lisans", "not"]
UZANTILAR = {".jpg", ".jpeg", ".png", ".webp"}

# TurkishFood102 sınıfı -> Aralık menüsündeki sınıf kimliği.
# Birebir aynı olmayan eşleşmeler (en yakın sınıf) yorumda belirtilmiştir.
# Ispanak, kuru fasulye ve pirinç pilavı burada yok: onlar için TurkishFoods-25'ten
# zaten 50'şer görsel var (tools/turkishfoods_aktar.py); sınıflar dengeli kalsın diye.
ESLEME = {
    "bulgur-pilavi": "bulgur_pilavi",
    "kemal-pasa-tatlisi": "kemalpasa_tatlisi",
    "sulu-nohut-yemegi": "nohut",
    "tursu": "tursu",
    "mercimek-corbasi": "mercimek_corbasi",
    "salcali-makarna": "makarna",            # yemekhane makarnası genelde salçalı
    "sutlac": "sutlac",
    "yogurt": "yogurt",
    "sehriye-corbasi": "sehriye_corbasi",
    "coban-salatasi": "salata",              # en yakın sınıf
    "yayla-corbasi": "yayla_corbasi",
    "tarhana-corbasi": "tarhana_corbasi",
    "tavuk-sote": "tavuk_sote",
    "pirasa": "pirasa",
    "tas-kebabi": "tas_kebabi",
    "sulu-bezelye-yemegi": "kiymali_bezelye",  # en yakın sınıf
    "doner": "tavuk_doner",                    # sette et/tavuk döner ayrımı yok
    "elma": "meyve",                           # meyve = birkaç meyvenin birleşimi
    "portakal": "meyve",
    "muz": "meyve",
    "armut": "meyve",
}


# Menüdeki yemeklere karşılık gelen ama görselleri TurkishFoods-25'ten alınan sınıflar.
MENU_TF25_DEN = {"ispanak-yemegi", "sulu-kuru-fasulye-yemegi", "pilav"}
# Meyveler tepside tek bir "meyve" sınıfı olarak ele alınır (ESLEME'deki 4 meyve);
# diğer meyveler ayrı sınıf yapılmaz, yoksa "meyve" ile karışırlar.
MEYVELER = {"elma", "portakal", "muz", "armut", "cilek", "erik", "kavun", "kayisi", "mango", "kiraz",
            "uzum", "seftali", "avokado", "kivi", "karpuz", "nar", "incir"}


def tum_esleme(set_siniflari):
    """ESLEME + setteki diğer tüm yemekler (kendi adlarıyla)."""
    esleme = dict(ESLEME)
    for s in set_siniflari:
        if s not in esleme and s not in MENU_TF25_DEN and s not in MEYVELER:
            esleme[s] = s.replace("-", "_")
    return esleme


class Kaynak:
    """Zip dosyası ya da çıkarılmış klasör; görselleri .../<sinif>/<dosya> olarak listeler."""

    def __init__(self, yol):
        self.yol = Path(yol)
        self.zip = zipfile.ZipFile(self.yol) if self.yol.is_file() else None

    def gorseller(self):
        """{setteki_sinif: [(anahtar, dosya_adi), ...]} — yalnızca TurkishFood102 altı."""
        sonuc = defaultdict(list)
        if self.zip:
            adlar = (i.filename for i in self.zip.infolist() if not i.is_dir())
        else:
            adlar = (p.relative_to(self.yol).as_posix() for p in self.yol.rglob("*") if p.is_file())
        for ad in adlar:
            parcalar = ad.split("/")
            if "TurkishFood102" not in parcalar or len(parcalar) < 3 or parcalar[-3] != "images":
                continue
            if Path(parcalar[-1]).suffix.lower() in UZANTILAR:
                sonuc[parcalar[-2]].append((ad, parcalar[-1]))
        return sonuc

    def oku(self, anahtar):
        return self.zip.read(anahtar) if self.zip else (self.yol / anahtar).read_bytes()


def kayitli_kaynaklar():
    if not KAYNAKLAR.exists():
        return set()
    with open(KAYNAKLAR, encoding="utf-8") as f:
        return {(r["sinif"], r["dosya"]) for r in csv.DictReader(f)}


def kaynak_satirlari_ekle(satirlar):
    if not satirlar:
        return
    baslik_gerekli = not KAYNAKLAR.exists() or KAYNAKLAR.stat().st_size == 0
    with open(KAYNAKLAR, "a", encoding="utf-8", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=KAYNAK_ALANLARI)
        if baslik_gerekli:
            yazici.writeheader()
        yazici.writerows(satirlar)


def dosya_adi(set_sinifi, ad):
    return f"tf102_{set_sinifi}_{Path(ad).stem}{Path(ad).suffix.lower()}"


def aktar(kaynak, adet, tohum=0, hedef_klasor=REFERANS_KLASORU, esleme=ESLEME):
    """Dönüş: ({menu_sinifi: kaydedilen}, [sette bulunamayan setteki sınıflar], [kaynak satırları])"""
    gorseller = kaynak.gorseller()
    eksik = sorted(s for s in esleme if s not in gorseller)
    menuye_gore = defaultdict(list)
    for set_sinifi, menu_sinifi in esleme.items():
        for anahtar, ad in sorted(gorseller.get(set_sinifi, [])):
            menuye_gore[menu_sinifi].append((set_sinifi, anahtar, ad))

    kayitli = kayitli_kaynaklar()
    ozet, satirlar = {}, []
    for menu_sinifi, adaylar in sorted(menuye_gore.items()):
        klasor = Path(hedef_klasor) / menu_sinifi
        klasor.mkdir(parents=True, exist_ok=True)
        # Her yemeğin seçimi kendi adından türetilen tohumla yapılır; böylece hangi
        # sınıfların birlikte aktarıldığından bağımsız olarak hep aynı görseller seçilir.
        rng = np.random.default_rng([tohum, zlib.crc32(menu_sinifi.encode("utf-8"))])
        # Kenara alınmış kopyalar atlanır; seçim yine sıradakilerle --adet'e tamamlanır.
        kenar = KOPYA_KLASORU / menu_sinifi
        secilen = [adaylar[i] for i in rng.permutation(len(adaylar))
                   if not (kenar / dosya_adi(adaylar[i][0], adaylar[i][2])).exists()][:adet]
        for set_sinifi, anahtar, ad in secilen:
            dosya = dosya_adi(set_sinifi, ad)
            if not (klasor / dosya).exists() and not (klasor / "test" / dosya).exists():
                (klasor / dosya).write_bytes(kaynak.oku(anahtar))
            if (menu_sinifi, dosya) not in kayitli:
                satirlar.append({"sinif": menu_sinifi, "dosya": dosya, "kaynak_url": VERI_SETI_URL,
                                 "lisans": LISANS, "not": f"TurkishFood102/{set_sinifi}/{ad}"})
        ozet[menu_sinifi] = len(secilen)
    return ozet, eksik, satirlar


def main():
    p = argparse.ArgumentParser(description="TurkishFood102 görsellerini data/referans/ altına aktarır")
    p.add_argument("--kaynak", required=True, help="archive.zip ya da çıkarılmış TurkishCuisineNet klasörü")
    p.add_argument("--adet", type=int, default=50, help="menü yemeği başına en fazla görsel (varsayılan 50)")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--hepsi", action="store_true", help="menüde olmayan yemekleri de ayrı sınıf olarak ekle")
    a = p.parse_args()

    if not Path(a.kaynak).exists():
        sys.exit(f"Bulunamadı: {a.kaynak}")
    kaynak = Kaynak(a.kaynak)
    esleme = tum_esleme(kaynak.gorseller()) if a.hepsi else ESLEME
    ozet, eksik, satirlar = aktar(kaynak, a.adet, a.tohum, esleme=esleme)
    kaynak_satirlari_ekle(satirlar)

    print("Aktarılan görseller (data/referans/<sinif>/):")
    for sinif, n in ozet.items():
        print(f"  {sinif:<24} {n:>4}")
    if eksik:
        print("Kaynakta bulunamayan sınıflar:", ", ".join(eksik))
    print(f"{len(satirlar)} kaynak satırı eklendi: {KAYNAKLAR.relative_to(KOK)}")


if __name__ == "__main__":
    main()
