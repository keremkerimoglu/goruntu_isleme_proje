"""TurkishFoods-25 veri setinden menüdeki yemeklerin görsellerini data/referans/ altına aktarır.

TurkishFoods-25 (Hugging Face: yunusserhat/TurkishFoods-25, Apache-2.0) 25 Türk
yemeğinin 11.461 fotoğrafını içerir. Bu script, menü veritabanındaki yemeklerden
veri setinde bulunanları seçer ve her birinden en fazla --adet görseli
    data/referans/<sinif>/tf25_<ayrim>_<sira>.jpg
olarak kaydeder. Her görsel için data/kaynaklar.csv dosyasına bir satır eklenir.
Veri setinde olmayan yemekler listelenir; onlar başka kaynaklardan toplanmalıdır.

Kurulum (bir kez):
    pip install "datasets[vision]"
    python -m src.menu yukle data/menu/aralik_2026.csv

Veri seti proje kökünde TurkishFoods-25/ klasörüne indirildiyse (git clone) oradaki
parquet dosyaları kullanılır; yoksa Hugging Face'ten indirilir.

Kullanım:
    python tools/turkishfoods_aktar.py                      # aylık menüde geçen tüm eşleşen yemekler
    python tools/turkishfoods_aktar.py --tarih 2026-12-10   # yalnızca o günün yemekleri
    python tools/turkishfoods_aktar.py --adet 100           # sınıf başına görsel sayısı (varsayılan 50)
    python tools/turkishfoods_aktar.py --siniflar asure gozleme lokum simit   # menüde olmayan belirli sınıflar

Sonra %70 referans / %30 test ayrımı için:
    python tools/referans_hazirla.py 2026-12-10 --ayir

Kaynak gösterimi: veri setini yükleyen kişi, asıl çalışmanın kaynak gösterilmesini
istiyor: Kayıkçı, Başol ve Dörter, "Classification of Turkish Cuisine with Deep
Learning on Mobile Platform", UBMK 2019.
"""
import argparse
import csv
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402

KOPYA_KLASORU = KOK / "harici_veri" / "kopyalar"      # kopya_temizle.py'nin kenara aldıkları

VERI_SETI = "yunusserhat/TurkishFoods-25"
VERI_SETI_URL = f"https://huggingface.co/datasets/{VERI_SETI}"
LISANS = "Apache-2.0"
KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
KAYNAK_ALANLARI = ["sinif", "dosya", "kaynak_url", "lisans", "not"]


def etiket_bilgisi(ds):
    """Veri setindeki etiket sütununun adı ve {sinif_kimligi: etiket_no} eşlemesi.

    Veri setindeki ad ("Pirinç Pilavı" veya "pirinc_pilavi") menüdeki sınıf
    kimliğiyle aynı kurala göre ASCII'ye çevrilir, böylece iki taraf eşleşir.
    """
    from datasets import ClassLabel

    ilk = next(iter(ds.values()))
    sutun = next(ad for ad, ozellik in ilk.features.items() if isinstance(ozellik, ClassLabel))
    adlar = ilk.features[sutun].names
    return sutun, {menu_mod.sinif_kimligi(ad.replace("_", " ")): i for i, ad in enumerate(adlar)}


def veri_setini_yukle(yerel, load_dataset):
    """Yerel kopya (yerel/data/<ayrim>-*.parquet) varsa onu, yoksa Hugging Face'teki seti yükler."""
    parquetler = sorted((yerel / "data").glob("*.parquet")) if yerel.is_dir() else []
    if parquetler:
        print(f"Yerel kopya kullanılıyor: {yerel}")
        dosyalar = {}
        for yol in parquetler:  # train-00000-of-00001.parquet -> "train"
            dosyalar.setdefault(yol.name.split("-")[0], []).append(str(yol))
        return load_dataset("parquet", data_files=dosyalar)
    print(f"{VERI_SETI} indiriliyor (ilk seferde ~120 MB, sonra önbellekten okunur)...")
    return load_dataset(VERI_SETI)


def istenen_siniflar(db, tarih=None):
    """Tepside olan yemeklerin sınıf kimlikleri (içecekler hariç)."""
    if tarih:
        return [m["sinif"] for m in menu_mod.gunun_menusu(db, tarih) if m["kategori"] != "icecek"]
    return list(menu_mod.tum_siniflar(db))


def kayitli_kaynaklar():
    if not KAYNAKLAR.exists():
        return set()
    with open(KAYNAKLAR, encoding="utf-8") as f:
        return {(r["sinif"], r["dosya"]) for r in csv.DictReader(f)}


def kaynak_satirlari_ekle(satirlar):
    """kaynaklar.csv dosyasına satır ekler (dosya yoksa ya da boşsa başlıkla birlikte)."""
    if not satirlar:
        return
    baslik_gerekli = not KAYNAKLAR.exists() or KAYNAKLAR.stat().st_size == 0
    with open(KAYNAKLAR, "a", encoding="utf-8", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=KAYNAK_ALANLARI)
        if baslik_gerekli:
            yazici.writeheader()
        yazici.writerows(satirlar)


def aktar(ds, siniflar, adet, tohum=0, hedef_klasor=REFERANS_KLASORU):
    """Eşleşen sınıflar için görselleri kaydeder.

    Tüm ayrımlar (train/eval/test) birleştirilir, her sınıftan rastgele `adet`
    görsel seçilir. Kendi %70/%30 ayrımımızı referans_hazirla.py yapar.
    Dönüş: ({sinif: kaydedilen_sayi}, [eşleşmeyen sınıflar], [kaynak satırları])
    """
    sutun, tf_siniflar = etiket_bilgisi(ds)
    # Etiket sütununu okumak görselleri açmaz; hızlıdır.
    etiketler = {ayrim: np.asarray(list(ds[ayrim][sutun])) for ayrim in ds}
    kayitli = kayitli_kaynaklar()

    ozet, eslesmeyen, satirlar = {}, [], []
    for sinif in siniflar:
        if sinif not in tf_siniflar:
            eslesmeyen.append(sinif)
            continue
        etiket_no = tf_siniflar[sinif]
        adaylar = [(ayrim, int(i)) for ayrim in ds for i in np.flatnonzero(etiketler[ayrim] == etiket_no)]
        # Her yemeğin seçimi kendi adından türetilen tohumla yapılır: hangi yemeklerin
        # birlikte aktarıldığından bağımsız olarak hep aynı görseller seçilir ve --adet
        # artırıldığında önceki seçim yeni seçimin içinde kalır.
        rng = np.random.default_rng([tohum, zlib.crc32(sinif.encode("utf-8"))])
        # kopya_temizle.py'nin yakın-kopya diye kenara aldıkları geri getirilmez; yerine sıradaki alınır.
        kenar = KOPYA_KLASORU / sinif
        secilen = [adaylar[i] for i in rng.permutation(len(adaylar))
                   if not (kenar / f"tf25_{adaylar[i][0]}_{adaylar[i][1]:05d}.jpg").exists()][:adet]

        klasor = Path(hedef_klasor) / sinif
        klasor.mkdir(parents=True, exist_ok=True)
        ozet[sinif] = 0
        for ayrim, i in secilen:
            dosya = f"tf25_{ayrim}_{i:05d}.jpg"
            yol = klasor / dosya
            if not yol.exists() and not (klasor / "test" / dosya).exists():
                ds[ayrim][i]["image"].convert("RGB").save(yol, quality=95)
            ozet[sinif] += 1
            if (sinif, dosya) not in kayitli:
                satirlar.append({"sinif": sinif, "dosya": dosya, "kaynak_url": VERI_SETI_URL,
                                 "lisans": LISANS, "not": f"TurkishFoods-25 {ayrim} #{i}"})
    return ozet, eslesmeyen, satirlar


def main():
    p = argparse.ArgumentParser(description="TurkishFoods-25 görsellerini data/referans/ altına aktarır")
    p.add_argument("--tarih", default=None, help="yalnızca bu günün yemekleri (YYYY-AA-GG)")
    p.add_argument("--adet", type=int, default=50, help="sınıf başına en fazla görsel (varsayılan 50)")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--siniflar", nargs="+", default=None,
                   help="menüden bağımsız, verilen TurkishFoods-25 sınıflarını aktar (ör. asure gozleme)")
    p.add_argument("--yerel", default=str(KOK / "TurkishFoods-25"),
                   help="indirilmiş veri seti klasörü (varsayılan: proje kökünde TurkishFoods-25)")
    a = p.parse_args()

    if a.siniflar:
        siniflar = [menu_mod.sinif_kimligi(s.replace("_", " ")) for s in a.siniflar]
    else:
        siniflar = istenen_siniflar(menu_mod.baglan(), a.tarih)
    if not siniflar:
        sys.exit("Menü boş. Önce: python -m src.menu yukle data/menu/aralik_2026.csv"
                 + (f" (ya da {a.tarih} için menü yok)" if a.tarih else ""))

    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit('datasets kurulu değil: pip install "datasets[vision]"')

    ds = veri_setini_yukle(Path(a.yerel), load_dataset)
    ozet, eslesmeyen, satirlar = aktar(ds, siniflar, a.adet, a.tohum)
    kaynak_satirlari_ekle(satirlar)

    print("\nAktarılan görseller (data/referans/<sinif>/):")
    for sinif, n in ozet.items():
        print(f"  {sinif:<24} {n:>4}")
    if eslesmeyen:
        print(f"\nTurkishFoods-25'te OLMAYAN {len(eslesmeyen)} yemek (başka kaynaktan toplayın):")
        print("  " + ", ".join(eslesmeyen))
    print(f"\n{len(satirlar)} kaynak satırı eklendi: {KAYNAKLAR.relative_to(KOK)}")


if __name__ == "__main__":
    main()
