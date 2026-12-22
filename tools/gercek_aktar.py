"""Etiketli gerçek tepsi fotoğraflarından eğitim kırpımları çıkarır: data/referans/<sinif>/gercek_*.jpg

data/gercek/etiketler.csv'de ayrim=egitim olan ve yemek içeren her bölmeden iki kırpım yazılır:
    gercek_<foto>_<bolme>_m.jpg   yemek bölütlemesinin maskesinden (uygulamadaki gibi). Kırpım bölmenin
                                  %15'inden küçükse yazılmaz: o zaman maske çoğunlukla bir parlama
                                  lekesine oturmuştur ve bulanık bir yakın çekim çıkar.
    gercek_<foto>_<bolme>_b.jpg   bölmenin tamamı
Bir bölmede iki yemek etiketliyse ("snitzel+patates_puresi") kırpımlar ilk (baskın) yemeğin sınıfına gider.
Boş bölme sınıfı (bos_bolme) için yalnızca bölmenin tamamı yazılır:
    - eğitim tepsilerinde "bos" ya da "yemek_degil" (peçete, bardak, paket) etiketli bölmeler,
    - boş tepsi fotoğraflarının dört bölmesi: data/tepsi/bos_tepsi.jpg ve data/bos_tepsiler/*.jpg
      (yemek konmamış tepsiler; farklı açı ve ışıkta çekildikçe boş bölme sınıfı güçlenir).
Kırpımlar, uygulamanın sınıflandırdığı görüntüden (düzeltilmiş, beyaz dengesi yapılmış tepsi) alınır.
Test tepsilerine dokunulmaz; onlar yalnızca tools/gercek_karsilastir.py ile ölçülür.

Eğitimde bu dosyalar doğrulamaya hiç konmaz, yalnızca eğitime ve çoğaltılarak konur
(tools/yolo_egit.py --gercek-tekrar). Her dosya için data/kaynaklar.csv'ye bir satır eklenir.

Script her çalıştırmada etiket dosyasına göre baştan kurar: artık etiketi olmayan (ya da sınıfı
değişen) eski gercek_ kırpımları harici_veri/eski_gercek/ altına taşınır, satırları çıkarılır.

Kullanım:
    python tools/gercek_aktar.py
"""
import csv
import io
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.tray_template import bolme_maskeleri  # noqa: E402
from src.yolo import BOS_SINIF, yemek_kirpimi  # noqa: E402
from tools.gercek_karsilastir import BOS_ETIKETLER, ETIKETLER, YEMEK_DISI, bolme_kirpimi, tepsi_hazirla  # noqa: E402

KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
KAYNAK_ALANLARI = ["sinif", "dosya", "kaynak_url", "lisans", "not"]
ESKI = KOK / "harici_veri" / "eski_gercek"
ON_EK = "gercek_"
EN_KUCUK_MASKE_ORANI = 0.15                              # maske kırpımı alanı / bölme kutusu alanı
BOS_TEPSILER = [KOK / "data" / "tepsi" / "bos_tepsi.jpg"] + sorted((KOK / "data" / "bos_tepsiler").glob("*.jpg"))


def kaynaklari_guncelle(eklenecek, cikarilacak):
    """kaynaklar.csv'den (sinif, dosya) çiftlerini çıkarır, yeni satırları ekler; satır sonlarını korur."""
    ham = KAYNAKLAR.read_bytes().decode("utf-8") if KAYNAKLAR.exists() else ""
    ayrac = "\r\n" if "\r\n" in ham or not ham else "\n"
    satirlar = [s for s in ham.split(ayrac) if s]
    if not satirlar:
        satirlar = [",".join(KAYNAK_ALANLARI)]
    kalan = []
    for s in satirlar:
        alanlar = next(csv.reader(io.StringIO(s)), [])
        if len(alanlar) >= 2 and (alanlar[0], alanlar[1]) in cikarilacak:
            continue
        kalan.append(s)
    mevcut = {tuple(next(csv.reader(io.StringIO(s)))[:2]) for s in kalan[1:]}
    for r in eklenecek:
        if (r["sinif"], r["dosya"]) not in mevcut:
            tampon = io.StringIO()
            csv.DictWriter(tampon, fieldnames=KAYNAK_ALANLARI, lineterminator="").writerow(r)
            kalan.append(tampon.getvalue())
    KAYNAKLAR.write_bytes((ayrac.join(kalan) + ayrac).encode("utf-8"))


def main():
    if not ETIKETLER.exists():
        sys.exit(f"Etiket dosyası yok: {ETIKETLER.relative_to(KOK)}")
    with open(ETIKETLER, encoding="utf-8", newline="") as f:
        hepsi = list(csv.DictReader(f))
    etiketli = {(r["foto"], r["bolme"]) for r in hepsi}  # boş tepside elle etiketlenen bölme (paketli ekmek) boş sayılmaz
    satirlar = [r for r in hepsi if r["ayrim"] == "egitim"
                and (r["sinif"] not in YEMEK_DISI or r["sinif"] in BOS_ETIKETLER)]
    for r in satirlar:
        if "+" in r["sinif"]:                            # iki yemekli bölme: baskın (ilk) yemeğin sınıfı
            r["not"] = f"{r['sinif']}{', ' + r['not'] if r['not'] else ''}"
            r["sinif"] = r["sinif"].split("+")[0]
        if r["sinif"] in BOS_ETIKETLER:
            r["not"] = f"boş bölme (etiket: {r['sinif']}{', ' + r['not'] if r['not'] else ''})"
            r["sinif"] = BOS_SINIF
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    for yol in BOS_TEPSILER:                             # boş tepsi fotoğraflarının bütün bölmeleri
        if yol.exists():
            foto = yol.relative_to(KOK).as_posix()
            satirlar += [{"foto": foto, "bolme": b, "sinif": BOS_SINIF, "ayrim": "egitim", "not": "boş tepsi fotoğrafı"}
                         for b in bolme_maskeleri(bilgi, sadece_analiz=True) if (foto, b) not in etiketli]

    istenen = {}                                         # (sinif, dosya) -> (görüntü, kaynak satırı)
    fotolar = sorted({r["foto"] for r in satirlar})
    for foto in fotolar:
        _, wb, maskeler = tepsi_hazirla(KOK / foto, bilgi, sablon)
        if wb is None:
            print(f"okunamadı: {foto}")
            continue
        for r in (r for r in satirlar if r["foto"] == foto):
            kok_ad = f"{ON_EK}{Path(foto).stem}_{r['bolme']}"
            maske = maskeler[r["bolme"]]
            kirpimlar = {"b": bolme_kirpimi(wb, bilgi, r["bolme"])}
            if (maske > 0).any() and r["sinif"] != BOS_SINIF:
                k = yemek_kirpimi(wb, maske)
                bolme_alani = kirpimlar["b"].shape[0] * kirpimlar["b"].shape[1]
                if k is not None and k.shape[0] * k.shape[1] >= EN_KUCUK_MASKE_ORANI * bolme_alani:
                    kirpimlar["m"] = k
            for tur, goruntu in kirpimlar.items():
                ad = f"{kok_ad}_{tur}.jpg"
                istenen[(r["sinif"], ad)] = (goruntu, {
                    "sinif": r["sinif"], "dosya": ad, "kaynak_url": "kendi çekimimiz (yemekhane)",
                    "lisans": "proje ekibi",
                    "not": f"{foto} {r['bolme']}: {'yemek maskesi' if tur == 'm' else 'bölmenin tamamı'}"
                           + (f" ({r['not']})" if r["not"] else "")})

    # etiketi kalmayan eski kırpımlar kenara
    cikarilacak = set()
    for yol in REFERANS_KLASORU.glob(f"*/{ON_EK}*.jpg"):
        anahtar = (yol.parent.name, yol.name)
        if anahtar not in istenen:
            hedef = ESKI / yol.parent.name
            hedef.mkdir(parents=True, exist_ok=True)
            yol.rename(hedef / yol.name if not (hedef / yol.name).exists() else hedef / f"{yol.stem}_{len(list(hedef.iterdir()))}.jpg")
            cikarilacak.add(anahtar)
    for (sinif, ad), (goruntu, _) in istenen.items():
        (REFERANS_KLASORU / sinif).mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(REFERANS_KLASORU / sinif / ad))
    kaynaklari_guncelle([satir for _, satir in istenen.values()], cikarilacak)

    sayi = Counter(s for s, _ in istenen)
    print(f"{len(fotolar)} eğitim tepsisinden {len(istenen)} kırpım yazıldı"
          f" ({sum(1 for _, d in istenen if d.endswith('_m.jpg'))} yemek maskesinden, "
          f"{sum(1 for _, d in istenen if d.endswith('_b.jpg'))} bölmenin tamamından):")
    for s, k in sorted(sayi.items()):
        print(f"  {s:24s} {k}")
    if cikarilacak:
        print(f"{len(cikarilacak)} eski kırpım {ESKI.relative_to(KOK)} altına taşındı.")


if __name__ == "__main__":
    main()
