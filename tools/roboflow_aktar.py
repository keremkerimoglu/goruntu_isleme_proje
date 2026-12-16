"""Roboflow "turkish-food" tespit veri setindeki yemekleri kesip data/referans/ altına ekler.

Kaynak: https://universe.roboflow.com/kerems-workspace-vneuv/turkish-food-1cctb (v3, CC BY 4.0)
Veri seti YOLOv8 biçiminde harici_veri/roboflow_turkish_food/ altına açılmış durur:
    train|valid|test/images/<ad>.jpg    640x640'a gerilmiş görseller
    train|valid|test/labels/<ad>.txt    her satır: sınıf xm ym g y       (kutu)
                                        ya da   sınıf x1 y1 x2 y2 ...   (çokgen)
Koordinatlar görsel boyutuna bölünmüştür (0-1 arası).

Bu bir tespit veri seti olduğu için bir görselde birden çok yemek olabilir. Script her
görselde, eşleme tablosundaki her yemek için o yemeğin bütün örneklerini kapsayan dikdörtgeni
küçük bir pay bırakarak keser; kesitte büyük ölçüde yalnızca o yemek kalır.

Aynı internet fotoğrafı birden çok veri setinde bulunabilir. Bir kopyası eğitime, diğeri
doğrulamaya düşerse doğruluk olduğundan yüksek görünür. Bunu önlemek için her görsel ve
kesit, sınıftaki mevcut görsellerle "fark karması" (dHash, 64 bit) üzerinden karşılaştırılır;
Hamming uzaklığı --esik değerini aşmayanlar kopya sayılıp atlanır (eşik neden 4: bkz.
tools/kopya_temizle.py).

Kullanım:
    python tools/roboflow_aktar.py              # eşlenen her yemekten en fazla 100 kesit
    python tools/roboflow_aktar.py --adet 60

Kesitler data/referans/<sinif>/rf_<kaynak_adi>_<kod>.jpg adıyla kaydedilir ve her biri için
data/kaynaklar.csv dosyasına bir satır eklenir. Script tekrar çalıştırılırsa var olanları atlar.
"""
import argparse
import csv
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402

VERI_SETI_URL = "https://universe.roboflow.com/kerems-workspace-vneuv/turkish-food-1cctb/dataset/3"
LISANS = "CC BY 4.0"
KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
KAYNAK_ALANLARI = ["sinif", "dosya", "kaynak_url", "lisans", "not"]
VARSAYILAN_KAYNAK = KOK / "harici_veri" / "roboflow_turkish_food"
KOPYA_KLASORU = KOK / "harici_veri" / "kopyalar"      # kopya_temizle.py'nin kenara aldıkları

# Roboflow sınıfı -> projedeki sınıf. Listede olmayanlar alınmaz. Meyvelerden yalnızca
# projedeki "meyve" sınıfını oluşturanlar (portakal, muz) alınır; bkz. turkishfood102_aktar.py.
ESLEME = {
    "icli_kofte": "icli_kofte",
    "siyah_zeytin": "siyah_zeytin",
    "yesil_zeytin": "yesil_zeytin",
    "midye_dolma": "midye_dolma",
    "peynirli_borek": "peynirli_borek",
    "su_boregi": "su_boregi",
    "iskender": "iskender",
    "lahmacun": "lahmacun",
    "levrek": "levrek",
    "pilav": "pirinc_pilavi",
    "sahlep": "sahlep",
    "salata": "salata",
    "patlican_kebabi": "patlican_kebabi",
    "manti": "manti",
    "patates_puresi": "patates_puresi",
    "patates_salatasi": "patates_salatasi",
    "patates_kizarmasi": "patates_kizartmasi",
    "patates_yemegi": "sulu_patates_yemegi",
    "etli_patates_yemegi": "sulu_patates_yemegi",
    "tas_kebabi": "tas_kebabi",
    "mercimek_corbasi": "mercimek_corbasi",
    "yesil_mercimek_yemegi": "sulu_mercimek_yemegi",
    "mercimek_yemegi": "sulu_mercimek_yemegi",
    "mumbar_dolmasi": "mumbar_dolmasi",
    "yayla_corbasi": "yayla_corbasi",
    "sehriye_corbasi": "sehriye_corbasi",
    "zeytinyagli_fasulye": "zeytinyagli_fasulye",
    "zeytinyagli_yaprak_sarma": "yaprak_sarma",
    "pirasa_yemegi": "pirasa",
    "nohut_yemegi": "nohut",
    "omlet": "omlet",
    "menemen": "menemen",
    "sucuklu_yumurta": "sucuklu_yumurta",
    "lokma_tatlisi": "lokma",
    "sutlac_tatlisi": "sutlac",
    "bir_adet_lokum": "lokum",
    "bir_fincan_turk_kahvesi": "turk_kahvesi",
    "cay": "cay",
    "bir_fincan_cay": "cay",
    "dilim_ekmek": "ekmek",
    "domates": "domates",
    "salatalik": "salatalik",
    "tursu": "tursu",
    "tavuk_doner": "tavuk_doner",
    "portakal": "meyve",
    "muz": "meyve",
}


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    """Görseli okur; Windows'ta Türkçe karakterli yollarda da çalışır."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    return cv2.imdecode(veri, bayrak) if veri.size else None


def fark_karmasi(gri):
    """dHash: görüntü 9x8'e küçültülür; her satırda yan yana iki pikselden soldakinin daha
    parlak olup olmadığı bir bit olur (8 satır x 8 karşılaştırma = 64 bit).
    Boyut, en-boy oranı, parlaklık ve sıkıştırma farklarından az etkilenir; aynı fotoğrafın
    kopyaları birbirine çok yakın karma verir, farklı fotoğraflarınki ~32 bit farklıdır."""
    k = cv2.resize(gri, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bitler = (k[:, :-1] > k[:, 1:]).flatten()
    return int.from_bytes(np.packbits(bitler).tobytes(), "big")


def hamming(a, b):
    return bin(a ^ b).count("1")


def kopya_mi(karma, karmalar, esik):
    return any(hamming(karma, k) <= esik for k in karmalar)


def sinif_isimleri(yaml_yolu):
    eslesme = re.search(r"names:\s*\[(.*?)\]", yaml_yolu.read_text(encoding="utf-8"), re.S)
    return [s.strip().strip("'\"") for s in eslesme.group(1).split(",")]


def etiketleri_oku(yol):
    """Her satırı (sinif_no, x0, y0, x1, y1) kapsayan dikdörtgenine çevirir (0-1 arası)."""
    kutular = []
    for satir in yol.read_text(encoding="utf-8").splitlines():
        p = satir.split()
        if len(p) < 5:
            continue
        c, s = int(p[0]), [float(v) for v in p[1:]]
        if len(s) == 4:                                  # kutu: merkez x, merkez y, g, y
            xm, ym, g, y = s
            kutular.append((c, xm - g / 2, ym - y / 2, xm + g / 2, ym + y / 2))
        else:                                            # çokgen: x1 y1 x2 y2 ...
            xs, ys = s[0::2], s[1::2]
            kutular.append((c, min(xs), min(ys), max(xs), max(ys)))
    return kutular


def kes(g, x0, y0, x1, y1, pay=0.05):
    """0-1 arası dikdörtgeni her yandan boyunun %5'i kadar büyütüp görselden keser."""
    h, w = g.shape[:2]
    px, py = (x1 - x0) * pay, (y1 - y0) * pay
    a, b = int(max(0.0, x0 - px) * w), int(max(0.0, y0 - py) * h)
    c, d = int(round(min(1.0, x1 + px) * w)), int(round(min(1.0, y1 + py) * h))
    return g[b:d, a:c]


def dosya_adi(gorsel):
    """'Coban-Salata-12-_jpg.rf.6b434b...jpg' -> 'rf_Coban-Salata-12-_6b434b.jpg'"""
    kok, _, kod = gorsel.stem.partition(".rf.")
    kok = re.sub(r"_(jpe?g|png|webp)$", "", kok, flags=re.I)
    kok = re.sub(r"[^A-Za-z0-9_-]+", "_", kok)
    return f"rf_{kok}_{kod[:6]}.jpg"


def adaylari_topla(kaynak, isimler):
    """hedef sınıf -> [(görsel yolu, ayrım, Roboflow sınıfı, (x0, y0, x1, y1))]"""
    adaylar = defaultdict(list)
    for ayrim in ("train", "valid", "test"):
        for etiket in sorted((kaynak / ayrim / "labels").glob("*.txt")):
            gorsel = next((kaynak / ayrim / "images" / (etiket.stem + u)
                           for u in (".jpg", ".jpeg", ".png")
                           if (kaynak / ayrim / "images" / (etiket.stem + u)).exists()), None)
            if gorsel is None:
                continue
            birlesik = {}                                # aynı yemeğin bütün örneklerini birleştir
            for c, x0, y0, x1, y1 in etiketleri_oku(etiket):
                hedef = ESLEME.get(isimler[c]) if c < len(isimler) else None
                if hedef is None:
                    continue
                if hedef in birlesik:
                    rf, (a0, b0, a1, b1) = birlesik[hedef]
                    birlesik[hedef] = (rf, (min(a0, x0), min(b0, y0), max(a1, x1), max(b1, y1)))
                else:
                    birlesik[hedef] = (isimler[c], (x0, y0, x1, y1))
            for hedef, (rf, kutu) in birlesik.items():
                adaylar[hedef].append((gorsel, ayrim, rf, kutu))
    return adaylar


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


def aktar(kaynak, adet, tohum=0, esik=4, en_kucuk=64, hedef_klasor=REFERANS_KLASORU):
    adaylar = adaylari_topla(kaynak, sinif_isimleri(kaynak / "data.yaml"))
    kayitli = kayitli_kaynaklar()
    ozet = {}
    for hedef in sorted(adaylar):
        klasor = hedef_klasor / hedef
        klasor.mkdir(parents=True, exist_ok=True)
        # Sınıftaki bütün görsellerin (önceki çalıştırmalarda eklenen rf_ kesitleri dahil)
        # parmak izleri baştan hesaplanır; JPEG 1/4 çözünürlükte açılır, hızlıdır.
        mevcut = []
        for p in sorted(klasor.iterdir()):
            if p.is_file():
                gri = oku(p, cv2.IMREAD_REDUCED_GRAYSCALE_4)
                if gri is not None:
                    mevcut.append(fark_karmasi(gri))
        # Seçim sırası yemeğin adından türetilen tohumla belirlenir: tekrar çalıştırmada aynıdır.
        rng = np.random.default_rng([tohum, zlib.crc32(hedef.encode("utf-8"))])
        s = {"eklenen": 0, "zaten_var": 0, "kopya": 0, "kucuk": 0}
        satirlar = []
        for i in rng.permutation(len(adaylar[hedef])):
            if s["eklenen"] + s["zaten_var"] >= adet:
                break
            gorsel, ayrim, rf, kutu = adaylar[hedef][i]
            ad = dosya_adi(gorsel)
            yol = klasor / ad
            if (KOPYA_KLASORU / hedef / ad).exists():    # kopya_temizle.py kenara almış: geri getirme
                continue
            if yol.exists():                             # parmak izi zaten "mevcut" içinde
                s["zaten_var"] += 1
            else:
                g = oku(gorsel)
                if g is None:
                    continue
                kesit = kes(g, *kutu)
                if min(kesit.shape[:2]) < en_kucuk:
                    s["kucuk"] += 1
                    continue
                k_tam = fark_karmasi(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY))
                k_kesit = fark_karmasi(cv2.cvtColor(kesit, cv2.COLOR_BGR2GRAY))
                if kopya_mi(k_tam, mevcut, esik) or kopya_mi(k_kesit, mevcut, esik):
                    s["kopya"] += 1
                    continue
                cv2.imencode(".jpg", kesit, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(yol))
                mevcut.append(k_kesit)
                s["eklenen"] += 1
            if (hedef, ad) not in kayitli:
                satirlar.append({"sinif": hedef, "dosya": ad, "kaynak_url": VERI_SETI_URL,
                                 "lisans": LISANS,
                                 "not": f"roboflow turkish-food v3 {ayrim}/{gorsel.name} ({rf} kesiti)"})
        kaynak_satirlari_ekle(satirlar)                  # her sınıftan sonra yaz: yarıda kesilse de tutarlı
        s["toplam"] = sum(1 for p in klasor.iterdir() if p.is_file())
        ozet[hedef] = s
    return ozet


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kaynak", default=str(VARSAYILAN_KAYNAK), help="YOLOv8 biçiminde açılmış klasör")
    p.add_argument("--adet", type=int, default=100, help="her yemekten en fazla kaç kesit alınacağı")
    p.add_argument("--esik", type=int, default=4, help="kopya sayılacak en büyük dHash Hamming uzaklığı")
    p.add_argument("--en-kucuk", type=int, default=64, help="kesitin kısa kenarı en az kaç piksel olmalı")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()
    kaynak = Path(a.kaynak)
    if not (kaynak / "data.yaml").exists():
        sys.exit(f"Bulunamadı: {kaynak / 'data.yaml'}")
    ozet = aktar(kaynak, a.adet, a.tohum, a.esik, a.en_kucuk)
    print(f"\n{'sınıf':24s} {'eklenen':>7s} {'vardı':>6s} {'kopya':>6s} {'küçük':>6s} {'toplam':>7s}")
    for sinif, s in ozet.items():
        print(f"{sinif:24s} {s['eklenen']:7d} {s['zaten_var']:6d} {s['kopya']:6d} {s['kucuk']:6d} {s['toplam']:7d}")
    print(f"\nToplam eklenen: {sum(s['eklenen'] for s in ozet.values())}, "
          f"kopya diye atlanan: {sum(s['kopya'] for s in ozet.values())}")


if __name__ == "__main__":
    main()
