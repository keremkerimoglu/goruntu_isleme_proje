"""Zip olarak gelen yeni yemek görsellerini (fotograflar/<sinif>/<dosya>) eğitim setine ekler.

Adımlar:
  1) Görseller doğrudan zip'ten okunur; lisans ve kaynak bilgisi paketteki CSV'den alınır.
  2) Kopyalar elenir: her görselin (ve aynadaki halinin) dHash'i data/referans/ altındaki BÜTÜN görsellerle
     ve diğer yeni görsellerle karşılaştırılır (tools/kopya_temizle.py ile aynı karma ve eşik). Aynı görsel
     yeni paketlerde iki farklı sınıfta geçiyorsa etiketi belirsizdir, hiçbiri alınmaz.
  3) Her sınıfın ~%15'i internet testine ayrılır (data/internet_test/<sinif>/); eğitime HİÇ girmez.
     Aynı sayfadan (tarif) gelen fotoğraflar bölünmez: hepsi ya eğitimde ya testtedir (veri sızıntısı olmasın).
  4) Kalanlar data/referans/<sinif>/yeni_*.jpg olur, data/kaynaklar.csv'ye satırları eklenir ve
     data/yolo_veri/train/<sinif>/ altına kopyalanır. Doğrulama seti (val) değişmez.
Sonra: egitimi_baslat.bat --ince-ayar --mevcut-veri --tur 20

Kullanım:
    python tools/yeni_gorsel_aktar.py --kaynak Yeni50.zip Yemekler.zip --kuru   # yalnızca say
    python tools/yeni_gorsel_aktar.py --kaynak Yeni50.zip Yemekler.zip
    ... --haric harici_veri/yeni_yemekler/haric.txt   # elle elenen görseller (satır başına paket/sinif/dosya)
    ... --yalniz-lisansli                             # açık lisansı doğrulanmamış görselleri alma
Tekrar çalıştırılabilir: karmalar önbelleğe yazılır, var olan dosyalar atlanır, hiçbir şey silinmez.
"""
import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402
from tools.kopya_temizle import UZANTILAR, fark_karmasi, oku  # noqa: E402

KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
TEST = KOK / "data" / "internet_test"
EGITIM = KOK / "data" / "yolo_veri" / "train"
ONBELLEK = KOK / "harici_veri" / "yeni_yemekler" / "karmalar.json"
ON_EK = "yeni_"
ESIK = 4
BEYAN = ("Dosya lisansı", "Veri seti beyanı", "Veri seti lisansı")


def paket_oku(zip_yolu):
    """[{paket, sinif, dosya, uye, lisans, lisansli, url, grup}] — paketin CSV'siyle eşleştirilir."""
    z = zipfile.ZipFile(zip_yolu)
    bilgi = {}
    for ad in ("kaynaklar.csv", "atiflar.csv"):
        if ad in z.namelist():
            for r in csv.DictReader(io.StringIO(z.read(ad).decode("utf-8-sig"), newline="")):
                if r.get("dosya_yolu"):
                    bilgi.setdefault(r["dosya_yolu"], {}).update({k: v for k, v in r.items() if v})
    paket = Path(zip_yolu).stem.lower()
    sonuc = []
    for uye in sorted(z.namelist()):
        p = uye.split("/")
        if len(p) != 3 or p[0] != "fotograflar" or Path(uye).suffix.lower() not in UZANTILAR:
            continue
        b = bilgi.get(uye, {})
        url = b.get("kaynak_url", "")
        # Kaggle/Commons gibi tek adresten gelen setlerde adres grup değildir: her görsel kendi grubu
        tek_adres = "kaggle.com" in url or "huggingface.co" in url or "github.com" in url or not url
        sonuc.append({"paket": paket, "sinif": p[1], "dosya": p[2], "uye": uye, "url": url,
                      "lisans": b.get("lisans", "belirtilmemiş"),
                      "lisansli": (b.get("lisans_kapsami") if b.get("lisans_kapsami") in BEYAN
                                   else b.get("lisans_duzeyi")) in BEYAN,
                      "kaynak": b.get("kaynak", ""), "grup": uye if tek_adres else url.rstrip("/").lower()})
    return z, sonuc


def mevcut_karmalar(onbellek, sure):
    """data/referans/ altındaki (kendi çekimlerimiz ve önceki yeni_ dosyaları hariç) görsellerin karmaları."""
    t0 = time.time()
    yollar = [p for p in REFERANS_KLASORU.glob("*/*") if p.suffix.lower() in UZANTILAR
              and not p.name.startswith(("gercek_", ON_EK))]
    eksik = [p for p in yollar if f"{p.parent.name}/{p.name}" not in onbellek]

    def hesapla(p):
        g = oku(p, cv2.IMREAD_REDUCED_GRAYSCALE_4)
        return f"{p.parent.name}/{p.name}", None if g is None else str(fark_karmasi(g))
    with ThreadPoolExecutor(8) as h:
        for i in range(0, len(eksik), 400):
            onbellek.update(h.map(hesapla, eksik[i:i + 400]))
            if sure and time.time() - t0 > sure:
                return None, len(eksik) - i - 400
    adlar = [f"{p.parent.name}/{p.name}" for p in yollar]
    return {a: int(onbellek[a]) for a in adlar if onbellek[a]}, 0


def uzaklik(karma, dizi):
    return np.bitwise_count(np.bitwise_xor(dizi, np.uint64(karma)))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kaynak", nargs="+", required=True)
    p.add_argument("--kuru", action="store_true", help="hiçbir görsel yazma, yalnızca say")
    p.add_argument("--yalniz-lisansli", action="store_true")
    p.add_argument("--haric", help="alınmayacak görseller: satır başına paket/sinif/dosya")
    p.add_argument("--test-orani", type=float, default=0.15)
    p.add_argument("--sure", type=float, default=0, help="karma hesabını bu kadar saniye sonra bırak (sonra sürdürülür)")
    a = p.parse_args()

    ONBELLEK.parent.mkdir(parents=True, exist_ok=True)
    onbellek = json.loads(ONBELLEK.read_text(encoding="utf-8")) if ONBELLEK.exists() else {}
    eski, kalan = mevcut_karmalar(onbellek, a.sure)
    ONBELLEK.write_text(json.dumps(onbellek), encoding="utf-8")
    if eski is None:
        print(f"Süre doldu; {kalan} görselin karması kaldı. Aynı komutu tekrar çalıştırın.")
        return
    haric = set()
    if a.haric and Path(a.haric).exists():
        haric = {s.split("#")[0].strip() for s in Path(a.haric).read_text(encoding="utf-8").splitlines()} - {""}

    paketler, ogeler = {}, []
    for k in a.kaynak:
        z, o = paket_oku(k)
        paketler[Path(k).stem.lower()] = z
        ogeler += o
    neden = Counter()
    siniflar = {d.name for d in EGITIM.iterdir() if d.is_dir()}
    eski_dizi, aday = np.array(list(eski.values()), np.uint64), []
    for o in ogeler:
        anahtar = f"{o['paket']}/{o['sinif']}/{o['dosya']}"
        if o["sinif"] not in siniflar:
            neden["modelde olmayan sınıf"] += 1
        elif anahtar in haric:
            neden["elle elendi"] += 1
        elif a.yalniz_lisansli and not o["lisansli"]:
            neden["açık lisansı doğrulanmamış"] += 1
        else:
            if "yeni:" + anahtar not in onbellek:
                g = cv2.imdecode(np.frombuffer(paketler[o["paket"]].read(o["uye"]), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
                onbellek["yeni:" + anahtar] = None if g is None else [str(fark_karmasi(g)), str(fark_karmasi(g[:, ::-1].copy()))]
            h = onbellek["yeni:" + anahtar]
            if h is None:
                neden["okunamadı"] += 1
                continue
            o["h"] = [int(x) for x in h]
            if min(uzaklik(x, eski_dizi).min() for x in o["h"]) <= ESIK:
                neden["eldeki görsellerin kopyası"] += 1
                continue
            aday.append(o)
    ONBELLEK.write_text(json.dumps(onbellek), encoding="utf-8")

    # yeni görsellerin kendi içindeki kopyaları
    dizi = np.array([o["h"][0] for o in aday], np.uint64)
    komsu = [set(np.flatnonzero((uzaklik(o["h"][0], dizi) <= ESIK) | (uzaklik(o["h"][1], dizi) <= ESIK)).tolist()) - {i}
             for i, o in enumerate(aday)]
    alinan, alinan_no = [], set()
    for i, o in enumerate(aday):
        if any(aday[j]["sinif"] != o["sinif"] for j in komsu[i]):
            neden["iki farklı sınıfta geçiyor"] += 1
        elif komsu[i] & alinan_no:
            neden["yeni paketlerde tekrar"] += 1
        else:
            alinan.append(o)
            alinan_no.add(i)

    # internet testi: sınıf başına ~%15, aynı sayfadan gelenler birlikte
    rng, test = np.random.default_rng(0), set()
    sinif_gruplari = defaultdict(lambda: defaultdict(list))
    grup_siniflari = defaultdict(set)
    for o in alinan:
        sinif_gruplari[o["sinif"]][o["grup"]].append(o)
        grup_siniflari[o["grup"]].add(o["sinif"])
    for sinif in sorted(sinif_gruplari):
        gruplar = sinif_gruplari[sinif]
        hedef = round(a.test_orani * sum(map(len, gruplar.values())))
        n = 0
        for g in rng.permutation(sorted(gruplar)):
            if n >= hedef:
                break
            if len(gruplar[g]) <= max(2, hedef - n) and len(grup_siniflari[g]) == 1:
                test |= {id(o) for o in gruplar[g]}
                n += len(gruplar[g])

    egitim = [o for o in alinan if id(o) not in test]
    print(f"{len(ogeler)} görsel; elenen: {dict(neden)}")
    print(f"Alınan {len(alinan)}: eğitime {len(egitim)}, internet testine {len(alinan) - len(egitim)} "
          f"({len({o['sinif'] for o in alinan})} sınıf); açık lisansı doğrulanmamış {sum(not o['lisansli'] for o in alinan)}")
    (ONBELLEK.parent / "secim.json").write_text(json.dumps(
        [{k: o[k] for k in ("paket", "sinif", "dosya", "uye", "lisansli")} | {"test": id(o) in test} for o in alinan],
        ensure_ascii=False), encoding="utf-8")
    if a.kuru:
        return

    ham = KAYNAKLAR.read_bytes().decode("utf-8")
    ayrac = "\r\n" if "\r\n" in ham else "\n"
    kayitli = {tuple(r[:2]) for r in csv.reader(io.StringIO(ham, newline="")) if len(r) >= 2}
    tampon, yazilan = io.StringIO(), Counter()
    yazici = csv.writer(tampon, lineterminator=ayrac)
    for o in alinan:
        ad = f"{ON_EK}{o['paket']}_{Path(o['dosya']).stem}.jpg"
        hedef = (TEST if id(o) in test else REFERANS_KLASORU) / o["sinif"] / ad
        egitim_hedefi = None if id(o) in test else EGITIM / o["sinif"] / f"ref_{ad}"
        if not hedef.exists() or (egitim_hedefi and not egitim_hedefi.exists()):
            g = cv2.imdecode(np.frombuffer(paketler[o["paket"]].read(o["uye"]), np.uint8), cv2.IMREAD_COLOR)
            if max(g.shape[:2]) > 640:               # veri setindeki öbür görsellerle aynı üst sınır
                s = 640 / max(g.shape[:2])
                g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            veri = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
            for h in (hedef, egitim_hedefi):
                if h is not None:
                    h.parent.mkdir(parents=True, exist_ok=True)
                    veri.tofile(str(h))
        yazilan["test" if id(o) in test else "egitim"] += 1
        if (o["sinif"], ad) not in kayitli:
            yazici.writerow([o["sinif"], ad, o["url"], o["lisans"],
                             f"{o['paket']}.zip {o['kaynak']}" + (" (internet testi; eğitimde yok)" if id(o) in test else "")])
    if tampon.getvalue():
        KAYNAKLAR.write_bytes(((ham if ham.endswith(ayrac) else ham + ayrac) + tampon.getvalue()).encode("utf-8"))
    print("Yazıldı:", dict(yazilan))


if __name__ == "__main__":
    main()
