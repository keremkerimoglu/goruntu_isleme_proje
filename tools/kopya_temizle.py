"""data/referans/ içindeki yakın-kopya görselleri bulur ve kenara alır (dHash ile).

Neden: İnternetten toplanan veri setlerinde aynı fotoğraf birden çok kez, hatta farklı
setlerde bulunabilir. Bir kopya eğitime, diğeri doğrulamaya düşerse model o görseli
ezberden tanır ve doğrulama doğruluğu olduğundan yüksek çıkar (veri sızıntısı).

Yöntem:
  1) Her görselin 64 bitlik fark karması (dHash) hesaplanır: görüntü 9x8 griye küçültülür,
     yan yana her iki pikselden soldakinin daha parlak olup olmadığı bir bit olur.
  2) Sınıfın görselleri öncelik sırasına dizilir: önce Roboflow dışı olanlar (Roboflow
     görselleri 640x640'a gerilmiştir), sonra çözünürlüğü büyük olanlar. Sırayla her görsel,
     o ana kadar SAKLANAN görsellerle karşılaştırılır: birine en fazla --esik bit uzaksa onun
     kopyasıdır, değilse saklanır. Zincirleme yoktur: A~B ve B~C olsa da A ile C farklıysa
     ikisi de kalır (beyaz zeminli benzer ürün fotoğraflarında zincirleme yanlış eşleşiyordu).
     Eşik neden 4: bu veri setinde gerçek kopyalar 0-3 bit farklı çıktı, 4 bit farklı hiç
     çift yoktu; 6-8 bit farklı çiftlerin çoğu ise beyaz zeminde ortalanmış farklı ürün
     fotoğraflarıydı (iki ayrı zeytin kavanozu gibi). Eşik bu boşluğa kondu.
  3) Kopyalar harici_veri/kopyalar/<sinif>/ altına taşınır (silinmez) ve data/kaynaklar.csv'deki
     satırları çıkarılır.

Kullanım:
    python tools/kopya_temizle.py --kuru    # yalnızca say, örnek panosu çiz; hiçbir şeyi taşıma
    python tools/kopya_temizle.py           # kopyaları kenara al

Her çalıştırmada ciktilar/kopya_ornekleri.jpg panosu yazılır: her satır bir kopya grubudur
(ilk görsel kalan, diğerleri kenara alınan; üstteki sayı kalana olan Hamming uzaklığıdır).
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulate import REFERANS_KLASORU  # noqa: E402
from src.tray_template import KOK  # noqa: E402

KAYNAKLAR = KOK / "data" / "kaynaklar.csv"
KOPYA_KLASORU = KOK / "harici_veri" / "kopyalar"
ORNEK_PANO = KOK / "ciktilar" / "kopya_ornekleri.jpg"
UZANTILAR = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    """Görseli okur; Windows'ta Türkçe karakterli yollarda da çalışır."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    return cv2.imdecode(veri, bayrak) if veri.size else None


def fark_karmasi(gri):
    """dHash (roboflow_aktar.py ile aynı): 9x8'e küçült, yan yana pikselleri karşılaştır."""
    k = cv2.resize(gri, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bitler = (k[:, :-1] > k[:, 1:]).flatten()
    return int.from_bytes(np.packbits(bitler).tobytes(), "big")


def hamming(a, b):
    return bin(a ^ b).count("1")


def karmalari_hesapla(klasor, onbellek):
    """Klasördeki her görsel için (dosya adı, karma, piksel sayısı) döndürür.

    JPEG 1/4 çözünürlükte açılır (çok daha hızlı); karma için 9x8 yeterlidir.
    onbellek: {"sinif/dosya": [boyut, değişme zamanı, karma, piksel]} — tekrar çalıştırmayı hızlandırır.
    """
    sonuc = []
    for p in sorted(klasor.iterdir()):
        if not p.is_file() or p.suffix.lower() not in UZANTILAR or p.name.startswith("gercek_"):
            continue                                     # gercek_: kendi çekimimiz (tools/gercek_aktar.py), kasıtlı çoklu kırpım
        st = p.stat()
        anahtar = f"{klasor.name}/{p.name}"
        kayit = onbellek.get(anahtar)
        if not kayit or kayit[0] != st.st_size or kayit[1] != st.st_mtime_ns:
            gri = oku(p, cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if gri is None:
                print(f"  okunamadı, atlandı: {anahtar}")
                continue
            kayit = [st.st_size, st.st_mtime_ns, str(fark_karmasi(gri)), int(gri.size) * 16]
            onbellek[anahtar] = kayit
        sonuc.append((p.name, int(kayit[2]), kayit[3]))
    return sonuc


def kalacak_sirasi(oge):
    ad, _, piksel = oge
    return (ad.startswith("rf_"), -piksel, ad)          # Roboflow değil > büyük > ada göre


def kopya_gruplari(ogeler, esik):
    """{saklanan görselin sırası: [(kopyanın sırası, uzaklık), ...]} — yalnızca kopyası olanlar.

    Her görsel yalnızca saklananlarla karşılaştırılır, en yakın saklanana bağlanır; böylece
    her kopya, kalan bir görsele en fazla `esik` bit uzaktır (zincirleme olmaz).
    """
    saklanan, gruplar = [], {}
    for i in sorted(range(len(ogeler)), key=lambda i: kalacak_sirasi(ogeler[i])):
        en_yakin = min(((hamming(ogeler[i][1], ogeler[k][1]), k) for k in saklanan), default=None)
        if en_yakin is not None and en_yakin[0] <= esik:
            gruplar.setdefault(en_yakin[1], []).append((i, en_yakin[0]))
        else:
            saklanan.append(i)
    return gruplar


def kaynak_satirlarini_cikar(cikanlar):
    """kaynaklar.csv'den (sinif, dosya) çiftlerini siler; satır sonlarını (CRLF) korur."""
    if not cikanlar or not KAYNAKLAR.exists():
        return 0
    ham = KAYNAKLAR.read_bytes().decode("utf-8")
    ayrac = "\r\n" if "\r\n" in ham else "\n"
    kalan, silinen = [], 0
    for satir in ham.split(ayrac):
        alanlar = next(csv.reader(io.StringIO(satir)), [])
        if len(alanlar) >= 2 and (alanlar[0], alanlar[1]) in cikanlar:
            silinen += 1
            continue
        kalan.append(satir)
    KAYNAKLAR.write_bytes(ayrac.join(kalan).encode("utf-8"))
    return silinen


def ornek_panosu(ornekler, en_fazla=10, kare=140):
    satirlar = []
    for sinif, klasorler, adlar, uzakliklar in ornekler[:en_fazla]:
        kareler = []
        for k, (klasor, ad, d) in enumerate(zip(klasorler, adlar, uzakliklar)):
            g = oku(klasor / ad)
            g = np.full((kare, kare, 3), 200, np.uint8) if g is None else cv2.resize(g, (kare, kare))
            cv2.putText(g, "kalan" if k == 0 else f"d={d}", (4, 16), 0, 0.5, (0, 0, 0), 3)
            cv2.putText(g, "kalan" if k == 0 else f"d={d}", (4, 16), 0, 0.5, (255, 255, 255), 1)
            kareler.append(g)
        kareler = kareler[:6] + [np.full((kare, kare, 3), 255, np.uint8)] * (6 - min(6, len(kareler)))
        etiket = np.full((kare, 180, 3), 255, np.uint8)
        cv2.putText(etiket, sinif[:20], (5, kare // 2), 0, 0.5, (0, 0, 0), 1)
        satirlar.append(np.hstack([etiket] + kareler))
    if satirlar:
        ORNEK_PANO.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", np.vstack(satirlar))[1].tofile(str(ORNEK_PANO))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--esik", type=int, default=4, help="kopya sayılacak en büyük Hamming uzaklığı (64 bitten)")
    p.add_argument("--kuru", action="store_true", help="hiçbir dosyayı taşıma, yalnızca raporla")
    p.add_argument("--onbellek", help="karmaların saklanacağı JSON dosyası (tekrar çalıştırmayı hızlandırır)")
    a = p.parse_args()

    onbellek_yolu = Path(a.onbellek) if a.onbellek else None
    onbellek = json.loads(onbellek_yolu.read_text()) if onbellek_yolu and onbellek_yolu.exists() else {}
    dagilim = np.zeros(a.esik + 1, int)
    toplam_gorsel = toplam_kopya = 0
    cikanlar, ornekler, sinif_ozeti = set(), [], {}
    for klasor in sorted(d for d in REFERANS_KLASORU.iterdir() if d.is_dir()):
        ogeler = karmalari_hesapla(klasor, onbellek)
        if onbellek_yolu:                                # her sınıftan sonra: yarıda kesilirse kaldığı yerden
            gecici = onbellek_yolu.with_name(onbellek_yolu.name + ".tmp")
            gecici.write_text(json.dumps(onbellek))
            gecici.replace(onbellek_yolu)                # önce geçiciye yaz, sonra değiştir: yarım dosya kalmaz
        gruplar = kopya_gruplari(ogeler, a.esik)
        toplam_gorsel += len(ogeler)
        kopya = 0
        for kalan, kopyalar in gruplar.items():
            kopya += len(kopyalar)
            for i, d in kopyalar:
                dagilim[d] += 1
                cikanlar.add((klasor.name, ogeler[i][0]))
            ornekler.append((klasor.name, [klasor] * (len(kopyalar) + 1),
                             [ogeler[kalan][0]] + [ogeler[i][0] for i, _ in kopyalar],
                             [0] + [d for _, d in kopyalar]))
        if kopya:
            sinif_ozeti[klasor.name] = (len(ogeler), kopya)
        toplam_kopya += kopya

    ornekler.sort(key=lambda o: -max(o[3]))                 # sınıra en yakın (en farklı) gruplar önce
    ornek_panosu(ornekler)
    print(f"{toplam_gorsel} görsel tarandı, {len(ornekler)} kopya grubunda {toplam_kopya} fazlalık bulundu"
          f" (eşik {a.esik} bit).")
    print("Kopyaların kalan görsele Hamming uzaklığı dağılımı:",
          ", ".join(f"{d}:{n}" for d, n in enumerate(dagilim) if n))
    for sinif, (n, k) in sorted(sinif_ozeti.items(), key=lambda x: -x[1][1]):
        print(f"  {sinif:26s} {n:4d} görsel, {k:3d} fazlalık")
    if ornekler:
        print(f"Örnek pano: {ORNEK_PANO.relative_to(KOK)}")
    if a.kuru or not cikanlar:
        return
    for sinif, ad in sorted(cikanlar):
        hedef = KOPYA_KLASORU / sinif
        hedef.mkdir(parents=True, exist_ok=True)
        yeni, k = hedef / ad, 1
        while yeni.exists():                             # aynı ad daha önce kenara alınmışsa üzerine yazma
            yeni, k = hedef / f"{Path(ad).stem}_{k}{Path(ad).suffix}", k + 1
        (REFERANS_KLASORU / sinif / ad).rename(yeni)
    silinen = kaynak_satirlarini_cikar(cikanlar)
    print(f"{len(cikanlar)} görsel {KOPYA_KLASORU.relative_to(KOK)} altına taşındı, "
          f"kaynaklar.csv'den {silinen} satır çıkarıldı.")


if __name__ == "__main__":
    main()
