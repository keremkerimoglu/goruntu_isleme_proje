"""Menü verisi: ad normalleştirme, SQLite veritabanı ve sonuç kaydı.

Aylık menü (tarih, sıra, yemek adı) satırları SQLite'a yazılır. Aynı yemek
listede farklı yazılabilir ("TAVUK SUYU ÇORBA" / "Tavuk Suyu Çorbası",
"KRE.MANTAR" / "Kremalı Mantar"). Bu yüzden adlar önce kurallarla
normalleştirilir, sonra bulanık eşleştirmeyle (rapidfuzz) mevcut sınıflara
bağlanır; böylece her yemek tek bir sınıf kimliği alır (ör. "mercimek_corbasi").

Menüdeki satır sırası kategoriyi verir:
  1: çorba, 2: ana yemek, 3: yan yemek (pilav, makarna, erişte),
  4: ek (tatlı, yoğurt, turşu, salata, meyve). Ayran bardakta geldiği için
  "icecek" kategorisine alınır ve tepside bir bölmeye atanmaz.

Kullanım (komut satırı):
    python -m src.menu yukle data/menu/aralik_2026.csv
    python -m src.menu goster 2026-12-10
"""
import argparse
import csv
import sqlite3
import sys
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from src.tray_template import KOK

VERITABANI = KOK / "data" / "yemekhane.db"

SIRA_KATEGORI = {1: "corba", 2: "ana", 3: "yan", 4: "ek"}
ICECEKLER = {"ayran"}
KISALTMALAR = {"kre.": "kremalı ", "kre ": "kremalı "}
BENZERLIK_ESIGI = 90  # 0-100; bu skorun üstündeki adlar aynı yemek sayılır

try:  # rapidfuzz yoksa standart kütüphanedeki difflib kullanılır
    from rapidfuzz import fuzz

    def benzerlik(a, b):
        return fuzz.ratio(a, b)
except ImportError:  # pragma: no cover
    def benzerlik(a, b):
        return 100 * SequenceMatcher(None, a, b).ratio()


# --------------------------------------------------------------------------
# Ad normalleştirme
# --------------------------------------------------------------------------
def tr_kucuk(metin):
    """Türkçe küçük harf: I -> ı, İ -> i (Python'un lower() bunu yanlış yapar)."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def tr_baslik(metin):
    """Her kelimenin ilk harfi büyük, Türkçe i/ı kurallarıyla."""
    def buyut(h):
        return {"i": "İ", "ı": "I"}.get(h, h.upper())
    return " ".join(buyut(k[0]) + k[1:] for k in metin.split() if k)


def normal_ad(ham):
    """Ham menü adını karşılaştırılabilir küçük harfli biçime getirir."""
    ad = tr_kucuk(ham.strip())
    for kisa, uzun in KISALTMALAR.items():
        ad = ad.replace(kisa, uzun)
    ad = " ".join(ad.split())
    if ad.endswith(" çorba"):  # "tavuk suyu çorba" -> "tavuk suyu çorbası"
        ad += "sı"
    return ad


def sinif_kimligi(ad):
    """ASCII sınıf kimliği: "mercimek çorbası" -> "mercimek_corbasi"."""
    tablo = str.maketrans("çğıöşüâî", "cgiosuai")
    return "_".join(tr_kucuk(ad).translate(tablo).split())


def kategori_bul(sira, ad):
    if normal_ad(ad) in ICECEKLER:
        return "icecek"
    return SIRA_KATEGORI.get(int(sira), "ek")


class SinifEslestirici:
    """Normalleştirilmiş adları mevcut sınıflara bulanık eşleştirmeyle bağlar."""

    def __init__(self, mevcut=None):
        self.siniflar = dict(mevcut or {})   # normal_ad -> sinif_kimligi

    def eslestir(self, ham):
        ad = normal_ad(ham)
        if ad in self.siniflar:
            return self.siniflar[ad], ad
        if self.siniflar:
            en_iyi = max(self.siniflar, key=lambda m: benzerlik(ad, m))
            if benzerlik(ad, en_iyi) >= BENZERLIK_ESIGI:
                self.siniflar[ad] = self.siniflar[en_iyi]
                return self.siniflar[ad], en_iyi
        self.siniflar[ad] = sinif_kimligi(ad)
        return self.siniflar[ad], ad


# --------------------------------------------------------------------------
# Veritabanı
# --------------------------------------------------------------------------
SEMA = """
CREATE TABLE IF NOT EXISTS siniflar (
    sinif TEXT PRIMARY KEY,     -- ör. mercimek_corbasi
    ad    TEXT NOT NULL         -- ör. Mercimek Çorbası
);
CREATE TABLE IF NOT EXISTS menu (
    tarih    TEXT NOT NULL,     -- YYYY-AA-GG
    sira     INTEGER NOT NULL,
    ham_ad   TEXT NOT NULL,
    sinif    TEXT NOT NULL REFERENCES siniflar(sinif),
    kategori TEXT NOT NULL,     -- corba / ana / yan / ek / icecek
    PRIMARY KEY (tarih, sira)
);
CREATE TABLE IF NOT EXISTS sonuclar (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    zaman       TEXT NOT NULL,  -- kayıt zamanı
    tarih       TEXT NOT NULL,  -- menü tarihi
    kaynak      TEXT,           -- dosya adı / "kamera" / "simulasyon"
    bolme       TEXT NOT NULL,
    sinif       TEXT,
    kalan_yuzde REAL,
    guven       REAL
);
"""


def baglan(yol=VERITABANI):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(yol)
    db.executescript(SEMA)
    return db


def satirlari_yukle(db, satirlar):
    """[(tarih, sira, ham_ad), ...] satırlarını veritabanına yazar."""
    mevcut = {normal_ad(ad): s for s, ad in db.execute("SELECT sinif, ad FROM siniflar")}
    es = SinifEslestirici(mevcut)
    for tarih, sira, ham in satirlar:
        sinif, kanonik = es.eslestir(ham)
        db.execute("INSERT OR IGNORE INTO siniflar VALUES (?, ?)", (sinif, tr_baslik(kanonik)))
        db.execute("INSERT OR REPLACE INTO menu VALUES (?, ?, ?, ?, ?)",
                   (tarih, int(sira), ham, sinif, kategori_bul(sira, ham)))
    db.commit()


def csv_yukle(db, csv_yolu):
    """tarih,sira,ad sütunlu CSV dosyasını yükler. Dönüş: satır sayısı."""
    with open(csv_yolu, encoding="utf-8") as f:
        satirlar = [(r["tarih"], r["sira"], r["ad"]) for r in csv.DictReader(f)]
    satirlari_yukle(db, satirlar)
    return len(satirlar)


def gunun_menusu(db, tarih):
    """[{"sinif", "ad", "kategori", "sira"}, ...] — o günün yemekleri."""
    q = """SELECT m.sinif, s.ad, m.kategori, m.sira FROM menu m
           JOIN siniflar s USING (sinif) WHERE m.tarih = ? ORDER BY m.sira"""
    return [{"sinif": r[0], "ad": r[1], "kategori": r[2], "sira": r[3]}
            for r in db.execute(q, (str(tarih),))]


def menulu_tarihler(db):
    return [r[0] for r in db.execute("SELECT DISTINCT tarih FROM menu ORDER BY tarih")]


def tum_siniflar(db, tepside=True):
    """Ay boyunca geçen tüm sınıflar (tepside=True: içecekler hariç)."""
    q = "SELECT DISTINCT sinif FROM menu" + (" WHERE kategori != 'icecek'" if tepside else "")
    return sorted(r[0] for r in db.execute(q))


def ay_menusu(db):
    """Tüm ayın yemekleri ve kategorileri: [{"sinif", "kategori"}, ...] (tekrarsız).

    Menü kısıtı kapalıyken aday kümesi budur. Bir yemek farklı günlerde
    farklı kategoride geçerse (nadiren) her kategoriyle ayrı satır döner.
    """
    q = "SELECT DISTINCT sinif, kategori FROM menu ORDER BY sinif"
    return [{"sinif": s, "kategori": k} for s, k in db.execute(q)]


def sinif_adlari(db):
    return dict(db.execute("SELECT sinif, ad FROM siniflar"))


def sonuc_kaydet(db, tarih, kaynak, bolme_sonuclari):
    """bolme_sonuclari: {bolme: {"sinif", "kalan_yuzde", "guven"}}"""
    zaman = datetime.now().isoformat(timespec="seconds")
    for bolme, s in bolme_sonuclari.items():
        db.execute("INSERT INTO sonuclar (zaman, tarih, kaynak, bolme, sinif, kalan_yuzde, guven) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (zaman, str(tarih), kaynak, bolme, s.get("sinif"), s.get("kalan_yuzde"), s.get("guven")))
    db.commit()


def israf_ozeti(db, tarih, kaynak_haric=None):
    """Bir günün yemek bazında israf özeti.

    Dönüş: [(sinif, tepsi_sayisi, toplam_kalan_porsiyon, ortalama_kalan_yuzde), ...]
    toplam_kalan_porsiyon: kalan yüzdelerin toplamı / 100 (kaç porsiyonluk yemek çöpe gitti)
    """
    q = """SELECT sinif, COUNT(*), SUM(kalan_yuzde) / 100.0, AVG(kalan_yuzde)
           FROM sonuclar WHERE tarih = ? AND sinif IS NOT NULL"""
    params = [str(tarih)]
    if kaynak_haric:
        q += " AND kaynak != ?"
        params.append(kaynak_haric)
    q += " GROUP BY sinif ORDER BY 3 DESC"
    return db.execute(q, params).fetchall()


def main(argv=None):
    p = argparse.ArgumentParser(description="Menü veritabanı araçları")
    alt = p.add_subparsers(dest="komut", required=True)
    y = alt.add_parser("yukle", help="CSV menüyü veritabanına yükle")
    y.add_argument("csv")
    g = alt.add_parser("goster", help="Bir günün menüsünü göster")
    g.add_argument("tarih", help="YYYY-AA-GG")
    a = p.parse_args(argv)
    db = baglan()
    if a.komut == "yukle":
        n = csv_yukle(db, a.csv)
        print(f"{n} satır yüklendi -> {VERITABANI}")
        print(f"Toplam sınıf: {len(tum_siniflar(db))} (içecekler hariç)")
    elif a.komut == "goster":
        menu = gunun_menusu(db, a.tarih)
        if not menu:
            sys.exit(f"{a.tarih} için menü yok.")
        for m in menu:
            print(f"{m['sira']}. {m['ad']:<22} {m['kategori']:<7} ({m['sinif']})")


if __name__ == "__main__":
    main()
