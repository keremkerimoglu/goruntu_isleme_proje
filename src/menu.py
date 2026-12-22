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


_TR_ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"


def tr_sira_anahtari(metin):
    """Türkçe alfabe sırasıyla sıralama anahtarı (Ç, Ğ, İ, Ö, Ş, Ü doğru yere girer)."""
    return tuple(_TR_ALFABE.index(h) if h in _TR_ALFABE else 100 + ord(h) for h in tr_kucuk(str(metin)))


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
    guven       REAL,
    tepsi       INTEGER         -- aynı tepsinin bölmeleri aynı numarayı taşır
);
CREATE TABLE IF NOT EXISTS gun_bilgisi (
    tarih         TEXT PRIMARY KEY,
    servis_sayisi INTEGER        -- elle girilen servis (kişi) sayısı; boşsa tepsi sayısı kullanılır
);
"""


def baglan(yol=VERITABANI):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(yol)
    db.executescript(SEMA)
    # Eski veritabanlarında "tepsi" sütunu yoksa ekle
    sutunlar = {r[1] for r in db.execute("PRAGMA table_info(sonuclar)")}
    if "tepsi" not in sutunlar:
        db.execute("ALTER TABLE sonuclar ADD COLUMN tepsi INTEGER")
        db.commit()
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


# Sınıf kimliklerindeki ASCII sözcüklerin Türkçe yazımı (okunur_ad için)
TR_SOZCUKLER = {
    "corbasi": "çorbası", "pirinc": "pirinç", "puresi": "püresi", "snitzel": "şnitzel", "kofte": "köfte",
    "koftesi": "köftesi", "yogurt": "yoğurt", "yogurtlu": "yoğurtlu", "zeytinyagli": "zeytinyağlı",
    "tursu": "turşu", "sutlac": "sütlaç", "eriste": "erişte", "dugun": "düğün", "kremali": "kremalı",
    "kizartmasi": "kızartması", "sogan": "soğan", "boregi": "böreği", "borek": "börek", "kiymali": "kıymalı",
    "tatlisi": "tatlısı", "sehriye": "şehriye", "salatasi": "salatası", "salatalik": "salatalık",
    "haslanmis": "haşlanmış", "patlican": "patlıcan", "kabagi": "kabağı", "doner": "döner",
    "sote": "sote", "cig": "çiğ", "icli": "içli", "mucver": "mücver", "pirasa": "pırasa",
    "yesil": "yeşil", "sis": "şiş", "begendi": "beğendi", "hunkar": "hünkar", "cay": "çay",
    "kofteli": "köfteli", "bezelye": "bezelye", "gozleme": "gözleme", "kokorec": "kokoreç",
    "kemalpasa": "kemalpaşa", "asure": "aşure", "lahmacun": "lahmacun", "manti": "mantı",
    "mumbar": "mumbar", "yayla": "yayla", "sucuklu": "sucuklu", "turk": "türk", "kahvesi": "kahvesi",
    "kazandibi": "kazandibi", "karniyarik": "karnıyarık", "kisir": "kısır", "firin": "fırın",
    "pilavi": "pilavı", "yemegi": "yemeği", "kebabi": "kebabı", "dolmasi": "dolması", "sarmasi": "sarması",
    "lahanasi": "lahanası", "tatlisi_": "tatlısı", "sefasi": "sefası", "kizartma": "kızartma",
}


def okunur_ad(sinif):
    """Veritabanında adı olmayan sınıflar için okunur ad: "patates_puresi" -> "Patates Püresi"."""
    if not sinif:
        return "—"
    return tr_baslik(" ".join(TR_SOZCUKLER.get(s, s) for s in sinif.split("_")))


class _Adlar(dict):
    """Adı kayıtlı olmayan sınıflarda okunur_ad'a düşen sözlük."""

    def get(self, anahtar, varsayilan=None):
        if anahtar in self:
            return self[anahtar]
        return okunur_ad(anahtar) if anahtar else varsayilan

    def __missing__(self, anahtar):
        return okunur_ad(anahtar)


def sinif_adlari(db):
    return _Adlar(db.execute("SELECT sinif, ad FROM siniflar"))


def sonuc_kaydet(db, tarih, kaynak, bolme_sonuclari):
    """Bir tepsinin sonuçlarını kaydeder. Dönüş: tepsi numarası.

    bolme_sonuclari: {bolme: {"sinif", "kalan_yuzde", "guven"}}
    """
    zaman = datetime.now().isoformat(timespec="seconds")
    tepsi = (db.execute("SELECT MAX(tepsi) FROM sonuclar").fetchone()[0] or 0) + 1
    for bolme, s in bolme_sonuclari.items():
        db.execute("INSERT INTO sonuclar (zaman, tarih, kaynak, bolme, sinif, kalan_yuzde, guven, tepsi) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   (zaman, str(tarih), kaynak, bolme, s.get("sinif"), s.get("kalan_yuzde"), s.get("guven"), tepsi))
    db.commit()
    return tepsi


def gunun_tepsileri(db, tarih):
    """Bir güne kaydedilmiş tepsiler: [{bolme: {"sinif", "kalan_yuzde"}}, ...]

    Eski kayıtlarda tepsi numarası yoksa aynı zaman ve kaynağa sahip satırlar
    bir tepsi sayılır.
    """
    q = """SELECT COALESCE(CAST(tepsi AS TEXT), zaman || '|' || COALESCE(kaynak, '')), bolme, sinif, kalan_yuzde
           FROM sonuclar WHERE tarih = ? ORDER BY id"""
    tepsiler = {}
    for anahtar, bolme, sinif, kalan in db.execute(q, (str(tarih),)):
        tepsiler.setdefault(anahtar, {})[bolme] = {"sinif": sinif, "kalan_yuzde": kalan or 0.0}
    return list(tepsiler.values())


def gunun_kaynaklari(db, tarih):
    """Bir güne kaydedilmiş tepsilerin kaynak adları (dosya adı); toplu analiz aynı fotoğrafı ikinci kez eklemez."""
    return {k for (k,) in db.execute("SELECT DISTINCT kaynak FROM sonuclar WHERE tarih = ?", (str(tarih),)) if k}


def gunun_sonuclarini_sil(db, tarih):
    db.execute("DELETE FROM sonuclar WHERE tarih = ?", (str(tarih),))
    db.commit()


def servis_sayisi_oku(db, tarih):
    r = db.execute("SELECT servis_sayisi FROM gun_bilgisi WHERE tarih = ?", (str(tarih),)).fetchone()
    return r[0] if r else None


def servis_sayisi_yaz(db, tarih, sayi):
    """sayi=None: elle girilen değeri siler (tepsi sayısı kullanılır)."""
    db.execute("INSERT INTO gun_bilgisi (tarih, servis_sayisi) VALUES (?, ?) "
               "ON CONFLICT(tarih) DO UPDATE SET servis_sayisi = excluded.servis_sayisi", (str(tarih), sayi))
    db.commit()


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
