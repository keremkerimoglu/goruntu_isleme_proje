"""Sentetik tepsi üretici: doğru değeri bilinen test görüntüleri.

Her görüntü için:
  1. Her bölmeye günün menüsünden (kategorisine uygun) bir yemek atanır.
     Yemek dokusu referans görselin ortasından (yemek bölgesi; tabak ve masa
     kenarları hariç) kırpılıp bölmeye, düzensiz kenarlı bir
     "porsiyon" şeklinde yapıştırılır; kenarlar yumuşatılır, hafif gölge eklenir.
  2. Yemeğin rastgele %0-90'ı düzensiz lekeler halinde silinir (artık) ve
     altındaki tepsi (şablon) geri getirilir.
  3. Telefon çekimini taklit etmek için tepsi bir arka plana rastgele
     perspektif ve dönmeyle yerleştirilir; parlaklık, renk sıcaklığı,
     bulanıklık ve gürültü eklenir.
  4. Doğru değerler JSON'a yazılır: tepsi köşeleri, bölme-yemek eşleşmesi,
     gerçek kalan yüzde. Yemek maskesi (şablon koordinatında) PNG olarak
     kaydedilir; segmentasyonun IoU'su buna göre ölçülür.

Yemek dokuları data/referans/<sinif>/*.jpg altındaki referans görsellerden
alınır. Bir sınıf için görsel yoksa yalnızca TEST AMAÇLI prosedürel doku
(renkli gürültü) üretilir; bu dokular gerçek yemeğe benzemez, sadece hattın
uçtan uca çalıştığını ve ölçüm kodunu sınamak içindir.

Kullanım:
    python -m src.simulate --tarih 2026-12-10 --adet 100
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.classify import BOLME_KATEGORILERI
from src.segment import tam_porsiyon_yukle
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle

REFERANS_KLASORU = KOK / "data" / "referans"
GORSEL_UZANTILARI = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------------------------------
# Dokular
# --------------------------------------------------------------------------
def referans_gorselleri(sinif, klasor=REFERANS_KLASORU, ayrim="referans"):
    """Bir sınıfın referans görsel yolları.

    ayrim="referans" -> data/referans/<sinif>/*  (eğitim, %70)
    ayrim="test"     -> data/referans/<sinif>/test/*  (yalnızca değerlendirme, %30)
    """
    k = Path(klasor) / sinif
    if ayrim == "test":
        k = k / "test"
    if not k.is_dir():
        return []
    return sorted(p for p in k.iterdir() if p.suffix.lower() in GORSEL_UZANTILARI)


# Test günü (10 Aralık) yemekleri ve birkaç yaygın yemek için yaklaşık renkler (BGR)
PROSEDUREL_RENKLER = {
    "mercimek_corbasi": ((40, 140, 230), 6, 0.0),   # (renk, doku ölçeği, şerit oranı)
    "ezogelin_corbasi": ((40, 100, 200), 6, 0.0),
    "ispanak": ((30, 90, 40), 3, 0.0),
    "eriste": ((120, 205, 235), 4, 0.6),
    "makarna": ((110, 200, 240), 5, 0.5),
    "yogurt": ((235, 240, 245), 10, 0.0),
    "pirinc_pilavi": ((215, 235, 245), 2, 0.0),
    "bulgur_pilavi": ((90, 150, 190), 2, 0.0),
    "izmir_kofte": ((40, 60, 160), 8, 0.0),
    "kuru_fasulye": ((50, 80, 170), 4, 0.0),
    "tursu": ((60, 150, 110), 6, 0.0),
}


def _sinif_tohumu(sinif):
    return int(hashlib.md5(sinif.encode()).hexdigest()[:8], 16)


def prosedurel_doku(sinif, h, w, rng):
    """YALNIZCA TEST İÇİN: sınıfa özgü renk ve gürültü dokusu.

    Bilinen sınıflar için yaklaşık bir renk, diğerleri için sınıf adından
    türetilen sabit bir renk kullanılır. Gürültünün ölçeği sınıfa göre
    değişir (ince taneli pilav / iri lekeli köfte); bazı sınıflara şerit
    (makarna, erişte) eklenir.
    """
    if sinif in PROSEDUREL_RENKLER:
        renk, olcek, serit = PROSEDUREL_RENKLER[sinif]
    else:
        r = np.random.default_rng(_sinif_tohumu(sinif))
        renk = tuple(int(c) for c in r.integers(30, 230, 3))
        olcek, serit = int(r.integers(2, 10)), float(r.random() < 0.3) * 0.5
    taban = np.empty((h, w, 3), np.float32)
    taban[:] = renk
    gurultu = rng.normal(0, 1, (h // olcek + 2, w // olcek + 2, 1)).astype(np.float32)
    gurultu = cv2.resize(gurultu, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, None]
    doku = taban * (1 + 0.18 * gurultu)
    if serit > 0:
        cizgi = np.zeros((h, w), np.float32)
        for _ in range(int(serit * h * w / 3000)):
            x, y = rng.integers(0, w), rng.integers(0, h)
            aci = rng.uniform(0, np.pi)
            u = rng.integers(25, 60)
            cv2.line(cizgi, (int(x), int(y)), (int(x + u * np.cos(aci)), int(y + u * np.sin(aci))), 1.0, 7)
        doku *= (1 - 0.25 * cv2.GaussianBlur(cizgi, (5, 5), 0))[:, :, None]
    return np.clip(doku, 0, 255).astype(np.uint8)


def yemek_bolgesi(g, rng, oran=(0.5, 0.7), kayma=0.1):
    """Yemek fotoğrafının ortasındaki bölgeyi kırpar (yapıştırılacak doku buradan alınır).

    İnternetten gelen yemek fotoğraflarında yemek genelde ortadadır; kenarlarda tabak
    kenarı, masa, el ya da video kapağı yazısı bulunur. Bu yüzden doku, görselin
    ortasından rastgele boyutta (kenarların %50-70'i) ve küçük bir kaymayla (±%10)
    alınır; böylece tepsi bölmesine tabak ya da masa yapıştırılmaz.
    """
    h, w = g.shape[:2]
    s = rng.uniform(*oran)
    ch, cw = max(8, int(h * s)), max(8, int(w * s))
    cy = h / 2 + rng.uniform(-kayma, kayma) * h
    cx = w / 2 + rng.uniform(-kayma, kayma) * w
    y0 = int(np.clip(cy - ch / 2, 0, h - ch))
    x0 = int(np.clip(cx - cw / 2, 0, w - cw))
    return g[y0:y0 + ch, x0:x0 + cw]


def doku_al(sinif, h, w, rng, ayrim="referans"):
    """Bölmeyi dolduracak h x w doku: referans görselden rastgele kırpım, yoksa prosedürel."""
    yollar = referans_gorselleri(sinif, ayrim=ayrim)
    if not yollar:
        return prosedurel_doku(sinif, h, w, rng), "prosedurel"
    yol = yollar[rng.integers(len(yollar))]
    g = yemek_bolgesi(cv2.imread(str(yol)), rng)
    # Yemek bölgesini bölmeyi kaplayacak kadar büyüt, sonra rastgele kırp ve aynala
    olcek = max(h / g.shape[0], w / g.shape[1]) * rng.uniform(1.0, 1.4)
    g = cv2.resize(g, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_LINEAR)
    y0 = rng.integers(0, g.shape[0] - h + 1)
    x0 = rng.integers(0, g.shape[1] - w + 1)
    g = g[y0:y0 + h, x0:x0 + w]
    if rng.random() < 0.5:
        g = g[:, ::-1]
    return np.ascontiguousarray(g), yol.name


# --------------------------------------------------------------------------
# Şekiller
# --------------------------------------------------------------------------
def puruzsuz_gurultu(h, w, rng, olcek=40):
    """Düşük frekanslı rastgele alan: küçük gürültü büyütülüp bulanıklaştırılır."""
    g = rng.normal(0, 1, (max(2, h // olcek), max(2, w // olcek))).astype(np.float32)
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(g, (0, 0), olcek / 3)


def porsiyon_maskesi(bolme, oran, rng):
    """Bölme içinde, alanın `oran` kadarını kaplayan düzensiz kenarlı porsiyon.

    Bölme kenarına uzaklık (merkez yüksek) + düşük frekanslı gürültü toplanır,
    en yüksek `oran` kadar piksel seçilir. Kenarlar dalgalı olur, ortası dolu kalır.
    """
    icerde = bolme > 0
    uzak = cv2.distanceTransform(bolme, cv2.DIST_L2, 5)
    uzak = uzak / max(uzak.max(), 1)
    skor = uzak + 0.35 * puruzsuz_gurultu(*bolme.shape, rng)
    esik = np.quantile(skor[icerde], 1 - oran)
    return ((skor > esik) & icerde).astype(np.uint8) * 255


def artik_maskesi(porsiyon, kalan, rng):
    """Porsiyonun `kalan` oranı kalacak şekilde düzensiz lekelerle silme.

    Düşük frekanslı gürültüde en yüksek değerli `kalan` kadar yemek pikseli
    tutulur; böylece silinen kısım düz bir dilim değil, lekeler olur.
    """
    icerde = porsiyon > 0
    if kalan >= 1:
        return porsiyon.copy()
    if kalan <= 0:
        return np.zeros_like(porsiyon)
    alan = puruzsuz_gurultu(*porsiyon.shape, rng, olcek=int(rng.integers(25, 70)))
    esik = np.quantile(alan[icerde], 1 - kalan)
    return ((alan > esik) & icerde).astype(np.uint8) * 255


# --------------------------------------------------------------------------
# Arka plan ve fotoğraf bozulmaları
# --------------------------------------------------------------------------
def arka_plan(h, w, rng):
    """Masa benzeri arka plan: ahşap (yatay damarlı) veya düz renkli yüzey."""
    if rng.random() < 0.6:
        renk = np.array([rng.uniform(40, 90), rng.uniform(90, 140), rng.uniform(140, 200)], np.float32)
        damar = puruzsuz_gurultu(h, w // 8 + 2, rng, olcek=6)
        damar = cv2.resize(damar, (w, h))
        g = renk * (1 + 0.15 * damar[:, :, None])
    else:
        renk = rng.uniform(60, 220, 3).astype(np.float32)
        g = renk * (1 + 0.05 * puruzsuz_gurultu(h, w, rng, 80)[:, :, None])
    return np.clip(g, 0, 255).astype(np.uint8)


def fotograf_gibi(tepsi, rng, cikti_boyutu=(1200, 1600)):
    """Düzeltilmiş tepsiyi rastgele perspektifle bir arka plana yerleştirir.

    Dönüş: (fotoğraf, köşeler) — köşeler, şablonun sol-üst, sağ-üst, sağ-alt,
    sol-alt köşelerinin fotoğraftaki yerleri (doğru değer).
    """
    th, tw = tepsi.shape[:2]
    W, H = cikti_boyutu
    dikey = rng.random() < 0.5            # telefon dik tutulmuş, tepsi 90° dönük
    if dikey:
        tw_, th_ = th, tw
    else:
        W, H = H, W
        tw_, th_ = tw, th
    olcek = rng.uniform(0.70, 0.90) * min(W / tw_, H / th_)
    cx, cy = W / 2 + rng.uniform(-0.05, 0.05) * W, H / 2 + rng.uniform(-0.05, 0.05) * H
    aci = np.deg2rad(rng.uniform(-12, 12) + (90 if dikey else 0) + (180 if rng.random() < 0.5 else 0))
    yarim = np.array([[-tw / 2, -th / 2], [tw / 2, -th / 2], [tw / 2, th / 2], [-tw / 2, th / 2]]) * olcek
    R = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]])
    koseler = yarim @ R.T + [cx, cy]
    # Perspektif: her köşeyi tepsi boyutunun %0-6'sı kadar rastgele kaydır
    koseler += rng.normal(0, 0.03, (4, 2)) * olcek * max(tw, th)
    koseler = koseler.astype(np.float32)

    kaynak = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    M = cv2.getPerspectiveTransform(kaynak, koseler)
    foto = arka_plan(H, W, rng)
    yamuk = cv2.warpPerspective(tepsi, M, (W, H))
    maske = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), M, (W, H))
    maske = cv2.GaussianBlur(maske, (3, 3), 0).astype(np.float32)[:, :, None] / 255
    foto = (foto * (1 - maske) + yamuk * maske).astype(np.float32)

    # Işık: parlaklık, renk sıcaklığı (mavi-kırmızı dengesi), yumuşak gölge
    foto *= rng.uniform(0.75, 1.2)
    sicaklik = rng.uniform(-0.12, 0.12)
    foto[:, :, 0] *= 1 - sicaklik
    foto[:, :, 2] *= 1 + sicaklik
    foto *= (1 + 0.15 * puruzsuz_gurultu(H, W, rng, 300))[:, :, None]
    foto = np.clip(foto, 0, 255).astype(np.uint8)
    # Bulanıklık ve sensör gürültüsü
    s = rng.uniform(0.3, 1.5)
    foto = cv2.GaussianBlur(foto, (0, 0), s)
    foto = np.clip(foto + rng.normal(0, rng.uniform(1, 5), foto.shape), 0, 255).astype(np.uint8)
    return foto, koseler


# --------------------------------------------------------------------------
# Tepsi üretimi
# --------------------------------------------------------------------------
def yemek_ata(gunun_menusu, rng):
    """Her analiz bölmesine kategorisine uygun bir yemek atar.

    İki ana bölmeye ana ve yan yemek rastgele sırayla konur. İçecekler
    (ayran) tepsiye konmaz; ek yemeği olmayan günde tatlı bölmesi boş kalır.
    """
    def kategoride(kat):
        return [m["sinif"] for m in gunun_menusu if m["kategori"] in kat]
    atama = {}
    for bolme, kat in BOLME_KATEGORILERI.items():
        if bolme.startswith("ana_yemek"):
            continue
        adaylar = kategoride(kat)
        atama[bolme] = adaylar[rng.integers(len(adaylar))] if adaylar else None
    ana = kategoride({"ana"}) + kategoride({"yan"})
    rng.shuffle(ana)
    atama["ana_yemek_1"] = ana[0] if len(ana) > 0 else None
    atama["ana_yemek_2"] = ana[1] if len(ana) > 1 else None
    return atama


def tepsi_uret(gunun_menusu, rng, sablon=None, bilgi=None, tam_porsiyon=None,
               kalan_araligi=(0.0, 0.9), ayrim="referans", bos_olasilik=0.1):
    """Tek bir sentetik tepsi üretir.

    Dönüş: (foto, duz, yemek_maskesi, kayit)
      foto: telefon fotoğrafı benzeri görüntü
      duz: perspektifsiz tepsi (şablon koordinatı)
      yemek_maskesi: şablon koordinatında kalan yemek pikselleri (0/255)
      kayit: doğru değerler sözlüğü (JSON'a yazılır)
    """
    bilgi = bilgi or bolmeleri_yukle()
    sablon = sablonu_yukle(renkli=True) if sablon is None else sablon
    tp = tam_porsiyon or tam_porsiyon_yukle()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    atama = yemek_ata(gunun_menusu, rng)

    duz = sablon.astype(np.float32)
    toplam_maske = np.zeros(sablon.shape[:2], np.uint8)
    kayit_bolmeler = {}
    for ad, bolme in bolmeler.items():
        sinif = atama.get(ad)
        if sinif is None:
            kayit_bolmeler[ad] = {"sinif": None, "kalan_yuzde": 0.0}
            continue
        oran = tp.get("yemekler", {}).get(sinif) or tp.get("bolmeler", {}).get(ad) or tp.get("varsayilan_oran", 0.85)
        porsiyon = porsiyon_maskesi(bolme, oran, rng)
        # Bazı tepsilerde bölme tamamen boşaltılmış olsun (kalan %0)
        kalan = 0.0 if rng.random() < bos_olasilik else rng.uniform(*kalan_araligi)
        artik = artik_maskesi(porsiyon, kalan, rng)

        x, y, w, h = cv2.boundingRect(bolme)
        doku, kaynak = doku_al(sinif, h, w, rng, ayrim=ayrim)
        tam = np.zeros_like(duz)
        tam[y:y + h, x:x + w] = doku

        # Yumuşak kenar (alfa) ve yemeğin çevresine hafif gölge
        alfa = cv2.GaussianBlur(artik, (0, 0), 1.5).astype(np.float32)[:, :, None] / 255
        golge = cv2.GaussianBlur(artik, (0, 0), 8).astype(np.float32)[:, :, None] / 255
        duz = duz * (1 - 0.25 * golge * (1 - alfa))
        duz = duz * (1 - alfa) + tam * alfa

        tam_px = oran * (bolme > 0).sum()
        kayit_bolmeler[ad] = {
            "sinif": sinif,
            "doku_kaynagi": kaynak,
            "kalan_yuzde": round(float(100 * (artik > 0).sum() / tam_px), 2),
            "hedef_kalan": round(float(kalan), 3),
        }
        toplam_maske |= artik

    duz = np.clip(duz, 0, 255).astype(np.uint8)
    foto, koseler = fotograf_gibi(duz, rng)
    kayit = {"koseler": koseler.round(2).tolist(), "bolmeler": kayit_bolmeler}
    return foto, duz, toplam_maske, kayit


def main(argv=None):
    from src import menu as menu_mod

    p = argparse.ArgumentParser(description="Sentetik tepsi üretici")
    p.add_argument("--tarih", default="2026-12-10", help="menü tarihi (YYYY-AA-GG)")
    p.add_argument("--adet", type=int, default=100)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--cikti", default=None, help="varsayılan: data/sentetik/<tarih>")
    p.add_argument("--ayrim", default="test", choices=["referans", "test"],
                   help="doku kaynağı: değerlendirme için 'test' görselleri (varsayılan)")
    a = p.parse_args(argv)

    db = menu_mod.baglan()
    gunun_menusu = menu_mod.gunun_menusu(db, a.tarih)
    if not gunun_menusu:
        raise SystemExit(f"{a.tarih} için menü yok. Önce: python -m src.menu yukle data/menu/aralik_2026.csv")
    cikti = Path(a.cikti) if a.cikti else KOK / "data" / "sentetik" / a.tarih
    cikti.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(a.tohum)
    sablon, bilgi, tp = sablonu_yukle(renkli=True), bolmeleri_yukle(), tam_porsiyon_yukle()
    prosedurel = set()
    for i in range(a.adet):
        foto, _, maske, kayit = tepsi_uret(gunun_menusu, rng, sablon, bilgi, tp, ayrim=a.ayrim)
        ad = f"sentetik_{i:03d}"
        kayit["tarih"] = a.tarih
        cv2.imwrite(str(cikti / f"{ad}.jpg"), foto, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(cikti / f"{ad}_maske.png"), maske)
        (cikti / f"{ad}.json").write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
        prosedurel |= {b["sinif"] for b in kayit["bolmeler"].values() if b.get("doku_kaynagi") == "prosedurel"}
    print(f"{a.adet} sentetik tepsi -> {cikti}")
    if prosedurel:
        print("UYARI: şu sınıflar için referans görsel yok, prosedürel test dokusu kullanıldı:",
              ", ".join(sorted(prosedurel)))


if __name__ == "__main__":
    main()
