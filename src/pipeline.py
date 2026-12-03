"""Uçtan uca tahmin hattı: fotoğraf -> bölme başına yemek adı ve kalan yüzde.

Adımlar (raporda ve arayüzde aynı sırayla gösterilir):
  1. Yeniden boyutlandırma
  2. Tepsi tespiti ve perspektif düzeltme (otomatik veya elle köşe)
  3. Ön işleme: Gauss filtresi, gray-world beyaz dengesi (tepsi duvarlarına göre), CLAHE
  4. Bölmeler: şablon maskeleri
  5. Yemek segmentasyonu ve kalan oran
  6. Öznitelik çıkarma ve k-NN (günün menüsü + bölme ipucu ile sınırlı)
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.classify import KNN, ana_bolmeleri_ayir, izinli_siniflar
from src.features import oznitelik_vektoru, renk_istatistikleri
from src.preprocess import on_isle, yeniden_boyutlandir
from src.segment import duvar_maskesi, kalan_oranlari, yemek_segmentasyonu
from src.simulate import porsiyon_maskesi, prosedurel_doku, referans_gorselleri
from src.tray_detect import otomatik_duzelt
from src.tray_template import bolme_maskeleri, bolmeleri_yukle, sablonu_yukle, tepsiyi_duzelt


# --------------------------------------------------------------------------
# Referans veritabanı ve sınıflandırıcı
# --------------------------------------------------------------------------
@dataclass
class ReferansKumesi:
    X: np.ndarray
    y: np.ndarray
    kaynak: dict = field(default_factory=dict)   # sinif -> "gorsel" / "prosedurel"
    lab: dict = field(default_factory=dict)      # sinif -> ortalama Lab (0-1)

    def acik_renkliler(self, l_min=0.75, renk_maks=0.06):
        """Ortalama rengi beyaza yakın sınıflar (yoğurt, pilav, sütlaç...).

        Segmentasyonda bu yemeklerin konabileceği bölmelerde beyaz yemek ipucu açılır.
        """
        return {s for s, (L, a, b) in self.lab.items()
                if L > l_min and np.hypot(a - 0.5, b - 0.5) < renk_maks}


def referans_kumesi(siniflar, grup="renk+doku", prosedurel_ornek=20, tohum=0, ayrim="referans"):
    """Her sınıfın referans görsellerinden öznitelik çıkarır.

    Referans görselin tamamı yemek kabul edilir (görseller yalnızca yemek
    bölgesi kalacak şekilde kırpılmıştır). Bir sınıf için görsel yoksa
    TEST AMAÇLI prosedürel dokular kullanılır ve kaynak="prosedurel" işaretlenir.
    """
    rng = np.random.default_rng(tohum)
    bilgi = bolmeleri_yukle()
    ornek_bolme = bolme_maskeleri(bilgi)["ana_yemek_1"]
    x, y_, w, h = cv2.boundingRect(ornek_bolme)
    X, Y, kaynak, lab = [], [], {}, {}
    for sinif in siniflar:
        yollar = referans_gorselleri(sinif, ayrim=ayrim)
        ornekler = []   # (görüntü, maske)
        if yollar:
            for yol in yollar:
                g = cv2.imread(str(yol))
                if g is not None:
                    ornekler.append((yeniden_boyutlandir(g, 400), None))
            kaynak[sinif] = "gorsel"
        else:
            for _ in range(prosedurel_ornek):
                doku = prosedurel_doku(sinif, h, w, rng)
                maske = porsiyon_maskesi(ornek_bolme[y_:y_ + h, x:x + w], rng.uniform(0.1, 0.8), rng)
                ornekler.append((doku, maske))
            kaynak[sinif] = "prosedurel"
        for g, maske in ornekler:
            X.append(oznitelik_vektoru(g, maske, grup))
            Y.append(sinif)
        if ornekler:
            lab[sinif] = np.mean([renk_istatistikleri(g, m)[:3] for g, m in ornekler], axis=0)
    return ReferansKumesi(np.array(X), np.array(Y), kaynak, lab)


def siniflandirici_hazirla(siniflar, grup="renk+doku", k=5, **kw):
    ref = referans_kumesi(siniflar, grup, **kw)
    return KNN(k=k).fit(ref.X, ref.y), ref


# --------------------------------------------------------------------------
# Tahmin
# --------------------------------------------------------------------------
def analiz_et(goruntu, gunun_menusu, knn, koseler=None, grup="renk+doku",
              menu_kisiti=True, bolme_ipucu=True, ay_menusu=None, bilgi=None, sablon=None,
              acik_renkli_siniflar=()):
    """Bir tepsi fotoğrafını analiz eder.

    goruntu: BGR fotoğraf
    gunun_menusu: menu.gunun_menusu çıktısı
    knn: eğitilmiş KNN
    koseler: verilirse elle seçilmiş köşeler (orijinal fotoğraf koordinatında);
             None ise tepsi otomatik bulunur.
    menu_kisiti / bolme_ipucu: deneyler için kısıtları kapatmaya yarar.
    ay_menusu: menü kısıtı kapalıyken kullanılacak tüm ayın yemekleri (sinif, kategori).
    acik_renkli_siniflar: beyaza yakın yemekler (ReferansKumesi.acik_renkliler()).

    Dönüş: sözlük — "bolmeler" (bölme başına sonuç) ve "ara" (ara adım görüntüleri)
    """
    bilgi = bilgi or bolmeleri_yukle()
    sablon = sablonu_yukle() if sablon is None else sablon
    ara = {"orijinal": goruntu}

    kucuk = yeniden_boyutlandir(goruntu, 1600)
    olcek = kucuk.shape[1] / goruntu.shape[1]
    if koseler is None:
        duz, M, tespit = otomatik_duzelt(kucuk, sablon, bilgi)
    else:
        duz, M, tespit = tepsiyi_duzelt(kucuk, np.float32(koseler) * olcek, sablon, bilgi)
    tespit["koseler_orijinal"] = (np.float32(tespit["koseler"]) / olcek).round(1).tolist()
    ara["duzeltilmis"] = duz

    duvar = duvar_maskesi(bilgi)
    on, on_adimlar = on_isle(duz, sigma=1.0, beyaz_dengesi=True, kontrast=True, maske=duvar)
    ara.update({f"on_{k}": v for k, v in on_adimlar.items()})

    analiz_bolmeleri = bolme_maskeleri(bilgi, sadece_analiz=True)
    izinli = {b: izinli_siniflar(b, gunun_menusu if menu_kisiti else ay_menusu, bolme_ipucu)
              for b in analiz_bolmeleri}
    # Bölmeye beyaz bir yemek konabiliyorsa o bölmede beyaz yemek ipucunu aç
    acik = [b for b, s in izinli.items() if s and set(s) & set(acik_renkli_siniflar)]

    seg = yemek_segmentasyonu(on_adimlar["beyaz_dengesi"], bilgi, acik_renkli=acik)
    ara["uzaklik"] = seg["uzaklik"]
    ara["maskeler"] = seg["maskeler"]
    tahminler, oylar = {}, {}
    for bolme, maske in seg["maskeler"].items():
        if (maske > 0).sum() < 200:
            # Bölme boş: yemek tanınamaz. Bölmeye tek bir yemek uyuyorsa onu yaz.
            adaylar = sorted(izinli[bolme] or [])
            tahminler[bolme] = adaylar[0] if len(adaylar) == 1 else None
            oylar[bolme] = {}
            continue
        # Öznitelikler CLAHE'siz (yalnızca beyaz dengeli) görüntüden alınır;
        # CLAHE yerel kontrastı değiştirdiği için renk ve doku histogramlarını bozar.
        v = oznitelik_vektoru(on_adimlar["beyaz_dengesi"], maske, grup)
        oylar[bolme] = knn.oylar(v, izinli[bolme])
        tahminler[bolme] = knn.predict([v], izinli[bolme])[0]
    ana_bolmeleri_ayir(tahminler, oylar, izinli)

    yemekler = {b: s for b, s in tahminler.items() if s}
    oranlar = kalan_oranlari(seg["maskeler"], bilgi, yemekler=yemekler)
    sonuc = {}
    for bolme in seg["maskeler"]:
        sonuc[bolme] = {
            "sinif": tahminler[bolme],
            "guven": round(float(oylar[bolme].get(tahminler[bolme], 0.0)), 2) if tahminler[bolme] else None,
            "oylar": oylar[bolme],
            "kalan_yuzde": round(oranlar[bolme]["kalan_yuzde"], 1),
            "yemek_piksel": oranlar[bolme]["yemek_piksel"],
            "esik": round(seg["esikler"][bolme], 2),
        }
    return {"bolmeler": sonuc, "tespit": tespit, "ara": ara, "homografi": M, "olcek": olcek}
