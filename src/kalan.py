"""Bölmede kalan yemek miktarı (yüzde): doluluk seviyesi + alan, iki aşamalı.

Neden iki aşama
---------------
Yemek atığını ölçen ticari sistemler (Winnow, Leanpath, Orbisk, KITRO) miktarı kameradan değil
çöp kutusunun altındaki teraziden alır; kamera yalnızca yemeğin ne olduğunu söyler. Terazisiz
çalışan okul/yemekhane araştırmalarında iki yol vardır:
  * Görsel tahmin (quarter-waste / fotoğrafla tahmin): eğitimli bir gözlemci tabağa bakıp kalanı
    birkaç seviyeden birine koyar (hepsi kaldı / yarısı / hiç kalmadı ...). Tartıyla karşılaştırıldığında
    toplu sonuçlarda güvenilir bulunmuştur.
  * Alan oranı: yemeğin fotoğraftaki alanı, aynı yemeğin TAM porsiyonunun alanıyla oranlanır
    (Piccoli vd. 2026, üniversite yemekhanesi: kütle = alan x yemeğe özgü katsayı; katsayı birkaç
    dolu tepsiden öğrenilir).
Bizim tepsilerde alan oranı yalnızca çelikten renkçe ayrışan yemeklerde çalışıyor (fasulye, şnitzel,
püre, mercimek). Pilav, yoğurt, açık renkli çorbalar çeliğe çok yakın: dolu bölmede bile alan ~0 çıkıyor.
Bu yüzden:
  1. Seviye (her yemekte): src.doluluk modeli bölmenin tamamına bakar -> dolu / kismen / bitmis.
     Bu, görsel tahmin yönteminin otomatik hâlidir.
  2. Miktar: bitmis -> %0, dolu -> %100. "Kısmen" ise
       - alanı ölçülebilen yemekte: alan / o yemeğin tam porsiyon alanı (%10-%90 aralığına kırpılır,
         çünkü seviye zaten "ne dolu ne bitmiş" diyor),
       - ölçülemeyen yemekte: eğitim tepsilerindeki "kısmen" bölmelerin tipik kalanı (tam_porsiyon.json
         "kismen_yuzde"; dosya yoksa %50, görsel tahmindeki "yarısı kaldı").
Doluluk modeli yoksa eski yöntem: alan / tam porsiyon alanı.

Tam porsiyon alanları tools/tam_porsiyon.py ile etiketli dolu bölmelerden ölçülür.
"""

import cv2
import numpy as np

KISMEN_VARSAYILAN = 50.0
KISMEN_ALT, KISMEN_UST = 10.0, 90.0

# Çorba kenar kontrolü (corba_kenar_olcumu): bölmelerin duvarları eğimli olduğu için çorba azaldıkça sıvı
# yüzeyi kenardan içeri çekilir ve eğimli çelik duvar bir şerit olarak görünür. Etiketli çorba bölmelerinde
# (düzeltilmiş 1200x800 tepside) doluluk modelinin "hiç yenmemiş" dediği gerçekten dolu bölmelerde yüzey
# kenardan en çok 49 piksel içerideydi; dibi görünen / az kalan bölmelerde 55-62 piksel. Eşik ikisinin arası.
CORBA_KENAR_ESIGI = 52.0
CORBA_RENK_FARKI_MIN = 10.0     # çorbanın rengi çelikten bu kadar (Lab) uzak değilse ölçüm yapılmaz

YONTEM_ADLARI = {
    "seviye": "seviye",
    "seviye+alan": "seviye + alan",
    "alan": "alan",
}


def tam_alan_orani(yemek, bolme, tp):
    """Yemeğin tam porsiyonunun bölme alanına oranı ve alanın bu yemekte güvenilir olup olmadığı.

    Dönüş: (oran, olculebilir). Yemek "olculemeyen" listesindeyse alan bu yemekte kullanılmaz.
    """
    if yemek in tp.get("olculemeyen", ()):
        return None, False
    oran = tp.get("yemekler", {}).get(yemek)
    if oran:
        return float(oran), True
    return float(tp.get("bolmeler", {}).get(bolme) or tp.get("varsayilan_oran", 0.85)), False


def corba_mu(yemek):
    return bool(yemek) and yemek.endswith("_corbasi")


def corba_kenar_olcumu(wb_bgr, bolme_maskesi, duvar_maskesi, merkez_payi=70):
    """Çorba yüzeyinin bölme kenarından ne kadar içeride olduğu (piksel, düzeltilmiş tepside).

    Çorbanın rengi bölmenin ortasından (kenardan merkez_payi piksel içeriden), çeliğin rengi tepsi
    duvarlarından (medyan Lab) alınır; her piksel hangisine yakınsa ona atanır (en yakın merkez sınıflandırıcı,
    L kanalı yarı ağırlıklı: çelikteki parlamalar parlaklığı çok değiştirir). En büyük çorba bölgesinin
    sınırındaki piksellerin bölme kenarına uzaklığının (uzaklık dönüşümü) medyanı ölçüdür.
    Dönüş: {"kenar_px", "yuzey_orani", "renk_farki"}; ölçülemezse kenar_px None.
    """
    lab = cv2.cvtColor(cv2.medianBlur(wb_bgr, 7), cv2.COLOR_BGR2LAB).astype(np.float32)
    agirlik = np.array([0.5, 1.0, 1.0], np.float32)
    celik = np.median(lab[duvar_maskesi > 0], axis=0)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merkez_payi + 1,) * 2)
    merkez = cv2.erode(bolme_maskesi, cekirdek) > 0
    if not merkez.any():
        return {"kenar_px": None, "yuzey_orani": None, "renk_farki": None}
    corba = np.median(lab[merkez], axis=0)
    renk_farki = float(np.linalg.norm((corba - celik) * agirlik))
    d_corba = np.linalg.norm((lab - corba) * agirlik, axis=2)
    d_celik = np.linalg.norm((lab - celik) * agirlik, axis=2)
    maske = ((d_corba < d_celik) & (bolme_maskesi > 0)).astype(np.uint8) * 255
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(maske)
    if n < 2 or renk_farki < CORBA_RENK_FARKI_MIN:
        return {"kenar_px": None, "yuzey_orani": None, "renk_farki": round(renk_farki, 1)}
    maske = ((etiket == 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)
    uzaklik = cv2.distanceTransform((bolme_maskesi > 0).astype(np.uint8), cv2.DIST_L2, 5)
    sinir = cv2.morphologyEx(maske, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return {"kenar_px": round(float(np.median(uzaklik[sinir])), 1),
            "yuzey_orani": round(float((maske > 0).sum() / (bolme_maskesi > 0).sum()), 3),
            "renk_farki": round(renk_farki, 1)}


def corba_seviyesini_duzelt(seviye, yemek, olcum, esik=CORBA_KENAR_ESIGI):
    """Doluluk modeli çorbaya "dolu" dediyse ama yüzey kenardan çok içerideyse (duvar görünüyor) "kismen".

    Tepeden çekilmiş 2B fotoğrafta 3 cm'lik çorba ile dibe yayılmış 3 mm'lik çorba aynı renkte görünür;
    model bunları karıştırabiliyor. Eğimli duvarların görünürlüğü seviyenin geometrik bir ipucudur.
    Dönüş: (yeni seviye, düzeltildi mi)
    """
    if seviye == "dolu" and corba_mu(yemek) and olcum and olcum.get("kenar_px") is not None \
            and olcum["kenar_px"] > esik:
        return "kismen", True
    return seviye, False


def kalan_tahmini(seviye, alan_orani, yemek, bolme, tp):
    """Bir bölmenin kalan yüzdesi.

    seviye: "dolu" / "kismen" / "bitmis" ya da None (doluluk modeli yok)
    alan_orani: bölütmenin bulduğu yemek pikseli / bölme pikseli (0-1)
    yemek: tanınan sınıf (None olabilir); tp: tam_porsiyon_yukle() çıktısı
    Dönüş: {"kalan_yuzde", "kalan_yontemi", "alan_yuzde"}
      alan_yuzde: alanın tam porsiyona oranı (%), alan bu yemekte ölçülemiyorsa None
    """
    oran, olculebilir = tam_alan_orani(yemek, bolme, tp)
    alan_yuzde = min(100.0, 100.0 * alan_orani / oran) if oran else None
    if seviye is None:                                   # eski yöntem: yalnızca alan
        return {"kalan_yuzde": round(alan_yuzde or 0.0, 1), "kalan_yontemi": "alan",
                "alan_yuzde": None if alan_yuzde is None else round(alan_yuzde, 1)}
    if seviye == "bitmis":
        kalan, yontem = 0.0, "seviye"
    elif seviye == "dolu":
        kalan, yontem = 100.0, "seviye"
    elif olculebilir and alan_orani > 0:
        kalan, yontem = min(KISMEN_UST, max(KISMEN_ALT, alan_yuzde)), "seviye+alan"
    else:
        kalan, yontem = float(tp.get("kismen_yuzde", KISMEN_VARSAYILAN)), "seviye"
    return {"kalan_yuzde": round(kalan, 1), "kalan_yontemi": yontem,
            "alan_yuzde": round(alan_yuzde, 1) if olculebilir and alan_yuzde is not None else None}


def yuzdeden_seviye(yuzde, bitmis_ust=15.0, dolu_alt=85.0):
    """Yüzdeyi üç seviyeye çevirir (yalnızca alan yöntemini seviye etiketleriyle ölçmek için)."""
    if yuzde < bitmis_ust:
        return "bitmis"
    return "dolu" if yuzde >= dolu_alt else "kismen"
