"""Otomatik tepsi tespiti: köşeleri elle seçmeden tepsiyi bulur.

Hattın 2. adımı. Fikir "aday üret, şablonla doğrula":

  1. Aday dörtgenler üç farklı yoldan üretilir:
     a) Kenar konturları: Canny -> genişletme -> dış konturlar ->
        dışbükey örtü -> approxPolyDP ile 4 köşe (veya minAreaRect).
     b) Arka plan modeli: fotoğrafın kenar şeridindeki renkler (masa, zemin)
        k-means ile modellenir; bu renklere uzak, ortadaki en büyük bölge
        tepsi kabul edilir.
     c) Şablon eşleştirme: şablonun kenar haritası farklı ölçek, oran ve
        açılarda fotoğrafın kenar haritası üzerinde kaydırılır (NCC).
  2. Her aday, 4 olası yönüyle düzeltilip şablonun kenar haritasıyla
     karşılaştırılır (tray_template.ncc). En iyi birkaç aday düşük
     çözünürlükte ince ayarlanır.
  3. Kazanan aday tray_template.tepsiyi_duzelt ile son ince ayardan geçer.

Tek bir yöntem her fotoğrafta işe yaramaz: tepsi ahşap masadaysa arka plan
modeli, tepsi başka tepsilerin üstündeyse şablon eşleştirme kazanır. Bu
yüzden adaylar birleştirilir ve karar her zaman şablona benzerlikle verilir.
"""
import cv2
import numpy as np

from src.tray_template import (bolmeleri_yukle, kenar_haritasi, koseleri_sirala,
                               sablonu_yukle, tepsiyi_duzelt, yerel_arama,
                               yonlu_benzerlik, yonlu_kenar)


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def kucult(goruntu, uzun_kenar):
    """Görüntüyü uzun kenarı `uzun_kenar` piksel olacak şekilde küçültür."""
    olcek = uzun_kenar / max(goruntu.shape[:2])
    return cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA), olcek


def delikleri_doldur(maske):
    """İkili maskedeki kapalı delikleri doldurur.

    Dışarıdan (0,0) noktasından taşma doldurması yapılır; dışarıdan
    ulaşılamayan siyah pikseller delik demektir.
    """
    h, w = maske.shape
    dolu = maske.copy()
    cv2.floodFill(dolu, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return maske | cv2.bitwise_not(dolu)


def maskeden_dortgenler(maske, olcek):
    """Bir bölge maskesinden 4 köşeli aday(lar) çıkarır (orijinal koordinatta).

    approxPolyDP, epsilon büyütülerek 4 köşe kalana kadar denenir. Tepsinin
    köşeleri yuvarlak olduğundan ayrıca en küçük döndürülmüş dikdörtgen
    (minAreaRect) de aday olarak eklenir.
    """
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return []
    ortu = cv2.convexHull(max(konturlar, key=cv2.contourArea))
    cevre = cv2.arcLength(ortu, True)
    adaylar = [cv2.boxPoints(cv2.minAreaRect(ortu)) / olcek]
    for eps in np.arange(0.01, 0.10, 0.005):
        yaklasik = cv2.approxPolyDP(ortu, eps * cevre, True)
        if len(yaklasik) == 4:
            adaylar.append(yaklasik.reshape(4, 2).astype(np.float32) / olcek)
            break
    return adaylar


# --------------------------------------------------------------------------
# 1a) Kenar konturlarından adaylar
# --------------------------------------------------------------------------
def kontur_adaylari(goruntu, calisma=600, min_alan=0.15):
    kucuk, olcek = kucult(goruntu, calisma)
    gri = cv2.GaussianBlur(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    adaylar = []
    for alt, ust in [(30, 90), (50, 150)]:
        kenar = cv2.dilate(cv2.Canny(gri, alt, ust), np.ones((3, 3), np.uint8), iterations=2)
        konturlar, _ = cv2.findContours(kenar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for k in konturlar:
            if cv2.contourArea(k) < min_alan * gri.size:
                continue
            dolu = cv2.drawContours(np.zeros_like(gri), [k], -1, 255, -1)
            adaylar += maskeden_dortgenler(dolu, olcek)
    return adaylar


# --------------------------------------------------------------------------
# 1b) Arka plan renk modelinden adaylar
# --------------------------------------------------------------------------
def arka_plan_adaylari(goruntu, calisma=400, min_alan=0.15):
    """Kenar şeridindeki renklere uzak, büyük ve ortadaki bölge = tepsi.

    Lab uzayında L (parlaklık) yarı ağırlıkla kullanılır; çelik yansımaları
    parlaklığı çok değiştirdiği için renk (a, b) daha güvenilirdir.
    """
    kucuk, olcek = kucult(goruntu, calisma)
    lab = cv2.cvtColor(cv2.GaussianBlur(kucuk, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 0.5
    h, w = lab.shape[:2]
    b = max(3, int(0.04 * min(h, w)))
    serit = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                            lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    # k-means++ başlangıcı OpenCV'nin genel rastgele sayı üretecini kullanır: tohum sabitlenmezse
    # aynı fotoğraf, daha önce kaç fotoğraf işlendiğine göre farklı köşeler (~40 piksel) verebiliyordu.
    # 10 deneme: en sıkı kümelenme seçilir, sonuç başlangıca daha az bağlı kalır.
    cv2.setRNGSeed(0)
    _, _, merkezler = cv2.kmeans(serit, 4, None, kriter, 10, cv2.KMEANS_PP_CENTERS)

    # Her pikselin en yakın arka plan rengine uzaklığı
    uzaklik = np.min(np.linalg.norm(lab[:, :, None, :] - merkezler[None, None], axis=3), axis=2)
    uzaklik = cv2.GaussianBlur(uzaklik, (9, 9), 0)
    u8 = np.clip(uzaklik * 255 / max(np.percentile(uzaklik, 99), 1e-6), 0, 255).astype(np.uint8)
    esik, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    adaylar = []
    for oran in (0.4, 0.6, 0.8, 1.0):  # Otsu eşiğinin birkaç kesri denenir
        maske = ((u8 > esik * oran) * 255).astype(np.uint8)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)
        maske = delikleri_doldur(maske)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
        n, etiket, ist, _ = cv2.connectedComponentsWithStats(maske)
        if n < 2:
            continue
        i = 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))
        if ist[i, cv2.CC_STAT_AREA] < min_alan * h * w:
            continue
        adaylar += maskeden_dortgenler((etiket == i).astype(np.uint8) * 255, olcek)
    return adaylar


# --------------------------------------------------------------------------
# 1c) Şablon eşleştirmeden adaylar
# --------------------------------------------------------------------------
def sablon_eslestirme_adaylari(goruntu, sablon_gri, calisma=320, en_iyi=6,
                               acilar=range(-15, 16, 5),
                               oranlar=np.arange(0.45, 1.0, 0.05),
                               en_boylar=(0.9, 1.0, 1.1)):
    """Şablon kenar haritasını ölçek/en-boy/açı/90° dönme üzerinde arar.

    cv2.matchTemplate(TM_CCOEFF_NORMED), her konum için NCC hesaplar.
    Perspektif burada modellenmez; bu adım yalnızca kaba bir başlangıç verir,
    perspektifi sonraki ince ayar düzeltir.
    """
    gri, olcek = kucult(cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY), calisma)
    H, W = gri.shape
    kenar = kenar_haritasi(gri)
    sh, sw = sablon_gri.shape
    sonuclar = []
    for aci in acilar:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), aci, 1.0)
        kenar_d = cv2.warpAffine(kenar, R, (W, H)) if aci else kenar
        Rters = cv2.invertAffineTransform(R)
        for oran in oranlar:
            for eb in en_boylar:
                tw = oran * max(W, H)
                th = tw * sh / sw * eb
                if tw < 20 or th < 20:
                    continue
                T = kenar_haritasi(cv2.resize(sablon_gri, (int(tw), int(th)), interpolation=cv2.INTER_AREA))
                for rot in range(4):
                    Tr = np.ascontiguousarray(np.rot90(T, rot))
                    if Tr.shape[0] >= H or Tr.shape[1] >= W:
                        continue
                    _, skor, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(kenar_d, Tr, cv2.TM_CCOEFF_NORMED))
                    th_, tw_ = Tr.shape
                    dortgen = np.float32([[x, y], [x + tw_, y], [x + tw_, y + th_], [x, y + th_]])
                    # Döndürülmüş görüntüden orijinal (küçük) görüntüye, sonra tam boyuta
                    dortgen = cv2.transform(dortgen[None], Rters)[0] / olcek
                    sonuclar.append((skor, dortgen))
    sonuclar.sort(key=lambda t: -t[0])
    return [d for _, d in sonuclar[:en_iyi]]


# --------------------------------------------------------------------------
# 2) Adayları şablonla puanlama ve seçme
# --------------------------------------------------------------------------
class SablonKarsilastirici:
    """Bir dörtgeni düzeltip şablonla yöne duyarlı kenar benzerliğini ölçer.

    Düz kenar büyüklüğü NCC'si, yemek artıklarının kenarları yüzünden yanlış
    bir konumu doğru konum kadar yüksek puanlayabiliyor. |gx| ve |gy|
    ayrı karşılaştırılınca (tray_template.yonlu_benzerlik) doğru hizalama
    belirgin biçimde öne çıkıyor.
    """

    def __init__(self, gri, sablon, genislik, yukseklik, olcek=0.25):
        self.gri = gri
        self.w, self.h = int(genislik * olcek), int(yukseklik * olcek)
        self.hedef = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        kucuk = cv2.resize(sablon, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.sablon_harita = yonlu_kenar(kucuk)

    def __call__(self, koseler):
        M = cv2.getPerspectiveTransform(np.float32(koseler), self.hedef)
        duz = cv2.warpPerspective(self.gri, M, (self.w, self.h))
        return yonlu_benzerlik(yonlu_kenar(duz), self.sablon_harita)

    def en_iyi_yon(self, dortgen, ayna=False):
        """Dörtgenin 4 yönünü dener; (skor, o yönde sıralı köşeler) döndürür.

        ayna=True: köşe sırası ters çevrilir (saat yönünün tersi), homografi görüntüyü aynalar. Bazı tepsi
        modelleri bizimkinin ayna görüntüsüdür (kaşık bölmesi sağda, küçük bölme sol üstte); aynalanınca
        düzeltilmiş tepsi yine şablon düzenine gelir.
        """
        sirali = koseleri_sirala(dortgen)
        if ayna:
            sirali = sirali[::-1]
        adaylar = [np.roll(sirali, -k, axis=0).astype(np.float32) for k in range(4)]
        skorlar = [self(a) for a in adaylar]
        i = int(np.argmax(skorlar))
        return skorlar[i], adaylar[i]


AYNA_PAYI = 0.05   # aynalı yön ancak düz yönden bu kadar daha benzerse seçilir


def kadraj_adaylari(goruntu, paylar=(0.0, 0.02, 0.05)):
    """Tepsi kadrajı dolduruyorsa (yakın çekim, kenarları fotoğraftan taşmış) kontur ve arka plan
    adayları tepsinin tamamını bulamaz; fotoğrafın kendisi ve biraz içerisi aday olarak eklenir.
    Hangisinin seçileceğine yine şablon benzerliği ve ince ayar karar verir."""
    h, w = goruntu.shape[:2]
    return [np.float32([[w * p, h * p], [w * (1 - p) - 1, h * p], [w * (1 - p) - 1, h * (1 - p) - 1], [w * p, h * (1 - p) - 1]])
            for p in paylar]


def kenar_orani(dortgen):
    """Karşılıklı kenar ortalamalarının oranı (uzun / kısa). Tepsimizde 1,5; gerçek çekimlerde 1,2-1,7."""
    d = koseleri_sirala(np.float32(dortgen))
    kenar = [float(np.linalg.norm(d[(i + 1) % 4] - d[i])) for i in range(4)]
    a, b = (kenar[0] + kenar[2]) / 2, (kenar[1] + kenar[3]) / 2
    return max(a, b) / max(min(a, b), 1e-6)


def makul_mu(dortgen, goruntu_boyutu, min_alan=0.10, maks_oran=2.1):
    """Çok küçük, içbükey, kendini kesen ya da tepsi için fazla uzun (ör. yalnızca üst sıra bölmeleri)
    dörtgenleri eler."""
    d = np.float32(dortgen)
    h, w = goruntu_boyutu
    alan = cv2.contourArea(koseleri_sirala(d))
    return (cv2.isContourConvex(koseleri_sirala(d).reshape(-1, 1, 2)) and alan >= min_alan * h * w
            and kenar_orani(d) <= maks_oran)


def tepsiyi_bul(goruntu, sablon=None, bilgi=None, kac_aday=4):
    """Fotoğraftaki tepsinin 4 köşesini otomatik bulur.

    Dönüş: (koseler, rapor)
      koseler: 4x2 dizi (orijinal görüntü koordinatı), şablon yönünde sıralı
      rapor: aday sayıları, en iyi adayın kaynağı ve benzerlik skorları
    """
    bilgi = bilgi or bolmeleri_yukle()
    genislik, yukseklik = bilgi["boyut"]
    sablon = sablonu_yukle() if sablon is None else sablon
    gri = cv2.cvtColor(goruntu, cv2.COLOR_BGR2GRAY)

    adaylar = ([("kontur", d) for d in kontur_adaylari(goruntu)]
               + [("arka_plan", d) for d in arka_plan_adaylari(goruntu)]
               + [("kadraj", d) for d in kadraj_adaylari(goruntu)]
               + [("sablon_eslestirme", d) for d in sablon_eslestirme_adaylari(goruntu, sablon)])
    adaylar = [(k, d) for k, d in adaylar if makul_mu(d, gri.shape)]
    if not adaylar:
        raise ValueError("Tepsi adayı bulunamadı; köşeleri elle seçin.")

    # Hızlı puan: 300x200 çözünürlükte, 4 yön; ayrıca 4 aynalı yön
    karsilastir = SablonKarsilastirici(gri, sablon, genislik, yukseklik, olcek=0.25)
    birim = max(goruntu.shape[:2]) / 2048
    adimlar = tuple(max(1, int(a * birim)) for a in (64, 32, 16, 8, 4))

    def en_iyisi(ayna):
        # En iyi birkaç aday büyük adımlarla ince ayarlanır.
        # Adımlar görüntü boyutuna göre ölçeklenir (2048 px için 64 -> 4 piksel).
        puanli = sorted(((*karsilastir.en_iyi_yon(d, ayna), kaynak) for kaynak, d in adaylar), key=lambda t: -t[0])
        inceltilmis = [(*yerel_arama(k, karsilastir, adimlar)[::-1], kaynak, s) for s, k, kaynak in puanli[:kac_aday]]
        s2, k2, kaynak, s = max(inceltilmis, key=lambda t: t[0])
        return s2, kaynak, k2, s, puanli

    duz_sonuc, ayna_sonuc = en_iyisi(False), en_iyisi(True)
    # Ayna, düz yönden açıkça iyiyse seçilir: bizim tepsimizde de bazı aynalı yönler (üst ve alt sıra
    # yer değiştirmiş) kenar benzerliğinde düz yöne yakın puan alabiliyor.
    aynali = ayna_sonuc[0] > duz_sonuc[0] + AYNA_PAYI
    s2, kaynak, koseler, s, puanli = ayna_sonuc if aynali else duz_sonuc

    rapor = {
        "aday_sayisi": {ad: sum(1 for a, _ in adaylar if a == ad)
                        for ad in ("kontur", "arka_plan", "kadraj", "sablon_eslestirme")},
        "kazanan_kaynak": kaynak,
        "benzerlik_ilk": round(float(s), 3),
        "benzerlik_ince_ayar": round(float(s2), 3),
        "denenen_adaylar": [(a, round(float(p), 3)) for p, _, a in puanli[:kac_aday]],
        "aynali": bool(aynali),
        "benzerlik_duz": round(float(duz_sonuc[0]), 3),
        "benzerlik_ayna": round(float(ayna_sonuc[0]), 3),
    }
    return np.float32(koseler), rapor


def otomatik_duzelt(goruntu, sablon=None, bilgi=None):
    """Tepsiyi bulur ve şablon boyutunda düzeltir (köşe tıklamadan tam hat).

    Dönüş: (duzeltilmis, homografi, sonuc) — sonuc, tray_template.tepsiyi_duzelt
    çıktısına "tespit" anahtarıyla tespit raporu eklenmiş halidir.
    """
    koseler, rapor = tepsiyi_bul(goruntu, sablon, bilgi)
    # Yön tespitte zaten seçildi; burada yalnızca tam çözünürlükte son ince ayar.
    duz, M, sonuc = tepsiyi_duzelt(goruntu, koseler, sablon=sablon, bilgi=bilgi, yon_ara=False)
    sonuc["tespit"] = rapor
    return duz, M, sonuc
