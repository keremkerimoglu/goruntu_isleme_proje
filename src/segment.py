"""Yemek segmentasyonu ve kalan oran hesabı (hattın 4. adımı).

Düzeltilmiş tepsi görüntüsünde her bölmedeki yemek pikselleri, boş çelik
tepsi zemininden ayrılır:

  1. Çeliğin rengi aynı fotoğraftaki tepsi duvarlarından (bölmeler arası
     şeritler ve kenar) öğrenilir. Böylece ışık ve beyaz dengesi her
     fotoğrafta yeniden ölçülmüş olur.
  2. Her pikselin Lab uzayında çelik renginden "uzaklığı" hesaplanır.
     Çelik gri olduğu için a ve b (renk) kanalları belirleyicidir; L
     (parlaklık) yansımalar yüzünden çok değiştiğinden düşük ağırlık alır.
  3. Uzaklık haritası Otsu ile eşiklenir (kendi yazdığımız otsu_esigi).
     Boş bölmede Otsu yine de bir eşik bulacağı için, duvarlardaki
     uzaklık dağılımından alt sınır konur.
  4. Açma (gürültüyü siler) ve kapama (delikleri doldurur) uygulanır
     (kendi yazdığımız asindir / genislet).
  5. Bağlı bileşen analiziyle çok küçük parçalar atılır.

Kalan oran = yemek pikselleri / tam porsiyon pikselleri x 100
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle

TAM_PORSIYON_YOLU = KOK / "data" / "tepsi" / "tam_porsiyon.json"


# --------------------------------------------------------------------------
# Otsu eşikleme (NumPy)
# --------------------------------------------------------------------------
def otsu_esigi(degerler, kutu=256):
    """Otsu yöntemiyle eşik bulur.

    Değerler iki sınıfa (eşik altı / üstü) ayrılır ve sınıflar arası
    varyansı en büyük yapan eşik seçilir:
        sigma_b^2(t) = w0(t) * w1(t) * (mu0(t) - mu1(t))^2
    w: sınıfın olasılığı, mu: sınıfın ortalaması. Tüm t'ler için
    kümülatif toplamlarla tek geçişte hesaplanır.

    degerler: 0-255 arası uint8 dizi (veya o aralıkta sayılar).
    Dönüş: eşik (bu değerden BÜYÜK pikseller ön plan kabul edilir;
    OpenCV THRESH_BINARY ile aynı kural).
    """
    d = np.asarray(degerler).ravel()
    hist = np.bincount(np.clip(d, 0, kutu - 1).astype(np.int64), minlength=kutu).astype(np.float64)
    p = hist / max(hist.sum(), 1)
    seviyeler = np.arange(kutu)
    w0 = np.cumsum(p)                    # eşik ve altı sınıfın olasılığı
    w1 = 1 - w0
    m = np.cumsum(p * seviyeler)         # kümülatif ortalama
    m_toplam = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m / w0
        mu1 = (m_toplam - m) / w1
        varyans = w0 * w1 * (mu0 - mu1) ** 2
    varyans = np.nan_to_num(varyans)
    return int(np.argmax(varyans))


# --------------------------------------------------------------------------
# Morfoloji (NumPy): aşınma, genleşme, açma, kapama
# --------------------------------------------------------------------------
def disk(r):
    """Yarıçapı r olan disk şeklinde yapı elemanı (0/1)."""
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def _kaydirmalar(eleman):
    r_y, r_x = eleman.shape[0] // 2, eleman.shape[1] // 2
    return [(i - r_y, j - r_x) for i in range(eleman.shape[0])
            for j in range(eleman.shape[1]) if eleman[i, j]]


def genislet(maske, eleman):
    """Genleşme (dilation): yapı elemanının değdiği herhangi bir piksel 1
    ise sonuç 1'dir. Eleman konumlarına kaydırılmış maskelerin VEYA'sı.
    """
    m = np.asarray(maske) > 0
    r_y, r_x = eleman.shape[0] // 2, eleman.shape[1] // 2
    dolgu = np.pad(m, ((r_y, r_y), (r_x, r_x)), constant_values=False)
    h, w = m.shape
    sonuc = np.zeros_like(m)
    for dy, dx in _kaydirmalar(eleman):
        sonuc |= dolgu[r_y + dy:r_y + dy + h, r_x + dx:r_x + dx + w]
    return sonuc.astype(np.uint8) * 255


def asindir(maske, eleman):
    """Aşınma (erosion): yapı elemanının değdiği TÜM pikseller 1 ise sonuç 1.
    Kaydırılmış maskelerin VE'si. Görüntü dışı 1 kabul edilir (OpenCV
    varsayılanıyla aynı; kenara değen nesneler kenardan aşınmaz).
    """
    m = np.asarray(maske) > 0
    r_y, r_x = eleman.shape[0] // 2, eleman.shape[1] // 2
    dolgu = np.pad(m, ((r_y, r_y), (r_x, r_x)), constant_values=True)
    h, w = m.shape
    sonuc = np.ones_like(m)
    for dy, dx in _kaydirmalar(eleman):
        sonuc &= dolgu[r_y + dy:r_y + dy + h, r_x + dx:r_x + dx + w]
    return sonuc.astype(np.uint8) * 255


def acma(maske, eleman):
    """Açma = aşınma + genleşme: elemandan küçük gürültü parçalarını siler."""
    return genislet(asindir(maske, eleman), eleman)


def kapama(maske, eleman):
    """Kapama = genleşme + aşınma: elemandan küçük delik ve boşlukları doldurur."""
    return asindir(genislet(maske, eleman), eleman)


# --------------------------------------------------------------------------
# Çelik zemin modeli ve uzaklık haritası
# --------------------------------------------------------------------------
def duvar_maskesi(bilgi=None, pay=10):
    """Tepsinin bölme olmayan kısmı (bölmeler arası şeritler ve kenar).

    Bölme sınırlarındaki eğimli yüzeyler karışmasın diye `pay` piksel
    içeride kalan kısım alınır.
    """
    bilgi = bilgi or bolmeleri_yukle()
    tum = np.zeros(bilgi["boyut"][::-1], np.uint8)
    for m in bolme_maskeleri(bilgi).values():
        tum |= m
    duvar = cv2.erode(255 - tum, np.ones((2 * pay + 1, 2 * pay + 1), np.uint8))
    # Görüntünün en dış birkaç pikselini at (perspektif düzeltme artıkları).
    duvar[:pay], duvar[-pay:], duvar[:, :pay], duvar[:, -pay:] = 0, 0, 0, 0
    return duvar


def celik_uzakligi(duz_bgr, duvar, l_agirlik=0.15):
    """Her pikselin çelik zemin renginden ölçeklenmiş Lab uzaklığı.

    Çelik rengi duvar piksellerinin medyanıyla, yayılımı MAD (medyan mutlak
    sapma) ile tahmin edilir; medyan, duvara taşmış yemek lekelerinden
    ortalamaya göre çok daha az etkilenir.
        d = sqrt( ((a - a0)/s_a)^2 + ((b - b0)/s_b)^2 + l_agirlik * ((L - L0)/s_L)^2 )
    Dönüş: (uzaklık haritası [float32], model sözlüğü)
    """
    lab = cv2.cvtColor(duz_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pikseller = lab[duvar > 0]
    medyan = np.median(pikseller, axis=0)
    mad = np.median(np.abs(pikseller - medyan), axis=0) * 1.4826  # normal dağılımda MAD -> sigma
    s = np.maximum(mad, [8.0, 1.5, 1.5])  # çok küçük sigmalar gürültüyü büyütmesin
    fark = (lab - medyan) / s
    d = np.sqrt(fark[:, :, 1] ** 2 + fark[:, :, 2] ** 2 + l_agirlik * fark[:, :, 0] ** 2)
    return d, {"lab_medyan": medyan.round(1).tolist(), "lab_sigma": s.round(2).tolist()}


# --------------------------------------------------------------------------
# Segmentasyon
# --------------------------------------------------------------------------
def tam_porsiyon_yukle(yol=TAM_PORSIYON_YOLU):
    """Bölme başına tam porsiyonun kapladığı piksel oranı.

    Dosya yoksa varsayılan: bölme alanının %85'i. Dolu tepsi fotoğrafları
    toplandığında tools/tam_porsiyon.py bu dosyayı gerçek ölçümle üretir.
    """
    yol = Path(yol)
    if yol.exists():
        return json.loads(yol.read_text(encoding="utf-8"))
    return {"varsayilan_oran": 0.85, "bolmeler": {}}


def acik_renk_maskesi(duz_bgr, duvar, ic, l_min=190, renk_maks=12, acma_r=7):
    """Beyaz / açık renkli yemekler için ek ipucu (yoğurt, pilav, sütlaç).

    Bu yemekler çelik gibi neredeyse renksizdir; renk uzaklığı onları
    ayıramaz. Ayırt edici tek özellikleri daha parlak olmalarıdır:
        L > max(l_min, duvarların %97'lik parlaklığı)  ve  renk doygunluğu < renk_maks
    Çelikteki parlama (yansıma) ince şeritler halindedir; r=7'lik açma
    bu şeritleri siler, yemek lekesi gibi geniş alanları bırakır.
    """
    lab = cv2.cvtColor(duz_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    doygunluk = np.sqrt((lab[:, :, 1] - 128) ** 2 + (lab[:, :, 2] - 128) ** 2)
    esik = max(l_min, float(np.percentile(L[duvar > 0], 97)))
    beyaz = ((L > esik) & (doygunluk < renk_maks) & (ic > 0)).astype(np.uint8) * 255
    return acma(beyaz, disk(acma_r))


def yemek_segmentasyonu(duz_bgr, bilgi=None, kenar_payi=12, min_esik=4.0,
                        acma_r=3, kapama_r=6, min_parca=0.004, acik_renkli=()):
    """Düzeltilmiş tepside her analiz bölmesi için yemek maskesi çıkarır.

    acik_renkli: bu bölmelerde beyaz yemek ipucu da kullanılır (acik_renk_maskesi).
    Hangi bölmelerde açılacağına günün menüsü karar verir: bölmeye konabilecek
    yemek açık renkliyse (ör. 10 Aralık'ta tatlı bölmesindeki yoğurt).

    Dönüş: sözlük
      "maskeler": {bolme: 0/255 maske}
      "uzaklik": uzaklık haritası (görselleştirme için 0-255)
      "esikler": {bolme: kullanılan eşik} (ölçeklenmiş uzaklık birimi)
      "otsu_esikleri": {bolme: Otsu'nun bulduğu eşik}
      "taban_esik": duvarlardan gelen alt sınır
      "model": çelik renk modeli
    """
    bilgi = bilgi or bolmeleri_yukle()
    duvar = duvar_maskesi(bilgi)
    d, model = celik_uzakligi(duz_bgr, duvar)

    # Uzaklık 0-255 aralığına taşınır: 1 birim = 8 gri seviye, 32 birimde doyar.
    olcek = 8.0
    d8 = np.clip(d * olcek, 0, 255).astype(np.uint8)

    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    ic = {ad: cv2.erode(m, np.ones((2 * kenar_payi + 1,) * 2, np.uint8)) for ad, m in bolmeler.items()}

    # Alt sınır: duvar piksellerinin %99'u bu uzaklığın altında kalmalı.
    # Boş bölmede Otsu gürültüyü ikiye böler; alt sınır bunu engeller.
    duvar_alt = float(np.percentile(d8[duvar > 0], 99))
    taban = max(duvar_alt, min_esik * olcek)

    # Otsu her bölmede ayrı çalışır: koyu renkli bir yemek (ör. salçalı
    # sulu yemek) eşiği yükseltip başka bölmedeki soluk yemeği (makarna)
    # kaybettirmesin.
    esikler, otsu_esikleri = {}, {}
    on_plan = np.zeros_like(duvar)
    for ad, m in ic.items():
        otsu = otsu_esigi(d8[m > 0])
        otsu_esikleri[ad] = otsu / olcek
        esikler[ad] = max(otsu, taban) / olcek
        on_plan |= ((d8 > max(otsu, taban)) & (m > 0)).astype(np.uint8) * 255
    on_plan = acma(on_plan, disk(acma_r))
    for ad in acik_renkli:
        if ad in ic:
            on_plan |= acik_renk_maskesi(duz_bgr, duvar, ic[ad])
    on_plan = kapama(on_plan, disk(kapama_r))

    maskeler = {}
    for ad, m in ic.items():
        parca = on_plan & m
        # Bağlı bileşenler: bölme alanının min_parca'sından küçük olanlar atılır.
        n, etiket, ist, _ = cv2.connectedComponentsWithStats(parca, connectivity=8)
        alan_esigi = min_parca * (m > 0).sum()
        temiz = np.zeros_like(parca)
        for i in range(1, n):
            if ist[i, cv2.CC_STAT_AREA] >= alan_esigi:
                temiz[etiket == i] = 255
        maskeler[ad] = temiz

    return {"maskeler": maskeler, "uzaklik": d8, "esikler": esikler, "taban_esik": taban / olcek,
            "otsu_esikleri": otsu_esikleri, "model": model, "ic_maskeler": ic}


def kalan_oranlari(maskeler, bilgi=None, tam_porsiyon=None, yemekler=None):
    """Her bölme için kalan yüzde.

    tam porsiyon pikselleri = bölme alanı x oran; oran önce yemeğe göre
    (tam_porsiyon["yemekler"][yemek]), yoksa bölmeye göre, yoksa varsayılandan alınır.
    Sonuç 0-100 aralığına kırpılır.
    """
    bilgi = bilgi or bolmeleri_yukle()
    tp = tam_porsiyon or tam_porsiyon_yukle()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    sonuc = {}
    for ad, maske in maskeler.items():
        yemek = (yemekler or {}).get(ad)
        oran = (tp.get("yemekler", {}).get(yemek)
                or tp.get("bolmeler", {}).get(ad)
                or tp.get("varsayilan_oran", 0.85))
        tam = oran * (bolmeler[ad] > 0).sum()
        yemek_px = int((maske > 0).sum())
        sonuc[ad] = {"yemek_piksel": yemek_px, "tam_porsiyon_piksel": int(tam),
                     "kalan_yuzde": float(min(100.0, 100.0 * yemek_px / max(tam, 1)))}
    return sonuc


def maskeleri_ciz(duz_bgr, maskeler, saydamlik=0.55):
    """Yemek maskelerini yeşil, sınırlarını sarı çizer."""
    cikti = duz_bgr.copy()
    for m in maskeler.values():
        alan = m > 0
        cikti[alan] = ((1 - saydamlik) * cikti[alan] + saydamlik * np.array([60, 220, 60])).astype(np.uint8)
        konturlar, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(cikti, konturlar, -1, (0, 255, 255), 2)
    return cikti
