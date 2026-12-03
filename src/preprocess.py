"""Ön işleme (hattın 1. adımı): gürültü azaltma, beyaz dengesi, kontrast.

Ekibin NumPy ile yazdığı algoritmalar:
  * konvolusyon2d  : 2B konvolüsyon (kenar yansıtmalı dolgu)
  * gauss_cekirdegi: 1B Gauss çekirdeği
  * gauss_filtresi : ayrılabilir Gauss filtresi (önce yatay, sonra dikey 1B konvolüsyon)
  * gri_dunya      : gray-world beyaz dengesi

CLAHE için OpenCV kullanılır (yalnızca Lab'ın L kanalına uygulanır).
Kendi yazdığımız fonksiyonlar tests/ altında OpenCV karşılıklarıyla
karşılaştırılır.
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------
# Konvolüsyon ve Gauss filtresi
# --------------------------------------------------------------------------
def konvolusyon2d(goruntu, cekirdek):
    """Tek kanallı görüntü için 2B konvolüsyon (NumPy).

    Çıktı(y, x) = sum_{i,j} G(y + i - r_y, x + j - r_x) * K(i, j)

    Not: Bu, sinyal işlemedeki tanımda çekirdeğin ters çevrilmiş hâlidir
    (korelasyon). OpenCV'nin filter2D fonksiyonu da aynı şekilde çalışır;
    Gauss gibi simetrik çekirdeklerde ikisi aynı sonucu verir.
    Kenarlarda görüntü aynalanarak doldurulur (OpenCV BORDER_REFLECT_101).
    """
    g = np.asarray(goruntu, dtype=np.float32)
    k = np.asarray(cekirdek, dtype=np.float32)
    ry, rx = k.shape[0] // 2, k.shape[1] // 2
    dolgu = np.pad(g, ((ry, ry), (rx, rx)), mode="reflect")
    cikti = np.zeros_like(g)
    # Her çekirdek elemanı için kaydırılmış görüntü * ağırlık toplanır.
    # (Piksel piksel döngüden çok daha hızlıdır; sonuç aynıdır.)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            if k[i, j] != 0:
                cikti += k[i, j] * dolgu[i:i + g.shape[0], j:j + g.shape[1]]
    return cikti


def gauss_cekirdegi(sigma, boyut=None):
    """1B Gauss çekirdeği: g(x) = exp(-x^2 / (2 sigma^2)), toplamı 1'e normalize.

    boyut verilmezse OpenCV ile aynı kural kullanılır (8 bit görüntü):
    boyut = yuvarla(6 * sigma + 1), tek sayıya tamamlanır (yani +-3 sigma).
    """
    if boyut is None:
        boyut = int(np.floor(6 * sigma + 1 + 0.5)) | 1
    r = boyut // 2
    x = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def gauss_filtresi(goruntu, sigma=1.0, boyut=None):
    """Ayrılabilir Gauss filtresi.

    2B Gauss çekirdeği iki 1B çekirdeğin dış çarpımıdır: G(x, y) = g(x) g(y).
    Bu yüzden önce satırlar, sonra sütunlar 1B çekirdekle filtrelenir;
    k x k yerine 2k çarpma yapılır. Çok kanallı görüntüde her kanal ayrı işlenir.
    """
    g1 = gauss_cekirdegi(sigma, boyut)
    goruntu = np.asarray(goruntu, dtype=np.float32)
    if goruntu.ndim == 3:
        return np.dstack([gauss_filtresi(goruntu[:, :, c], sigma, boyut)
                          for c in range(goruntu.shape[2])])
    yatay = konvolusyon2d(goruntu, g1[None, :])
    return konvolusyon2d(yatay, g1[:, None])


# --------------------------------------------------------------------------
# Beyaz dengesi ve kontrast
# --------------------------------------------------------------------------
def gri_dunya(goruntu, maske=None):
    """Gray-world beyaz dengesi.

    Varsayım: sahnenin ortalama rengi gridir. Her kanal, kanal ortalaması
    tüm kanalların ortalamasına eşit olacak şekilde ölçeklenir:
        k_c = ortalama(R, G, B) / ortalama(c)
    Çelik tepsi zaten gri olduğu için bu varsayım tepsi fotoğraflarında
    iyi çalışır. maske verilirse ortalamalar yalnızca o bölgeden alınır
    (örneğin yalnızca tepsi duvarlarından).
    """
    g = np.asarray(goruntu, dtype=np.float32)
    pikseller = g[maske > 0] if maske is not None else g.reshape(-1, 3)
    kanal_ort = pikseller.mean(axis=0)
    katsayi = kanal_ort.mean() / np.maximum(kanal_ort, 1e-6)
    return np.clip(g * katsayi, 0, 255).astype(np.uint8)


def clahe(goruntu, kirpma=2.0, izgara=(8, 8)):
    """CLAHE (kontrast sınırlı uyarlamalı histogram eşitleme), L kanalında.

    Görüntü küçük karolara bölünür, her karoda histogram eşitlenir ve
    histogram tepeleri `kirpma` ile sınırlanır (gürültü aşırı büyümesin).
    Renk bozulmasın diye yalnızca Lab'ın L (parlaklık) kanalına uygulanır.
    """
    lab = cv2.cvtColor(goruntu, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=kirpma, tileGridSize=izgara).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def yeniden_boyutlandir(goruntu, uzun_kenar=1600):
    """Uzun kenarı en fazla `uzun_kenar` piksel olacak şekilde küçültür.

    Telefon fotoğrafları 4000 px'e kadar çıkabilir; tespit ve düzeltme için
    bu kadar çözünürlük gerekmez, işlem süresini kısaltır.
    """
    olcek = uzun_kenar / max(goruntu.shape[:2])
    if olcek >= 1:
        return goruntu
    return cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)


def on_isle(goruntu, sigma=1.0, beyaz_dengesi=True, kontrast=True, maske=None):
    """Ön işleme hattı. Ara adımları da döndürür (arayüzde göstermek için).

    Dönüş: (sonuc, {"gauss": ..., "beyaz_dengesi": ..., "clahe": ...})
    """
    adimlar = {}
    g = np.clip(gauss_filtresi(goruntu, sigma), 0, 255).astype(np.uint8)
    adimlar["gauss"] = g
    if beyaz_dengesi:
        g = gri_dunya(g, maske)
        adimlar["beyaz_dengesi"] = g
    if kontrast:
        g = clahe(g)
        adimlar["clahe"] = g
    return g, adimlar
