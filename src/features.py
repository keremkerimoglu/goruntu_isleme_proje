"""Öznitelik çıkarma (hattın 5. adımı): renk histogramı, LBP, renk istatistikleri.

Ekibin NumPy ile yazdığı algoritmalar:
  * renk_histogrami : maskeli HSV histogramı (H, S, V ayrı ayrı)
  * lbp             : Yerel İkili Örüntü (Local Binary Pattern), 8 komşu, r=1
  * lbp_uniform     : dönmeden bağımsız "uniform" LBP (riu2, 10 kod)
  * renk_istatistikleri : Lab ortalaması ve standart sapması

Tüm öznitelikler maskeyle (yalnızca yemek pikselleri) hesaplanır; böylece
bölmede ne kadar yemek kaldığı, öznitelikleri etkilemez.
"""
import cv2
import numpy as np

# Öznitelik grupları ve vektördeki boyutları (deneylerde grupları seçmek için)
H_KUTU, S_KUTU, V_KUTU = 18, 8, 8
LBP_KUTU = 10


# --------------------------------------------------------------------------
# Renk histogramı
# --------------------------------------------------------------------------
def histogram(degerler, kutu, aralik):
    """Tek boyutlu histogram (np.bincount ile), toplamı 1'e normalize.

    Bir değerin kutusu: floor((deger - alt) / (ust - alt) * kutu).
    cv2.calcHist ile aynı kutulama kuralıdır.
    """
    alt, ust = aralik
    d = np.asarray(degerler, dtype=np.float64)
    idx = np.floor((d - alt) / (ust - alt) * kutu).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < kutu)]
    h = np.bincount(idx, minlength=kutu).astype(np.float64)
    return h / max(h.sum(), 1)


def renk_histogrami(bgr, maske=None, kutular=(H_KUTU, S_KUTU, V_KUTU)):
    """HSV histogramı: H (renk tonu), S (doygunluk), V (parlaklık) ayrı ayrı.

    OpenCV'de 8 bit HSV'de H 0-179, S ve V 0-255 aralığındadır.
    Ortak (3B) histogram yerine ayrı histogramlar birleştirilir: 18+8+8 = 34
    boyut. Ortak histogram 18x8x8 = 1152 boyut olurdu ve az örnekle
    k-NN'de seyrek, gürültülü olurdu.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    secim = (maske > 0) if maske is not None else np.ones(hsv.shape[:2], bool)
    p = hsv[secim]
    return np.concatenate([
        histogram(p[:, 0], kutular[0], (0, 180)),
        histogram(p[:, 1], kutular[1], (0, 256)),
        histogram(p[:, 2], kutular[2], (0, 256)),
    ])


# --------------------------------------------------------------------------
# LBP: doku
# --------------------------------------------------------------------------
def lbp_komsulari(P=8, R=1.0):
    """Yarıçapı R olan çember üzerindeki P komşunun (dy, dx) kayması.

    Komşu p'nin açısı 2*pi*p/P'dir; sağdan başlayıp saat yönünün tersine
    gider (görüntüde y aşağı arttığı için dy = -R sin). Sıra scikit-image
    ile aynıdır. Kayan nokta hatası olmasın diye 5 basamağa yuvarlanır.
    """
    aci = 2 * np.pi * np.arange(P) / P
    return np.round(-R * np.sin(aci), 5), np.round(R * np.cos(aci), 5)


def _kaydirilmis(dolgu, dy, dx, h, w, p):
    """Dolgulu görüntüden (dy, dx) kadar kaymış h x w pencere; kesirli
    kaymada çift doğrusal (bilinear) ara değerleme yapılır."""
    y0, x0 = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy - y0, dx - x0

    def pen(oy, ox):
        return dolgu[p + oy:p + oy + h, p + ox:p + ox + w]

    if fy == 0 and fx == 0:
        return pen(y0, x0)
    return ((1 - fy) * (1 - fx) * pen(y0, x0) + (1 - fy) * fx * pen(y0, x0 + 1)
            + fy * (1 - fx) * pen(y0 + 1, x0) + fy * fx * pen(y0 + 1, x0 + 1))


def lbp(gri, P=8, R=1.0):
    """LBP (Local Binary Pattern), P komşu, yarıçap R.

    Her piksel için çember üzerindeki P komşu merkezle karşılaştırılır:
        bit_p = 1  eğer komşu_p >= merkez,  değilse 0
        kod = sum_p bit_p * 2^p        (P=8 için 0-255)
    Kod, pikselin etrafındaki yerel deseni (kenar, köşe, düz alan) özetler.
    Köşegen komşular tam piksel konumuna denk gelmez (0.707, 0.707);
    değerleri çevredeki 4 pikselden çift doğrusal ara değerlemeyle bulunur.
    Görüntü dışı 0 kabul edilir (scikit-image ile aynı).
    """
    g = np.asarray(gri, dtype=np.float64)
    h, w = g.shape
    p = int(np.ceil(R)) + 1
    dolgu = np.pad(g, p, mode="constant", constant_values=0)
    kod = np.zeros((h, w), dtype=np.int64)
    for i, (dy, dx) in enumerate(zip(*lbp_komsulari(P, R))):
        komsu = _kaydirilmis(dolgu, dy, dx, h, w, p)
        # Ara değerlenen komşu merkeze matematiksel olarak eşitse (ör. 45 ve 47
        # arasındaki köşegen tam 46) kayan nokta hatası sonucu değiştirmesin.
        kod |= ((komsu - g) >= -1e-9).astype(np.int64) << i
    return kod.astype(np.uint8) if P <= 8 else kod


def _uniform_tablosu():
    """0-255 LBP kodlarını riu2 (dönmeden bağımsız uniform) kodlarına eşler.

    Bir kod "uniform"dur eğer dairesel bit dizisinde en fazla 2 geçiş
    (0->1 veya 1->0) varsa. Uniform kodlar, içerdikleri 1 sayısıyla (0-8)
    etiketlenir; uniform olmayanların hepsi 9 numaralı kutuya gider.
    Böylece 256 kod yerine 10 kod kalır ve döndürme etkisi ortadan kalkar.
    """
    tablo = np.zeros(256, dtype=np.uint8)
    for k in range(256):
        bitler = [(k >> i) & 1 for i in range(8)]
        gecis = sum(bitler[i] != bitler[(i + 1) % 8] for i in range(8))
        tablo[k] = sum(bitler) if gecis <= 2 else 9
    return tablo


UNIFORM_TABLO = _uniform_tablosu()


def lbp_uniform(gri):
    """riu2 LBP kod haritası (0-9)."""
    return UNIFORM_TABLO[lbp(gri)]


def lbp_histogrami(bgr, maske=None):
    """Maskeli bölgedeki riu2 LBP kodlarının normalize histogramı (10 boyut)."""
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kod = lbp_uniform(gri)
    secim = (maske > 0) if maske is not None else np.ones(gri.shape, bool)
    return histogram(kod[secim], LBP_KUTU, (0, LBP_KUTU))


# --------------------------------------------------------------------------
# Renk istatistikleri ve birleşik vektör
# --------------------------------------------------------------------------
def renk_istatistikleri(bgr, maske=None):
    """Lab kanallarının ortalaması ve standart sapması (6 boyut), 0-1 ölçeğinde."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64) / 255.0
    secim = (maske > 0) if maske is not None else np.ones(lab.shape[:2], bool)
    p = lab[secim]
    if len(p) == 0:
        return np.zeros(6)
    return np.concatenate([p.mean(axis=0), p.std(axis=0)])


GRUPLAR = {
    "renk": ("hsv", "lab"),
    "doku": ("lbp",),
    "renk+doku": ("hsv", "lab", "lbp"),
}


def oznitelik_vektoru(bgr, maske=None, grup="renk+doku"):
    """Seçilen öznitelik grubunu tek vektörde birleştirir.

    grup: "renk" (HSV histogramı + Lab istatistikleri),
          "doku" (LBP histogramı) veya "renk+doku" (hepsi).
    Bu ayrım, plandaki "öznitelik katkısı" deneyi için kullanılır.
    """
    parcalar = []
    for ad in GRUPLAR[grup]:
        if ad == "hsv":
            parcalar.append(renk_histogrami(bgr, maske))
        elif ad == "lab":
            parcalar.append(renk_istatistikleri(bgr, maske))
        elif ad == "lbp":
            parcalar.append(lbp_histogrami(bgr, maske))
    return np.concatenate(parcalar)
