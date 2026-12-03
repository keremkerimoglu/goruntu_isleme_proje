"""Kendi algoritmalarımız ile OpenCV / scikit-learn çıktılarının karşılaştırması.

Testler (tests/) uyumu doğrular; bu modül aynı karşılaştırmayı gerçek bir
tepsi görüntüsü üzerinde yapıp raporda ve arayüzde gösterilecek sayıları
(piksel uyumu %, en büyük fark, süre) ve görüntüleri üretir.
"""
import time

import cv2
import numpy as np

from src.classify import KNN
from src.features import lbp, lbp_uniform, renk_histogrami
from src.preprocess import gauss_cekirdegi, gauss_filtresi
from src.segment import acma, asindir, disk, genislet, kapama, otsu_esigi


def _lbp_esitlik_pikselleri(gri, tolerans=1e-6):
    """Bir komşusu (ara değerlemeyle) merkeze tam eşit olan pikseller."""
    from src.features import _kaydirilmis, lbp_komsulari
    g = gri.astype(np.float64)
    dolgu = np.pad(g, 2)
    esit = np.zeros(g.shape, bool)
    # Yalnızca köşegenler (kesirli konum, i tek) ara değerleme gerektirir;
    # tam piksel komşularında eşitlik iki yöntemde de aynı sonucu verir.
    for i, (dy, dx) in enumerate(zip(*lbp_komsulari())):
        if i % 2 == 1:
            esit |= np.abs(_kaydirilmis(dolgu, dy, dx, *g.shape, 2) - g) < tolerans
    return esit


def _sure(f, *a):
    t = time.perf_counter()
    s = f(*a)
    return s, (time.perf_counter() - t) * 1000


def karsilastir(bgr, uzaklik8=None):
    """bgr: düzeltilmiş tepsi görüntüsü; uzaklik8: segmentasyon uzaklık haritası (ops.)

    Dönüş: (satirlar, gorseller)
      satirlar: [{"algoritma", "karsilik", "uyum_yuzde", "en_buyuk_fark", "bizim_ms", "kutuphane_ms"}]
      gorseller: {ad: (bizim_gorsel, kutuphane_gorseli)}
    """
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    satirlar, gorseller = [], {}

    # Gauss filtresi
    bizim, t1 = _sure(gauss_filtresi, gri, 2.0)
    ocv, t2 = _sure(lambda g: cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0), gri)
    b8, o8 = np.clip(np.rint(bizim), 0, 255).astype(np.uint8), np.clip(np.rint(ocv), 0, 255).astype(np.uint8)
    k = gauss_cekirdegi(2.0)
    sep = cv2.sepFilter2D(gri.astype(np.float32), -1, k, k, borderType=cv2.BORDER_REFLECT_101)
    satirlar.append({"algoritma": "Gauss filtresi (σ=2)", "karsilik": "cv2.GaussianBlur",
                     "uyum_yuzde": 100 * (b8 == o8).mean(), "en_buyuk_fark": float(np.abs(bizim - ocv).max()),
                     "bizim_ms": t1, "kutuphane_ms": t2,
                     "not": ("GaussianBlur hızlı/yaklaşık hesap yapar; fark < 0.5 gri seviye, yalnızca yuvarlamada "
                             f"değişir. Aynı çekirdekle cv2.sepFilter2D: en büyük fark {np.abs(bizim - sep).max():.1e}")})
    gorseller["Gauss"] = (b8, o8)

    # Otsu
    girdi = uzaklik8 if uzaklik8 is not None else gri
    t_b, t1 = _sure(otsu_esigi, girdi)
    (t_o, m_o), t2 = _sure(lambda g: cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU), girdi)
    m_b = ((girdi > t_b) * 255).astype(np.uint8)
    satirlar.append({"algoritma": f"Otsu eşiği (bizim {t_b}, OpenCV {int(t_o)})", "karsilik": "cv2.threshold(OTSU)",
                     "uyum_yuzde": 100 * (m_b == m_o).mean(), "en_buyuk_fark": abs(t_b - t_o),
                     "bizim_ms": t1, "kutuphane_ms": t2})
    gorseller["Otsu"] = (m_b, m_o)

    # Morfoloji
    el = disk(4)
    for ad, f_b, op in [("Aşınma", asindir, None), ("Genleşme", genislet, None),
                        ("Açma", acma, cv2.MORPH_OPEN), ("Kapama", kapama, cv2.MORPH_CLOSE)]:
        bz, t1 = _sure(f_b, m_b, el)
        if op is None:
            f_o = cv2.erode if ad == "Aşınma" else cv2.dilate
            oc, t2 = _sure(f_o, m_b, el)
        else:
            oc, t2 = _sure(cv2.morphologyEx, m_b, op, el)
        satirlar.append({"algoritma": f"{ad} (disk r=4)", "karsilik": "cv2.erode/dilate/morphologyEx",
                         "uyum_yuzde": 100 * (bz == oc).mean(), "en_buyuk_fark": float((bz != oc).sum()),
                         "bizim_ms": t1, "kutuphane_ms": t2})
        if ad in ("Açma", "Kapama"):
            gorseller[ad] = (bz, oc)

    # Renk histogramı
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hb, t1 = _sure(renk_histogrami, bgr, None)

    def calc(h):
        parcalar = []
        for kanal, kutu, ust in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:
            x = cv2.calcHist([h], [kanal], None, [kutu], [0, ust]).ravel()
            parcalar.append(x / x.sum())
        return np.concatenate(parcalar)
    ho, t2 = _sure(calc, hsv)
    satirlar.append({"algoritma": "HSV renk histogramı (18+8+8)", "karsilik": "cv2.calcHist",
                     "uyum_yuzde": 100 * np.isclose(hb, ho, atol=1e-9).mean(),
                     "en_buyuk_fark": float(np.abs(hb - ho).max()), "bizim_ms": t1, "kutuphane_ms": t2})

    # LBP (scikit-image varsa)
    try:
        from skimage.feature import local_binary_pattern
        lb, t1 = _sure(lbp_uniform, gri)
        ls, t2 = _sure(lambda g: local_binary_pattern(g, 8, 1, method="uniform").astype(np.uint8), gri)
        uyum = (lb == ls)[1:-1, 1:-1].mean()
        # Farkların tamamı, ara değerlenen köşegen komşunun merkeze tam eşit olduğu
        # piksellerdir (ör. 45 ile 47 arasında tam 46): scikit-image kayan nokta
        # hatasıyla bunu "küçük" sayar. Eşitlik durumları çıkarılınca uyum ölçülür.
        esitlik = _lbp_esitlik_pikselleri(gri)
        gecerli = ~esitlik[1:-1, 1:-1]
        uyum_esitsiz = (lb == ls)[1:-1, 1:-1][gecerli].mean()
        satirlar.append({"algoritma": "LBP (riu2, P=8, R=1)", "karsilik": "skimage local_binary_pattern",
                         "uyum_yuzde": 100 * uyum, "en_buyuk_fark": float((lb != ls)[1:-1, 1:-1].sum()),
                         "bizim_ms": t1, "kutuphane_ms": t2,
                         "not": f"Eşitlik durumları hariç uyum: %{100 * uyum_esitsiz:.3f}"})
        gorseller["LBP"] = ((lb * 25).astype(np.uint8), (ls * 25).astype(np.uint8))
    except ImportError:
        lbp(gri)  # yalnızca çalıştığını göster

    # k-NN (piksel renkleri üzerinde küçük bir sınıflandırma)
    try:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(0)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        etiket = (m_b.ravel() > 0).astype(int).astype(str)
        i = rng.choice(len(lab), 3000, replace=False)
        j = rng.choice(len(lab), 1000, replace=False)
        kb, t1 = _sure(lambda: KNN(5).fit(lab[i], etiket[i]).predict(lab[j]))
        sc = StandardScaler().fit(lab[i])
        ks, t2 = _sure(lambda: KNeighborsClassifier(5).fit(sc.transform(lab[i]), etiket[i]).predict(sc.transform(lab[j])))
        satirlar.append({"algoritma": "k-NN (k=5, z-skor + Öklid)", "karsilik": "sklearn KNeighborsClassifier",
                         "uyum_yuzde": 100 * (kb == ks).mean(), "en_buyuk_fark": float((kb != ks).sum()),
                         "bizim_ms": t1, "kutuphane_ms": t2,
                         "not": "Lab değerleri tam sayı olduğundan eşit uzaklıklı komşular olabilir; "
                                "eşitlikte komşu seçimi kütüphaneye göre değişebilir."})
    except ImportError:
        pass

    # Gauss çekirdeği
    satirlar.append({"algoritma": "Gauss çekirdeği (σ=2)", "karsilik": "cv2.getGaussianKernel",
                     "uyum_yuzde": 100 * np.isclose(gauss_cekirdegi(2.0), cv2.getGaussianKernel(13, 2.0).ravel(),
                                                    atol=1e-6).mean(),
                     "en_buyuk_fark": float(np.abs(gauss_cekirdegi(2.0) - cv2.getGaussianKernel(13, 2.0).ravel()).max()),
                     "bizim_ms": 0.0, "kutuphane_ms": 0.0})
    return satirlar, gorseller
