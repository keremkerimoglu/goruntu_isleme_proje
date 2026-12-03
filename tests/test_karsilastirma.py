"""Kendi yazdığımız algoritmaları OpenCV / scikit-learn karşılıklarıyla karşılaştırır.

Çalıştırma:  pytest -q
Her test, aynı girdide iki sonucun piksel piksel (veya sayısal olarak)
uyuştuğunu doğrular. Raporun "Kendi algoritmalarımız" tablosu
tools/karsilastirma_raporu.py ile aynı karşılaştırmaları yüzde olarak verir.
"""
import cv2
import numpy as np
import pytest

from src.classify import KNN
from src.features import histogram, lbp, lbp_uniform, renk_histogrami
from src.preprocess import gauss_cekirdegi, gauss_filtresi, gri_dunya, konvolusyon2d
from src.segment import acma, asindir, disk, genislet, kapama, otsu_esigi


@pytest.fixture(scope="module")
def gri():
    """Doğal görüntüye benzer test girdisi: düşük frekanslı alan + kenarlar + gürültü."""
    rng = np.random.default_rng(0)
    g = cv2.resize(rng.random((12, 16)).astype(np.float32), (160, 120), interpolation=cv2.INTER_CUBIC)
    g = g * 160 + 40
    cv2.rectangle(g, (30, 30), (90, 80), 230, -1)
    cv2.circle(g, (120, 60), 25, 20, -1)
    g += rng.normal(0, 8, g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def renkli(gri):
    return cv2.applyColorMap(gri, cv2.COLORMAP_JET)


@pytest.fixture(scope="module")
def ikili(gri):
    return ((gri > 128) * 255).astype(np.uint8)


# ---------------------------------------------------------------- konvolüsyon
def test_konvolusyon_filter2d_ile_ayni(gri):
    k = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)   # simetrik olmayan çekirdek
    bizim = konvolusyon2d(gri, k)
    opencv = cv2.filter2D(gri.astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(bizim, opencv, atol=1e-3)


@pytest.mark.parametrize("sigma", [0.8, 1.0, 1.5, 2.5])
def test_gauss_cekirdegi_opencv_ile_ayni(sigma):
    boyut = int(np.floor(6 * sigma + 1 + 0.5)) | 1
    assert np.allclose(gauss_cekirdegi(sigma), cv2.getGaussianKernel(boyut, sigma).ravel(), atol=1e-6)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_gauss_filtresi_sepfilter_ile_ayni(gri, sigma):
    # Aynı çekirdekle OpenCV'nin ayrılabilir filtresi: kayan nokta hassasiyetinde aynı
    k = gauss_cekirdegi(sigma)
    opencv = cv2.sepFilter2D(gri.astype(np.float32), -1, k, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(gauss_filtresi(gri, sigma) - opencv).max() < 1e-3


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_gauss_filtresi_gaussianblur_ile_ayni(gri, sigma):
    # GaussianBlur hız için yaklaşık hesap yapabilir; fark gri seviyenin yarısından küçük,
    # yani 8 bite yuvarlanmış sonuçlar aynıdır.
    bizim = gauss_filtresi(gri, sigma)
    opencv = cv2.GaussianBlur(gri.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(bizim - opencv).max() < 0.5


def test_gauss_renkli(renkli):
    bizim = gauss_filtresi(renkli, 1.2)
    opencv = cv2.GaussianBlur(renkli.astype(np.float32), (0, 0), 1.2)
    assert np.abs(bizim - opencv).max() < 0.5


def test_gri_dunya_renk_kaymasini_giderir(gri):
    # Gri görüntüye sarımsı bir renk kayması ekle; düzeltme sonrası kanallar eşitlenmeli
    kayik = np.clip(np.dstack([gri * 0.75, gri * 1.0, gri * 1.15]), 0, 255).astype(np.uint8)
    ort = gri_dunya(kayik).reshape(-1, 3).astype(float).mean(axis=0)
    assert ort.max() - ort.min() < 2.5   # 0-255 kırpması nedeniyle küçük fark kalabilir


# ---------------------------------------------------------------- Otsu
def test_otsu_opencv_ile_ayni(gri):
    opencv_esik, _ = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert otsu_esigi(gri) == int(opencv_esik)


def test_otsu_iki_tepeli_dagilim():
    rng = np.random.default_rng(1)
    d = np.concatenate([rng.normal(60, 10, 5000), rng.normal(180, 15, 3000)]).clip(0, 255).astype(np.uint8)
    opencv_esik, _ = cv2.threshold(d.reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert otsu_esigi(d) == int(opencv_esik)


# ---------------------------------------------------------------- morfoloji
@pytest.mark.parametrize("r", [1, 3, 5])
def test_asinma_genlesme_opencv_ile_ayni(ikili, r):
    el = disk(r)
    assert np.array_equal(asindir(ikili, el), cv2.erode(ikili, el))
    assert np.array_equal(genislet(ikili, el), cv2.dilate(ikili, el))


def test_acma_kapama_opencv_ile_ayni(ikili):
    el = disk(3)
    assert np.array_equal(acma(ikili, el), cv2.morphologyEx(ikili, cv2.MORPH_OPEN, el))
    assert np.array_equal(kapama(ikili, el), cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, el))


def test_disk_opencv_elips_ile_benzer():
    # OpenCV'nin elipsi farklı yuvarlama kullanır; şekil olarak çok yakın olmalı
    for r in (2, 4, 7):
        uyum = (disk(r) == cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)).mean()
        assert uyum > 0.8


# ---------------------------------------------------------------- histogram
def test_histogram_calchist_ile_ayni(renkli):
    hsv = cv2.cvtColor(renkli, cv2.COLOR_BGR2HSV)
    maske = np.zeros(hsv.shape[:2], np.uint8)
    maske[20:100, 30:140] = 255
    bizim = renk_histogrami(renkli, maske)
    opencv = []
    for kanal, kutu, ust in [(0, 18, 180), (1, 8, 256), (2, 8, 256)]:
        h = cv2.calcHist([hsv], [kanal], maske, [kutu], [0, ust]).ravel()
        opencv.append(h / h.sum())
    assert np.allclose(bizim, np.concatenate(opencv), atol=1e-9)


def test_histogram_numpy_ile_ayni():
    rng = np.random.default_rng(2)
    d = rng.integers(0, 256, 10000)
    h_np, _ = np.histogram(d, bins=16, range=(0, 256))
    assert np.allclose(histogram(d, 16, (0, 256)), h_np / h_np.sum())


# ---------------------------------------------------------------- LBP
def test_lbp_duz_alanda_tum_bitler_bir():
    # Sabit görüntüde her komşu merkeze eşit (>=) -> kod 255; uniform kod 8
    sabit = np.full((10, 10), 100, np.uint8)
    assert (lbp(sabit)[2:-2, 2:-2] == 255).all()
    assert (lbp_uniform(sabit)[2:-2, 2:-2] == 8).all()


def test_lbp_scikit_image_ile_ayni(gri):
    feature = pytest.importorskip("skimage.feature")
    sk = feature.local_binary_pattern(gri, 8, 1, method="default").astype(int)
    uyum = (lbp(gri).astype(int) == sk)[1:-1, 1:-1].mean()
    assert uyum > 0.999   # ara değerlemedeki kayan nokta farkı yüzünden çok nadir fark


def test_lbp_uniform_scikit_image_ile_ayni(gri):
    feature = pytest.importorskip("skimage.feature")
    sk = feature.local_binary_pattern(gri, 8, 1, method="uniform").astype(int)
    uyum = (lbp_uniform(gri).astype(int) == sk)[1:-1, 1:-1].mean()
    assert uyum > 0.999


# ---------------------------------------------------------------- k-NN
def test_knn_scikit_learn_ile_ayni():
    neighbors = pytest.importorskip("sklearn.neighbors")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    rng = np.random.default_rng(3)
    merkezler = rng.normal(0, 3, (4, 12))
    X = np.vstack([m + rng.normal(0, 1.5, (40, 12)) for m in merkezler])
    y = np.repeat(["a", "b", "c", "d"], 40)
    Xt = np.vstack([m + rng.normal(0, 1.5, (15, 12)) for m in merkezler])

    bizim = KNN(k=5).fit(X, y).predict(Xt)
    olcek = preprocessing.StandardScaler().fit(X)
    sk = neighbors.KNeighborsClassifier(n_neighbors=5).fit(olcek.transform(X), y)
    assert (bizim == sk.predict(olcek.transform(Xt))).mean() == 1.0


def test_knn_izinli_siniflar():
    X = np.array([[0.0], [0.1], [5.0], [5.1], [10.0]])
    y = np.array(["a", "a", "b", "b", "c"])
    knn = KNN(k=1).fit(X, y)
    assert knn.predict([[0.05]])[0] == "a"
    assert knn.predict([[0.05]], izinli={"b", "c"})[0] == "b"


# ---------------------------------------------------------------- NCC
def test_ncc_matchtemplate_ile_ayni(gri):
    from src.tray_template import ncc
    a = gri.astype(np.float32)
    b = np.roll(a, 3, axis=1) + np.random.default_rng(4).normal(0, 5, a.shape).astype(np.float32)
    opencv = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]
    assert abs(ncc(a, b) - opencv) < 1e-4
