"""Yemek bölütmesindeki ek adımların testleri (gerçek tepsilerde bulunan sorunlar için).

- puruzluluk: kendi konvolüsyonumuzla Sobel + ortalama, OpenCV ile aynı olmalı
- kalin_parcalar: bölme kenarındaki ince parlama şeritlerini siler, kalın parçaları olduğu gibi bırakır
- krem_maskesi: mat ve pürüzsüz beyaz yemeği (düğün çorbası) bulur, pürüzlü parlak çeliği almaz
- taban_ust: duvardaki bir ambalaj alt sınırı yükseltse bile renkli yemek bulunur
"""
import cv2
import numpy as np

from src.segment import duvar_maskesi, kalin_parcalar, krem_maskesi, puruzluluk, yemek_segmentasyonu
from src.tray_template import bolme_maskeleri, bolmeleri_yukle


def test_puruzluluk_opencv_ile_ayni():
    rng = np.random.default_rng(1)
    L = cv2.GaussianBlur(rng.random((90, 120)).astype(np.float32) * 255, (0, 0), 2)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1)
    beklenen = cv2.blur(np.sqrt(gx * gx + gy * gy), (9, 9))
    assert np.allclose(puruzluluk(L), beklenen, atol=1e-3)


def test_kalin_parcalar_ince_seridi_siler():
    m = np.zeros((200, 300), np.uint8)
    m[20:30, 20:280] = 255            # 10 piksel kalınlığında parlama şeridi
    m[80:170, 60:200] = 255           # yemek lekesi
    m[80:90, 200:260] = 255           # lekeye bitişik ince çıkıntı: lekeyle aynı parça, korunur
    sonuc = kalin_parcalar(m, 12)
    assert sonuc[20:30].max() == 0
    assert (sonuc[80:170, 60:200] == 255).all() and (sonuc[80:90, 200:260] == 255).all()


def _tepsi(renk_bolme=(150, 150, 150)):
    """Şablon koordinatında yapay tepsi: çelik gri, hafif gürültülü ve pürüzlü (yansımalar)."""
    bilgi = bolmeleri_yukle()
    w, h = bilgi["boyut"]
    rng = np.random.default_rng(0)
    taban = cv2.resize(rng.random((16, 24)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    g = np.empty((h, w, 3), np.float32)
    g[:] = renk_bolme
    g += (taban[..., None] - 0.5) * 120 + rng.normal(0, 6, (h, w, 1))   # yansıma benzeri parlaklık değişimi
    return bilgi, g


def test_krem_maskesi_puruzsuz_beyaz_alani_bulur():
    bilgi, g = _tepsi()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    m = cv2.erode(bolmeler["ana_yemek_1"], np.ones((25, 25), np.uint8))
    g[m > 0] = (205, 212, 214)                       # düğün çorbası: parlak, renksiz, pürüzsüz
    img = np.clip(g, 0, 255).astype(np.uint8)
    ic = {ad: cv2.erode(b, np.ones((25, 25), np.uint8)) for ad, b in bolmeler.items()}
    sonuc = krem_maskesi(img, ic)
    assert (sonuc[ic["ana_yemek_1"] > 0] > 0).mean() > 0.8
    for ad in ("corba", "tatli_yogurt", "ana_yemek_2"):
        assert sonuc[ic[ad] > 0].max() == 0


def test_taban_ust_duvardaki_ambalaja_ragmen_yemegi_bulur():
    bilgi, g = _tepsi()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    ys, xs = np.nonzero(duvar_maskesi(bilgi))
    sec = (xs > 0.85 * g.shape[1]) & (ys < 0.25 * g.shape[0])  # tepsinin köşesine düşen turuncu ambalaj
    assert 0.02 < sec.mean() < 0.1                              # duvarın birkaç yüzdesi
    g[ys[sec], xs[sec]] = (30, 120, 240)
    m = cv2.erode(bolmeler["corba"], np.ones((41, 41), np.uint8))
    g[m > 0] += (-14, 0, 14)                          # mercimek çorbası izi: soluk sarı-turuncu
    img = np.clip(g, 0, 255).astype(np.uint8)
    sinirsiz = yemek_segmentasyonu(img, bilgi, taban_ust=1e9)
    sinirli = yemek_segmentasyonu(img, bilgi)
    assert sinirsiz["taban_esik"] > sinirli["taban_esik"] == 6.0
    assert (sinirli["maskeler"]["corba"] > 0).sum() > 5 * max(1, (sinirsiz["maskeler"]["corba"] > 0).sum())
    for ad in ("tatli_yogurt", "ana_yemek_1", "ana_yemek_2"):
        assert (sinirli["maskeler"][ad] > 0).sum() < 200
