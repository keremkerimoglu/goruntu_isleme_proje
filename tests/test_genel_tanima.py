"""Tabldot dışı yemek tanıma (src.yolo.genel_tahmin), yemek kapsamı ve Türkçe sıralama."""
import numpy as np
import pytest

from src.kapsam import kapsam_ozeti, yemek_kapsami
from src.menu import tr_sira_anahtari
from src.yolo import BOS_SINIF, genel_tahmin, kare_doldur


class SahteYOLO:
    """Ortalama yeşilse ıspanak, griyse boş bölme der."""

    siniflar = ["ispanak", "eriste", BOS_SINIF]

    def olasiliklar(self, bgr):
        b, g, r = bgr.reshape(-1, 3).mean(axis=0)
        if g > r + 20:
            return {"ispanak": 0.8, "eriste": 0.1, BOS_SINIF: 0.1}
        return {"ispanak": 0.05, "eriste": 0.15, BOS_SINIF: 0.8}


def test_kare_doldur_kirpmadan_kareye_tamamlar():
    g = np.full((100, 300, 3), 200, np.uint8)
    k = kare_doldur(g)
    assert k.shape == (300, 300, 3)
    assert (k[100:200] == 200).all() and (k[:100] == 114).all()


def test_genel_tahmin_yemek():
    yesil = np.zeros((120, 200, 3), np.uint8)
    yesil[:] = (40, 160, 50)
    r = genel_tahmin(SahteYOLO(), yesil, aday_sayisi=2)
    assert r["adaylar"][0][0] == "ispanak" and r["emin"] and not r["bos"]
    assert BOS_SINIF not in dict(r["adaylar"]) and len(r["adaylar"]) == 2
    assert set(r["gorunumler"]) == {"orta", "tamami", "ayna"}


def test_genel_tahmin_bos_tabak():
    gri = np.full((120, 120, 3), 128, np.uint8)
    r = genel_tahmin(SahteYOLO(), gri)
    assert r["bos"] and r["bos_olasiligi"] == pytest.approx(0.8)


def test_gercek_model_ile_genel_tahmin():
    pytest.importorskip("onnxruntime")
    from src.yolo import model_yukle
    m = model_yukle()
    if m is None:
        pytest.skip("YOLO modeli yok")
    r = genel_tahmin(m, np.full((160, 160, 3), 128, np.uint8))
    toplam = sum(p for _, p in r["adaylar"]) + r["bos_olasiligi"]
    assert 0 < toplam <= 1.0 + 1e-6


def test_yemek_kapsami():
    tablo = yemek_kapsami()
    if not tablo:
        pytest.skip("model sınıf listesi yok")
    o = kapsam_ozeti(tablo)
    assert o["sinif"] == len(tablo) and BOS_SINIF not in {t["sinif"] for t in tablo}
    assert o["doluluk_etiketli"] <= o["sinif"] and o["alan_olculen"] <= o["doluluk_etiketli"]


def test_turkce_siralama():
    assert sorted(["Zeytin", "Çay", "İskender", "Cacık", "Şnitzel", "Simit"], key=tr_sira_anahtari) == \
        ["Cacık", "Çay", "İskender", "Simit", "Şnitzel", "Zeytin"]


class KararsizYOLO:
    """Her görünümde farklı yemek, olasılık dağınık: yemek olmayan bir fotoğraf gibi."""
    siniflar = ["ispanak", "eriste", "meyve", BOS_SINIF]

    def __init__(self):
        self.i = 0

    def olasiliklar(self, bgr):
        self.i += 1
        tepe = ["meyve", "eriste", "ispanak"][self.i % 3]
        p = {s: 0.15 for s in self.siniflar}
        p[tepe] = 0.55
        return p


def test_yemek_olmayan_fotograf_reddedilir():
    r = genel_tahmin(KararsizYOLO(), np.full((100, 100, 3), 90, np.uint8))
    assert r["yemek_degil"] and r["gorus_birligi"] == 1
    yesil = np.zeros((120, 200, 3), np.uint8)
    yesil[:] = (40, 160, 50)
    assert not genel_tahmin(SahteYOLO(), yesil)["yemek_degil"]
