"""Günlük analiz, YOLO çıkarımı ve menü karşılaştırması testleri."""
import math

import numpy as np
import pytest

from src.analiz import gunluk_analiz, iyelik, tepsi_kalanlari
from src.classify import eksik_ana_yemegi_tamamla
from src.pipeline import bolmeleri_tani
from src.yolo import menuyle_karsilastir, on_isle_yolo, yemek_kirpimi

MENU = [{"sinif": "mercimek_corbasi", "ad": "Mercimek Çorbası", "kategori": "corba"},
        {"sinif": "ispanak", "ad": "Ispanak", "kategori": "ana"},
        {"sinif": "eriste", "ad": "Erişte", "kategori": "yan"},
        {"sinif": "yogurt", "ad": "Yoğurt", "kategori": "ek"},
        {"sinif": "ayran", "ad": "Ayran", "kategori": "icecek"}]
GRAMAJ = {"kaynak": "test", "kategoriler": {"corba": 250, "ana": 200, "yan": 150, "ek": 100}, "yemekler": {}}


def tepsi(corba, ispanak, eriste, yogurt):
    return {"corba": {"sinif": "mercimek_corbasi", "kalan_yuzde": corba},
            "ana_yemek_1": {"sinif": "ispanak", "kalan_yuzde": ispanak},
            "ana_yemek_2": {"sinif": "eriste", "kalan_yuzde": eriste},
            "tatli_yogurt": {"sinif": "yogurt", "kalan_yuzde": yogurt}}


# ---------------------------------------------------------------- günlük analiz
def test_tam_sayimda_guven_araligi_sifir():
    tepsiler = [tepsi(10, 50, 0, 20), tepsi(30, 70, 10, 0)]
    a = gunluk_analiz(tepsiler, MENU, None, GRAMAJ)
    assert a["servis_sayisi"] == 2 and not a["orneklem"]
    ispanak = next(y for y in a["yemekler"] if y["sinif"] == "ispanak")
    assert ispanak["ortalama_kalan_yuzde"] == 60.0
    assert ispanak["cope_giden_porsiyon"] == pytest.approx(1.2)          # 0.5 + 0.7
    assert ispanak["cope_giden_kg"] == pytest.approx(0.24)               # 1.2 x 200 g
    assert ispanak["guven_araligi_yuzde"] == 0.0
    assert "ayran" not in [y["sinif"] for y in a["yemekler"]]           # içecekler analize girmez


def test_genellemede_porsiyon_ve_guven_araligi():
    tepsiler = [tepsi(10, 40, 0, 0), tepsi(30, 60, 0, 0), tepsi(20, 50, 0, 0)]
    a = gunluk_analiz(tepsiler, MENU, 3000, GRAMAJ)
    corba = next(y for y in a["yemekler"] if y["sinif"] == "mercimek_corbasi")
    assert a["orneklem"]
    assert corba["cope_giden_porsiyon"] == pytest.approx(600.0)          # 3000 x %20
    assert corba["cope_giden_kg"] == pytest.approx(150.0)                # 600 x 250 g
    beklenen = 1.96 * 10 / math.sqrt(3) * math.sqrt((3000 - 3) / 2999)   # s = 10
    assert corba["guven_araligi_yuzde"] == pytest.approx(round(beklenen, 1))
    assert "3000 kişiye" in a["ozet"]


def test_bulunamayan_yemek_yenmis_sayilir():
    t = {"corba": {"sinif": "mercimek_corbasi", "kalan_yuzde": 40},
         "ana_yemek_1": {"sinif": None, "kalan_yuzde": 0}}
    k = tepsi_kalanlari(t, ["mercimek_corbasi", "ispanak"])
    assert k == {"mercimek_corbasi": 40.0, "ispanak": 0.0}


def test_bos_gun():
    a = gunluk_analiz([], MENU)
    assert a["n_tepsi"] == 0 and a["yemekler"] == []


def test_iyelik_eki():
    assert [iyelik(n) for n in (6, 27, 30, 40, 100, 1000)] == ["'sı", "'si", "'u", "'ı", "'ü", "'i"]


# ---------------------------------------------------------------- menü karşılaştırması
P = {"ispanak": 0.6, "eriste": 0.1, "mercimek_corbasi": 0.05, "ezogelin_corbasi": 0.25}


def test_menu_dogrulandi():
    m = menuyle_karsilastir(P, {"ispanak", "eriste"})
    assert m["menu_durumu"] == "dogrulandi" and m["sinif"] == "ispanak"
    assert m["guven"] == pytest.approx(0.6 / 0.7, abs=1e-3)


def test_menude_olmayan_yemek_duzeltilir():
    m = menuyle_karsilastir({"ezogelin_corbasi": 0.7, "mercimek_corbasi": 0.3}, {"mercimek_corbasi"})
    assert m["menu_durumu"] == "menude_yok"
    assert m["yolo_tahmin"] == "ezogelin_corbasi" and m["sinif"] == "mercimek_corbasi"


def test_model_bilmiyor_ve_kisitsiz():
    assert menuyle_karsilastir(P, {"yogurt"})["menu_durumu"] == "model_bilmiyor"
    k = menuyle_karsilastir(P, None)
    assert k["menu_durumu"] == "kisitsiz" and k["sinif"] == "ispanak"


# ---------------------------------------------------------------- YOLO çıkarımı
def test_on_isleme_sekli_ve_araligi():
    x = on_isle_yolo(np.full((100, 300, 3), 255, np.uint8), 224)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert x.min() == pytest.approx(1.0) and x.max() == pytest.approx(1.0)


def test_yemek_kirpimi():
    maske = np.zeros((200, 300), np.uint8)
    maske[50:100, 100:200] = 255
    k = yemek_kirpimi(np.zeros((200, 300, 3), np.uint8), maske, pay=0.1)
    assert k.shape == (60, 120, 3)
    assert yemek_kirpimi(np.zeros((200, 300, 3), np.uint8), np.zeros((200, 300), np.uint8)) is None


def test_onnx_modeli_ile_cikarim(tmp_path):
    pytest.importorskip("onnxruntime")
    from tests.onnx_kucuk import renk_modeli
    from src.yolo import YoloSiniflandirici
    yol = tmp_path / "model.onnx"
    renk_modeli(yol, {"eriste": (235, 205, 120), "ispanak": (40, 90, 30), "mercimek_corbasi": (230, 140, 40)})
    m = YoloSiniflandirici(yol)
    assert m.siniflar == ["eriste", "ispanak", "mercimek_corbasi"] and m.boyut == 224
    yesil = np.zeros((80, 120, 3), np.uint8)
    yesil[:] = (35, 95, 45)                                 # BGR
    p = m.olasiliklar(yesil)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-4)
    assert max(p, key=p.get) == "ispanak"


# ---------------------------------------------------------------- bölme tanıma akışı
class SahteKNN:
    def __init__(self, cevap):
        self.cevap = cevap

    def oylar(self, v, izinli=None):
        return {self.cevap: 1.0}

    def predict(self, X, izinli=None):
        return np.array([self.cevap], dtype=object)


class SahteYOLO:
    def __init__(self, olasilik):
        self.p = olasilik

    def olasiliklar(self, bgr):
        return dict(self.p)


def _maskeler():
    m = np.zeros((100, 100), np.uint8)
    m[20:80, 20:80] = 255
    return {"corba": m}


def test_yolo_menuyu_bilmiyorsa_knn_kullanilir():
    goruntu = np.full((100, 100, 3), 120, np.uint8)
    t = bolmeleri_tani(goruntu, _maskeler(), {"corba": {"mercimek_corbasi"}}, SahteKNN("mercimek_corbasi"),
                       yolo=SahteYOLO({"ispanak": 0.9, "eriste": 0.1}))
    assert t["corba"]["yontem"] == "knn" and t["corba"]["menu_durumu"] == "model_bilmiyor"
    assert t["corba"]["sinif"] == "mercimek_corbasi"


def test_yolo_ana_yontem_knn_kiyas():
    goruntu = np.full((100, 100, 3), 120, np.uint8)
    t = bolmeleri_tani(goruntu, _maskeler(), {"corba": {"mercimek_corbasi"}}, SahteKNN("baska"),
                       yolo=SahteYOLO({"mercimek_corbasi": 0.8, "ezogelin_corbasi": 0.2}))
    assert t["corba"]["yontem"] == "yolo" and t["corba"]["sinif"] == "mercimek_corbasi"
    assert t["corba"]["knn_sinif"] == "baska" and t["corba"]["menu_durumu"] == "dogrulandi"


def test_eksik_ana_yemek_tamamlanir():
    t = {"ana_yemek_1": "ispanak", "ana_yemek_2": None}
    eksik_ana_yemegi_tamamla(t, {"ana_yemek_1": {"ispanak", "eriste"}, "ana_yemek_2": {"ispanak", "eriste"}})
    assert t["ana_yemek_2"] == "eriste"
