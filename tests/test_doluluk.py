"""Doluluk seviyesi (src/doluluk.py) ve analiz sonucuna eklenmesi."""
import numpy as np

from src.doluluk import DOLULUK_MODELI, SEVIYE_ADLARI, doluluk_tahmini, model_yukle
from src.pipeline import doluluk_alanlari
from src.tray_template import bolmeleri_yukle


class SahteDoluluk:
    siniflar = ["bitmis", "dolu", "kismen"]

    def __init__(self, p):
        self.p = p

    def olasiliklar(self, bgr):
        return dict(self.p)


def test_doluluk_tahmini():
    d = doluluk_tahmini(SahteDoluluk({"bitmis": 0.1, "dolu": 0.2, "kismen": 0.7}), np.zeros((50, 80, 3), np.uint8))
    assert d["seviye"] == "kismen" and d["seviye_adi"] == "Az yenmiş" and d["guven"] == 0.7
    assert list(d["olasiliklar"]) == ["dolu", "kismen", "bitmis"]


def test_doluluk_alanlari():
    bilgi = bolmeleri_yukle()
    wb = np.full((800, 1200, 3), 128, np.uint8)
    model = SahteDoluluk({"bitmis": 0.0, "dolu": 0.9, "kismen": 0.1})
    assert doluluk_alanlari(None, wb, bilgi, "corba", {"model_bos_dedi": False})["doluluk"] is None
    # yemek modeli boş dediyse doluluk modeline bakılmaz: bitmiş
    assert doluluk_alanlari(model, wb, bilgi, "corba", {"model_bos_dedi": True}) == {
        "doluluk": "bitmis", "doluluk_adi": SEVIYE_ADLARI["bitmis"], "doluluk_guven": None}
    d = doluluk_alanlari(model, wb, bilgi, "corba", {"model_bos_dedi": False})
    assert d["doluluk"] == "dolu" and d["doluluk_guven"] == 0.9


def test_gercek_model_uc_seviye():
    m = model_yukle()
    if m is None:
        return
    assert DOLULUK_MODELI.exists() and set(m.siniflar) == {"dolu", "kismen", "bitmis"}
    assert doluluk_tahmini(m, np.full((275, 555, 3), 150, np.uint8))["seviye"] in SEVIYE_ADLARI
