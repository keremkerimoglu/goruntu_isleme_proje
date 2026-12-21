"""Yemek / yemek değil kapısı (src.kapi): ön işleme ve onnxruntime ile çıkarım (küçük sahte modelle)."""
import json

import numpy as np
import pytest

from src.kapi import model_yukle, on_isle
from tests.onnx_kucuk import renk_modeli


def test_on_isle_timm_gibi():
    g = np.full((300, 600, 3), 255, np.uint8)
    x = on_isle(g, 384, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-4)       # beyaz, R kanalı


def test_kapi_modeli_yemek_ve_yemek_degil(tmp_path):
    pytest.importorskip("onnxruntime")
    yol = tmp_path / "kapi_yemek.onnx"
    renk_modeli(yol, {"food_or_drink": (200, 150, 60), "not_food_or_drink": (40, 90, 200)}, boyut=64)
    (tmp_path / "kapi_yemek.json").write_text(json.dumps({"boyut": 64, "ortalama": [0, 0, 0], "sapma": [1, 1, 1]}))
    m = model_yukle(yol)
    sari = np.zeros((80, 80, 3), np.uint8); sari[:] = (60, 150, 200)            # BGR
    mavi = np.zeros((80, 80, 3), np.uint8); mavi[:] = (200, 90, 40)
    assert m.yemek_mi(sari)[0] and not m.yemek_mi(mavi)[0]


def test_model_yoksa_none(tmp_path):
    assert model_yukle(tmp_path / "yok.onnx") is None
