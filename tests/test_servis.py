"""src/servis.py: başka bir arayüzün kullanacağı JSON sonucu."""
import json

import numpy as np
import pytest

from src.tray_template import KOK
from src.yolo import MODEL_YOLU

pytest.importorskip("onnxruntime")
pytestmark = pytest.mark.skipif(not MODEL_YOLU.exists(), reason="YOLO modeli yok")


@pytest.fixture(scope="module")
def servis():
    from src.servis import TepsiServisi
    return TepsiServisi()


def test_okunamayan_dosya(servis):
    r = servis.analiz(b"bu bir resim degil")
    assert r == {"tepsi_bulundu": False, "hata": r["hata"]} and "okunamadı" in r["hata"]


def test_ornek_tepsi_json(servis):
    veri = (KOK / "data" / "ornekler" / "artik_001.jpg").read_bytes()
    r = servis.analiz(veri, tarih="2026-12-10", gorseller=True)
    json.dumps(r)                                    # numpy tipi kalmamalı
    assert r["tepsi_bulundu"] and r["tarih"] == "2026-12-10"
    assert [b["bolme"] for b in r["bolmeler"]] == ["corba", "tatli_yogurt", "ana_yemek_1", "ana_yemek_2"]
    for b in r["bolmeler"]:
        assert b["durum"] in ("yemek", "bos")
        assert b["doluluk"] in ("dolu", "kismen", "bitmis") and b["doluluk_adi"]   # models/doluluk_cls.onnx var
        if b["durum"] == "bos":
            assert b["yemek"] is None and b["kalan_yuzde"] is None and b["adaylar"] == []
        else:
            assert b["adaylar"][0]["yemek"] == b["yemek"] and len(b["adaylar"]) == 5
            assert b["miktar_olculemedi"] or 0 <= b["kalan_yuzde"] <= 100
    assert set(r["gorseller"]) == {"duzeltilmis", "maskeler"}


def test_bgr_dizi_de_kabul_edilir(servis):
    import cv2
    g = cv2.imread(str(KOK / "data" / "ornekler" / "artik_001.jpg"))
    assert isinstance(g, np.ndarray) and servis.analiz(g)["tepsi_bulundu"]
