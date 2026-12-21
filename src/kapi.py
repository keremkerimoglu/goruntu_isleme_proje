"""Yemek / yemek değil kapısı (Yemek tanıma sayfası için).

Bizim yemek modeli kapalı kümeli: "yemek değil" diye bir sınıfı yok, futbolcu fotoğrafına bile yüksek güvenle
bir yemek adı verebiliyor. Kapı, fotoğrafı yemek modelinden önce "yemek mi, değil mi" diye süzer.
Model: mrdbourke/food-not-food-classifier-nextvit-v2 (Apache 2.0; ~3,5 milyon görselle eğitilmiş, FoodVision
testinde %97,8 doğruluk). tools/kapi_onnx.py ile bir kez ONNX'e çevrilir; burada onnxruntime ile çalışır.
Model dosyası yoksa model_yukle() None döner ve sayfa eski eşik kurallarıyla çalışır.

Tepsi analizinde kullanılmaz: model bütün fotoğraflarla eğitildi, boş çelik bölme kırpımlarında davranışı
ölçülmedi; tepside zaten "boş bölme" sınıfı ve yemek dışı filtresi var.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.tray_template import KOK

KAPI_MODELI = KOK / "models" / "kapi_yemek.onnx"
VARSAYILAN = {"siniflar": ["food_or_drink", "not_food_or_drink"], "yemek_sinifi": "food_or_drink",
              "boyut": 384, "ortalama": [0.485, 0.456, 0.406], "sapma": [0.229, 0.224, 0.225],
              "kirpma_orani": 1.0}
ARADEGERLEME = {"bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}


def on_isle(bgr, boyut, ortalama, sapma, kirpma_orani=1.0, aradegerleme="bicubic"):
    """timm'in değerlendirme dönüşümü: kısa kenar boyut/kirpma_orani olacak şekilde ölçekle, ortadan kırp,
    0-1'e çek, ImageNet ortalaması ve sapmasıyla normalize et. Dönüş: 1x3xHxW float32."""
    h, w = bgr.shape[:2]
    kisa = int(round(boyut / kirpma_orani))
    s = kisa / min(h, w)
    yeni = cv2.resize(bgr, (max(boyut, round(w * s)), max(boyut, round(h * s))),
                      interpolation=ARADEGERLEME.get(aradegerleme, cv2.INTER_CUBIC))
    y0, x0 = (yeni.shape[0] - boyut) // 2, (yeni.shape[1] - boyut) // 2
    rgb = cv2.cvtColor(yeni[y0:y0 + boyut, x0:x0 + boyut], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.float32(ortalama)) / np.float32(sapma)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


class KapiModeli:
    def __init__(self, yol=KAPI_MODELI):
        import onnxruntime as ort
        yol = Path(yol)
        self.oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        self.girdi_adi = self.oturum.get_inputs()[0].name
        bilgi_yolu = yol.with_suffix(".json")
        self.bilgi = {**VARSAYILAN, **(json.loads(bilgi_yolu.read_text(encoding="utf-8"))
                                        if bilgi_yolu.exists() else {})}

    def olasiliklar(self, bgr):
        b = self.bilgi
        x = on_isle(bgr, b["boyut"], b["ortalama"], b["sapma"], b.get("kirpma_orani", 1.0),
                    b.get("aradegerleme", "bicubic"))
        cikti = np.asarray(self.oturum.run(None, {self.girdi_adi: x})[0], dtype=np.float64).ravel()
        if not (np.all(cikti >= 0) and abs(cikti.sum() - 1) < 1e-3):     # logit ise olasılığa çevir
            e = np.exp(cikti - cikti.max())
            cikti = e / e.sum()
        return dict(zip(b["siniflar"], (float(v) for v in cikti)))

    def yemek_mi(self, bgr, esik=0.5):
        """(yemek mi, yemek olasılığı)."""
        p = self.olasiliklar(bgr).get(self.bilgi["yemek_sinifi"], 0.0)
        return p >= esik, p


def model_yukle(yol=KAPI_MODELI):
    """Kapı modeli; dosya yoksa ya da onnxruntime kurulu değilse None."""
    if not Path(yol).exists():
        return None
    try:
        return KapiModeli(yol)
    except Exception:            # bozuk dosya, onnxruntime yok
        return None
