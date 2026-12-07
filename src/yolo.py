"""YOLO ile yemek tanıma (sınıflandırma) ve günün menüsüyle karşılaştırma.

Akış (her bölme için):
  1. Segmentasyonun bulduğu yemek bölgesi kırpılır (yemek_kirpimi).
  2. YOLO sınıflandırma modeli kırpımın hangi yemek olduğunu, eğitildiği TÜM
     yemekler arasında olasılıklarla söyler.
  3. Menüyle karşılaştırma (menuyle_karsilastir):
       - YOLO'nun ilk tahmini günün menüsünde (ve bölmeye uygun) ise: "dogrulandi".
       - Değilse: menüdeki adaylar arasında YOLO'nun en yüksek olasılık verdiği
         yemek seçilir ve sonuç "menude_yok" olarak işaretlenir (YOLO'nun asıl
         tahmini de raporlanır).
       - Model menüdeki yemeklerin hiçbirini tanımıyorsa: "model_bilmiyor";
         hat bu durumda k-NN'e döner.

Model: ultralytics YOLO sınıflandırma modeli (ör. yolo11n-cls), ONNX olarak
dışa aktarılmış hali (models/yemek_yolo_cls.onnx). Eğitim: tools/yolo_egit.py.
Çıkarım için yalnızca onnxruntime gerekir; PyTorch / ultralytics yalnızca
eğitimde kullanılır.

Not (ders gereksinimi): YOLO hazır bir derin öğrenme modelidir; tanımanın ana
yöntemi olarak kullanılır, ekibin NumPy ile yazdığı k-NN ise her sonuçta
karşılaştırma olarak hesaplanır ve değerlendirmede iki yöntem kıyaslanır.
"""
import ast
import json
from pathlib import Path

import cv2
import numpy as np

from src.tray_template import KOK

MODEL_YOLU = KOK / "models" / "yemek_yolo_cls.onnx"


# --------------------------------------------------------------------------
# Kırpım ve ön işleme
# --------------------------------------------------------------------------
def yemek_kirpimi(bgr, maske, pay=0.08, min_kenar=32):
    """Yemek maskesinin çevreleyen kutusunu (kenarlarından %pay genişletilmiş) kırpar.

    Eğitimde de aynı fonksiyon kullanılır (tools/yolo_egit.py), böylece model
    çalışma anında göreceği görüntüye benzer kırpımlarla eğitilir.
    """
    ys, xs = np.nonzero(maske > 0)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px, py = int((x1 - x0) * pay), int((y1 - y0) * pay)
    h, w = maske.shape[:2]
    x0, y0 = max(0, x0 - px), max(0, y0 - py)
    x1, y1 = min(w, x1 + px), min(h, y1 + py)
    if (x1 - x0) < min_kenar or (y1 - y0) < min_kenar:
        return None
    return bgr[y0:y1, x0:x1]


def on_isle_yolo(bgr, boyut=224):
    """ultralytics sınıflandırma ön işlemesi: kısa kenar `boyut`a ölçeklenir,
    ortadan kare kırpılır, RGB'ye çevrilip 0-1 aralığına bölünür. Çıktı 1x3xHxW."""
    h, w = bgr.shape[:2]
    olcek = boyut / min(h, w)
    yeni = cv2.resize(bgr, (max(boyut, round(w * olcek)), max(boyut, round(h * olcek))),
                      interpolation=cv2.INTER_LINEAR)
    h, w = yeni.shape[:2]
    y0, x0 = (h - boyut) // 2, (w - boyut) // 2
    kare = yeni[y0:y0 + boyut, x0:x0 + boyut]
    rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class YoloSiniflandirici:
    """ONNX'e aktarılmış YOLO sınıflandırma modeli."""

    def __init__(self, yol=MODEL_YOLU):
        import onnxruntime as ort

        self.yol = Path(yol)
        self.oturum = ort.InferenceSession(str(self.yol), providers=["CPUExecutionProvider"])
        girdi = self.oturum.get_inputs()[0]
        self.girdi_adi = girdi.name
        meta = self.oturum.get_modelmeta().custom_metadata_map
        yan_dosya = self.yol.with_suffix(".json")
        ek = json.loads(yan_dosya.read_text(encoding="utf-8")) if yan_dosya.exists() else {}

        # Sınıf adları: önce yan JSON, yoksa ultralytics'in ONNX metadata'sı ("{0: 'eriste', ...}")
        if "siniflar" in ek:
            self.siniflar = list(ek["siniflar"])
        elif "names" in meta:
            adlar = ast.literal_eval(meta["names"])
            self.siniflar = [adlar[i] for i in sorted(adlar)]
        else:
            raise ValueError(f"{self.yol.name}: sınıf adları bulunamadı (metadata 'names' veya yan JSON)")

        boyut = ek.get("imgsz") or (ast.literal_eval(meta["imgsz"])[0] if "imgsz" in meta else None)
        if boyut is None:
            sekil = girdi.shape
            boyut = sekil[2] if isinstance(sekil[2], int) else 224
        self.boyut = int(boyut)
        self.bilgi = ek

    def olasiliklar(self, bgr):
        """{sinif: olasılık} — eğitimdeki tüm sınıflar üzerinde, toplamı 1."""
        cikti = np.asarray(self.oturum.run(None, {self.girdi_adi: on_isle_yolo(bgr, self.boyut)})[0]).ravel()
        if cikti.min() < 0 or abs(cikti.sum() - 1) > 1e-3:   # model ham skor (logit) veriyorsa
            cikti = _softmax(cikti)
        return {s: float(p) for s, p in zip(self.siniflar, cikti)}


def model_yukle(yol=MODEL_YOLU):
    """Model dosyası ve onnxruntime varsa YoloSiniflandirici, yoksa None."""
    if not Path(yol).exists():
        return None
    try:
        return YoloSiniflandirici(yol)
    except ImportError:
        return None


# --------------------------------------------------------------------------
# Menüyle karşılaştırma
# --------------------------------------------------------------------------
def menuyle_karsilastir(olasiliklar, izinli):
    """YOLO'nun tahminini günün menüsüyle (ve bölme kategorisiyle) karşılaştırır.

    olasiliklar: {sinif: p} (tüm sınıflar)
    izinli: bu bölmeye o gün konabilecek yemekler (set) veya None (kısıt yok)

    Dönüş: {
      "yolo_tahmin": YOLO'nun kısıtsız ilk tahmini, "yolo_guven": olasılığı,
      "sinif": kabul edilen yemek (veya None), "guven": kabul edilen yemeğin
               menü adayları içindeki payı (adayların olasılıkları 1'e normalize),
      "menu_durumu": "dogrulandi" | "menude_yok" | "model_bilmiyor" | "kisitsiz",
      "adaylar": {aday: normalize olasılık}
    }
    """
    yolo_tahmin = max(olasiliklar, key=olasiliklar.get)
    sonuc = {"yolo_tahmin": yolo_tahmin, "yolo_guven": round(olasiliklar[yolo_tahmin], 3)}
    if izinli is None:
        return {**sonuc, "sinif": yolo_tahmin, "guven": round(olasiliklar[yolo_tahmin], 3),
                "menu_durumu": "kisitsiz", "adaylar": {}}

    adaylar = {s: olasiliklar[s] for s in izinli if s in olasiliklar}
    if not adaylar:
        return {**sonuc, "sinif": None, "guven": None, "menu_durumu": "model_bilmiyor", "adaylar": {}}
    toplam = sum(adaylar.values()) or 1.0
    adaylar = {s: p / toplam for s, p in adaylar.items()}
    secilen = max(adaylar, key=adaylar.get)
    durum = "dogrulandi" if yolo_tahmin == secilen else "menude_yok"
    return {**sonuc, "sinif": secilen, "guven": round(adaylar[secilen], 3), "menu_durumu": durum,
            "adaylar": {s: round(p, 3) for s, p in sorted(adaylar.items(), key=lambda t: -t[1])}}


MENU_DURUMU_METNI = {
    "dogrulandi": "Menüyle uyuşuyor",
    "menude_yok": "YOLO menüde olmayan bir yemek gördü",
    "model_bilmiyor": "YOLO bu yemekleri tanımıyor (k-NN kullanıldı)",
    "kisitsiz": "Menü kısıtı kapalı",
    "knn": "k-NN menüdeki adaylar arasından seçti",
    "bos": "Bölme boş",
}
