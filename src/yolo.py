"""YOLO ile yemek tanıma (sınıflandırma) ve günün menüsüyle karşılaştırma.

Akış (her bölme için):
  1. Segmentasyonun bulduğu yemek bölgesi kırpılır (yemek_kirpimi).
  2. YOLO sınıflandırma modeli kırpımın hangi yemek olduğunu, eğitildiği TÜM
     yemekler arasında olasılıklarla söyler.
  3. Menüyle karşılaştırma (menuyle_karsilastir). Varsayılan: menü yalnızca uyarıdır.
       - Kısıt yokken (izinli=None; uygulamanın varsayılanı) YOLO'nun ilk tahmini
         kabul edilir. Günün menüsü verilmişse tahmin menüdeyse "dogrulandi",
         değilse "menude_yok_uyari" olur: tahmin değiştirilmez, menüdeki en olası
         yemek "menu_onerisi" olarak raporlanır. Okulun menüsü yanlış olabilir
         (10 Aralık: menüde ıspanak, tepside taze fasulye).
       - Menü kısıtı açıkken (izinli verilir; son çare ve deneyler için):
           - İlk tahmin günün menüsünde (ve bölmeye uygun) ise: "dogrulandi".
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
# Boş bölme sınıfı: yemek yok ya da yalnızca yemek dışı nesne (peçete, bardak, paket).
# Bu sınıfı bilen bir model, bölütme yemek bulamadığında bölmenin tamamına bakıp
# "boş mu, yoksa bölütmenin kaçırdığı bir yemek mi (ör. yoğurt kalıntısı)" kararını verir.
BOS_SINIF = "bos_bolme"
EN_AZ_YEMEK_PIKSELI = 200                  # bundan az maske pikseli: bölütme yemek bulamadı


# --------------------------------------------------------------------------
# Kırpım ve ön işleme
# --------------------------------------------------------------------------
def bolme_kirpimi(wb, bilgi, bolme):
    """Bölmenin tamamı (şablondaki kutusu)."""
    x0, y0, x1, y1 = bilgi["bolmeler"][bolme]["kutu"]
    return wb[y0:y1, x0:x1]


def bolme_tahmini(model, wb, maske, bolme_goruntusu):
    """Bir bölme için YOLO kararı.

    - Model boş bölme sınıfını biliyorsa önce bölmenin tamamına bakılır: en olası sınıf BOS_SINIF ise
      bölme boştur (kaynak "bolme"), bölütme bir şey bulmuş olsa da (çelikte parlama, peçete, bardak).
      Boş sınıfı yalnızca bölmenin tamamından kırpımlarla eğitildiği için "boş mu?" sorusu da bölmenin
      tamamına sorulur; küçük bir parlama kırpımına sorulursa model onu bir yemeğe benzetir.
    - Boş değilse ve bölütme yemek bulduysa yemek kırpımı sınıflandırılır (kaynak "maske"); model
      kırpıma da boş derse (kırpım yalnızca çelik ve parlamaysa) bölme yine boştur.
    - Bölütme bulamadıysa bölmenin tamamının sınıflandırması kullanılır (kaynak "bolme"):
      bölütmenin kaçırdığı yemek (çelikteki yoğurt kalıntısı) böyle bulunur.
    Boş bölme sınıfını bilmeyen eski modellerde davranış eskisi gibidir: yemek kırpımı, yemek yoksa boş.

    Dönüş: {"olasiliklar": {yemek: p} (BOS_SINIF çıkarılmış) veya None, "kaynak": "maske" | "bolme" | None,
            "bos": bool, "bos_olasiligi": float veya None (bölmenin tamamına göre)}
    """
    kirpim = yemek_kirpimi(wb, maske) if (np.asarray(maske) > 0).sum() >= EN_AZ_YEMEK_PIKSELI else None
    tam = None
    if BOS_SINIF in model.siniflar:
        tam = model.olasiliklar(bolme_goruntusu)
        bos_olasiligi = round(float(tam[BOS_SINIF]), 3)
        if max(tam, key=tam.get) == BOS_SINIF:
            return {"olasiliklar": None, "kaynak": "bolme", "bos": True, "bos_olasiligi": bos_olasiligi}
    if kirpim is not None:
        olasilik, kaynak = model.olasiliklar(kirpim), "maske"
    elif tam is not None:
        olasilik, kaynak = tam, "bolme"
    else:
        return {"olasiliklar": None, "kaynak": None, "bos": True, "bos_olasiligi": None}
    bos = tam is not None and max(olasilik, key=olasilik.get) == BOS_SINIF
    yemekler = {s: p for s, p in olasilik.items() if s != BOS_SINIF}
    return {"olasiliklar": None if bos else yemekler, "kaynak": kaynak, "bos": bos,
            "bos_olasiligi": bos_olasiligi if tam is not None else None}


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


def kare_doldur(bgr, renk=(114, 114, 114)):
    """Fotoğrafı kırpmadan kareye tamamlar (kısa kenarlara gri şerit ekler)."""
    h, w = bgr.shape[:2]
    k = max(h, w)
    ust, sol = (k - h) // 2, (k - w) // 2
    return cv2.copyMakeBorder(bgr, ust, k - h - ust, sol, k - w - sol, cv2.BORDER_CONSTANT, value=renk)


YEMEK_DEGIL_ESIGI = 0.40


def genel_tahmin(model, bgr, aday_sayisi=5, emin_esigi=0.5):
    """Tabldot dışı, serbest bir yemek fotoğrafında tahmin (tepsi aranmaz).

    Test zamanı çoğaltma: üç görünümün olasılıkları ortalanır.
      orta     : ortadan kare kırpım (ultralytics'in varsayılan ön işlemesi)
      tamami   : fotoğrafın tamamı, kareye doldurulmuş (kenardaki yemek kırpılmasın)
      ayna     : ortadan kırpımın yatay aynası
    Dönüş: {"adaylar": [(sinif, olasilik), ...] (boş sınıfı hariç, en olası önce),
            "bos_olasiligi", "bos": en olası sınıf boş bölme mi, "emin": en olası yemek >= emin_esigi,
            "gorunumler": {ad: bgr}}
    """
    gorunumler = {"orta": bgr, "tamami": kare_doldur(bgr), "ayna": cv2.flip(bgr, 1)}
    toplam, gorus = {}, []
    for g in gorunumler.values():
        p_g = model.olasiliklar(g)
        gorus.append(max(p_g, key=p_g.get))
        for s, p in p_g.items():
            toplam[s] = toplam.get(s, 0.0) + p / len(gorunumler)
    bos_p = toplam.pop(BOS_SINIF, 0.0)
    adaylar = sorted(toplam.items(), key=lambda kv: -kv[1])[:aday_sayisi]
    en = adaylar[0] if adaylar else (None, 0.0)
    birlik = sum(1 for s in gorus if s == en[0])
    # Yemek değil: model bildiği yemeklerden birini seçmek zorunda; yemek olmayan fotoğrafta (logo, eşya,
    # insan) olasılık dağılır ya da üç görünüm farklı yemek söyler. Bu iki işaretten biri varsa reddedilir.
    yemek_degil = (not (bool(adaylar) and bos_p > en[1])) and (en[1] < YEMEK_DEGIL_ESIGI or
                                                             (en[1] < 0.6 and birlik < 2))
    return {"adaylar": adaylar, "bos_olasiligi": bos_p, "gorus_birligi": birlik, "yemek_degil": yemek_degil,
            "bos": bool(adaylar) and bos_p > adaylar[0][1] or not adaylar,
            "emin": bool(adaylar) and adaylar[0][1] >= emin_esigi, "gorunumler": gorunumler}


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
def menuyle_karsilastir(olasiliklar, izinli, gunun=None):
    """YOLO'nun tahminini günün menüsüyle (ve bölme kategorisiyle) karşılaştırır.

    olasiliklar: {sinif: p} (tüm sınıflar)
    izinli: bu bölmeye o gün konabilecek yemekler (set) veya None (kısıt yok)
    gunun: günün yemekleri (set). Yalnızca kısıt yokken kullanılır: tahmin
           değiştirilmez, menüde olmayan bir yemek için uyarı verilir.

    Dönüş: {
      "yolo_tahmin": YOLO'nun kısıtsız ilk tahmini, "yolo_guven": olasılığı,
      "sinif": kabul edilen yemek (veya None), "guven": kabul edilen yemeğin
               menü adayları içindeki payı (adayların olasılıkları 1'e normalize;
               kısıt yokken YOLO olasılığı),
      "menu_durumu": "dogrulandi" | "menude_yok" | "menude_yok_uyari" | "model_bilmiyor" | "kisitsiz",
      "menu_onerisi": kısıt yokken tahmin menüde değilse menüdeki en olası yemek, yoksa None,
      "adaylar": {aday: normalize olasılık}
    }
    """
    yolo_tahmin = max(olasiliklar, key=olasiliklar.get)
    sonuc = {"yolo_tahmin": yolo_tahmin, "yolo_guven": round(olasiliklar[yolo_tahmin], 3),
             "menu_onerisi": None}
    if izinli is None:
        durum = "kisitsiz"
        if gunun:                                    # menü yalnızca uyarı için
            if yolo_tahmin in gunun:
                durum = "dogrulandi"
            else:
                durum = "menude_yok_uyari"
                menudekiler = sorted(s for s in gunun if s in olasiliklar)
                if menudekiler:
                    sonuc["menu_onerisi"] = max(menudekiler, key=olasiliklar.get)
        return {**sonuc, "sinif": yolo_tahmin, "guven": round(olasiliklar[yolo_tahmin], 3),
                "menu_durumu": durum, "adaylar": {}}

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
    "menude_yok_uyari": "Menüde yok (yalnızca uyarı; tahmin değiştirilmedi)",
    "model_bilmiyor": "YOLO bu yemekleri tanımıyor (k-NN kullanıldı)",
    "kisitsiz": "Menü kısıtı kapalı",
    "knn": "k-NN menüdeki adaylar arasından seçti",
    "bos": "Bölme boş",
    "taninamadi": "Yemek sayılmadı: model emin değil ya da bardak, peçete gibi yemek dışı bir şey",
}
