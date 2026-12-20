"""Bölmedeki yemeğin ne kadarının yendiği: hiç yenmemiş / az yenmiş / bitmiş.

Neden ayrı bir model: kalan oranı yemek maskesinin alanından hesaplamak (src.segment.kalan_oranlari)
açık renkli yemeklerde çalışmıyor. Çorba, pilav ve yoğurt çeliğe renkçe çok yakın olduğu için
bölütme dolu bir bölmede bile hiç alan bulmayabiliyor; ince bir çorba izi ise tam kalınlıkta yemek
gibi sayılıyor. Bunun yerine bölmenin tamamının görüntüsünden üç seviyeyi doğrudan tanıyan küçük
bir sınıflandırıcı kullanılır: ImageNet'te önceden eğitilmiş yolo26s-cls, etiketli gerçek tepsi
bölmeleriyle ince ayarlanmıştır (transfer öğrenme). Eğitim ve ölçüm: tools/doluluk_egit.py.

Seviyeler:
    dolu    hiç yenmemiş ya da neredeyse hiç yenmemiş
    kismen  az yenmiş / bir kısmı yenmiş, belirgin yemek kalmış
    bitmis  bitmiş: boş, yalnızca iz ya da yemek dışı nesne (peçete, bardak)
"""
from pathlib import Path

from src.tray_template import KOK
from src.yolo import YoloSiniflandirici

DOLULUK_MODELI = KOK / "models" / "doluluk_cls.onnx"
SEVIYELER = ("dolu", "kismen", "bitmis")
SEVIYE_ADLARI = {"dolu": "Hiç yenmemiş", "kismen": "Az yenmiş", "bitmis": "Bitmiş"}


def model_yukle(yol=DOLULUK_MODELI):
    """Model dosyası ve onnxruntime varsa sınıflandırıcı, yoksa None."""
    try:
        return YoloSiniflandirici(yol) if Path(yol).exists() else None
    except ImportError:
        return None


def doluluk_tahmini(model, bolme_goruntusu):
    """bolme_goruntusu: bölmenin tamamı, beyaz dengesi yapılmış düzeltilmiş tepsiden (yolo.bolme_kirpimi).

    Dönüş: {"seviye": "dolu"|"kismen"|"bitmis", "seviye_adi", "guven", "olasiliklar": {seviye: p}}
    """
    p = model.olasiliklar(bolme_goruntusu)
    seviye = max(p, key=p.get)
    return {"seviye": seviye, "seviye_adi": SEVIYE_ADLARI[seviye], "guven": round(float(p[seviye]), 3),
            "olasiliklar": {s: round(float(p.get(s, 0.0)), 3) for s in SEVIYELER}}
