"""Testler için küçük bir ONNX sınıflandırma modeli üretir (onnx paketi gerektirmez).

Model, YOLO sınıflandırma modelinin dışarıdan görünüşünü taklit eder:
girdi "images" 1x3xHxW (RGB, 0-1), çıktı "output0" 1xK olasılık, metadata'da
ultralytics biçiminde "names" ve "imgsz". İçi basittir: kanal ortalamaları ->
doğrusal katman -> softmax. Böylece çıkarım kodu (ön işleme, metadata okuma,
olasılık sözlüğü, menü karşılaştırması) gerçek bir YOLO modeli olmadan sınanır.

ONNX bir protobuf dosyasıdır; burada protobuf kodlaması elle yapılır.
"""
import numpy as np


def _varint(n):
    b = bytearray()
    n &= (1 << 64) - 1
    while True:
        x = n & 0x7F
        n >>= 7
        b.append(x | (0x80 if n else 0))
        if not n:
            return bytes(b)


def _alan(no, tur, deger):
    anahtar = _varint((no << 3) | tur)
    if tur == 0:
        return anahtar + _varint(deger)
    if isinstance(deger, str):
        deger = deger.encode()
    return anahtar + _varint(len(deger)) + deger


def _tensor_tipi(sekil):
    boyutlar = b"".join(_alan(1, 2, _alan(1, 0, d)) for d in sekil)
    tensor = _alan(1, 0, 1) + _alan(2, 2, boyutlar)          # elem_type=FLOAT, shape
    return _alan(1, 2, tensor)                                 # TypeProto.tensor_type


def _deger_bilgisi(ad, sekil):
    return _alan(1, 2, ad) + _alan(2, 2, _tensor_tipi(sekil))


def _dugum(op, girdiler, ciktilar, ad, nitelikler=b""):
    return (b"".join(_alan(1, 2, g) for g in girdiler) + b"".join(_alan(2, 2, c) for c in ciktilar)
            + _alan(3, 2, ad) + _alan(4, 2, op) + nitelikler)


def _baslangic(ad, dizi):
    dizi = np.asarray(dizi, dtype=np.float32)
    return (b"".join(_alan(1, 0, d) for d in dizi.shape) + _alan(2, 0, 1) + _alan(8, 2, ad)
            + _alan(9, 2, dizi.tobytes()))


def kucuk_model(siniflar, agirlik, sapma, boyut=224):
    """agirlik: 3xK (RGB ortalamasından logit), sapma: K"""
    k = len(siniflar)
    eksen = _alan(5, 2, _alan(1, 2, "axis") + _alan(20, 0, 2) + _alan(3, 0, 1))   # Flatten axis=1
    graf = (_alan(1, 2, _dugum("GlobalAveragePool", ["images"], ["havuz"], "havuz"))
            + _alan(1, 2, _dugum("Flatten", ["havuz"], ["duz"], "duz", eksen))
            + _alan(1, 2, _dugum("Gemm", ["duz", "W", "b"], ["logit"], "gemm"))
            + _alan(1, 2, _dugum("Softmax", ["logit"], ["output0"], "softmax"))
            + _alan(2, 2, "kucuk")
            + _alan(5, 2, _baslangic("W", agirlik)) + _alan(5, 2, _baslangic("b", sapma))
            + _alan(11, 2, _deger_bilgisi("images", [1, 3, boyut, boyut]))
            + _alan(12, 2, _deger_bilgisi("output0", [1, k])))
    adlar = "{" + ", ".join(f"{i}: '{s}'" for i, s in enumerate(siniflar)) + "}"
    meta = (_alan(14, 2, _alan(1, 2, "names") + _alan(2, 2, adlar))
            + _alan(14, 2, _alan(1, 2, "imgsz") + _alan(2, 2, f"[{boyut}, {boyut}]")))
    return (_alan(1, 0, 8) + _alan(2, 2, "test") + _alan(7, 2, graf)
            + _alan(8, 2, _alan(1, 2, "") + _alan(2, 0, 13)) + meta)


def renk_modeli(yol, renkler, boyut=224):
    """renkler: {sinif: (R, G, B) 0-255}. Her sınıf için logit = -||rgb - renk||^2 'ye
    eşdeğer doğrusal katman kurar (en yakın renk en yüksek olasılığı alır)."""
    siniflar = list(renkler)
    c = np.array([renkler[s] for s in siniflar], dtype=np.float32) / 255.0   # K x 3
    olcek = 40.0
    W = (2 * c.T) * olcek                      # 3 x K
    b = -(c ** 2).sum(axis=1) * olcek          # K
    with open(yol, "wb") as f:
        f.write(kucuk_model(siniflar, W, b, boyut))
    return siniflar

