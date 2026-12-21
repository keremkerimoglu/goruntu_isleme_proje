"""Tepsi analizini başka bir uygulamadan (web sitesi, API) kullanmak için tek giriş noktası.

Streamlit arayüzü (src/app.py) dışında bir arayüz yapılacaksa bu sınıf kullanılır. Model ve sabitler
bir kez yüklenir, her fotoğraf için JSON'a çevrilebilir bir sözlük döner (numpy dizisi yok).

    from src.servis import TepsiServisi
    servis = TepsiServisi()                                   # sunucu açılırken bir kez
    sonuc = servis.analiz(open("tepsi.jpg", "rb").read())     # dosya baytları ya da BGR görüntü
    sonuc = servis.analiz(veri, tarih="2026-12-14", gorseller=True)

Örnek bir Flask uç noktası (Flask projeye bağımlılık olarak eklenmedi):

    @app.post("/analiz")
    def analiz():
        return servis.analiz(request.files["foto"].read(), tarih=request.form.get("tarih"))

Dönüş:
    {"tepsi_bulundu": True, "sure_sn": 1.4, "tarih": "2026-12-14" | None, "model": {"egitim_tarihi", "baslangic_modeli", "sinif_sayisi"},
     "bolmeler": [
        {"bolme": "corba", "bolme_adi": "Çorba",
         "durum": "yemek" | "bos",
         "yemek": "brokoli_corbasi" | None, "yemek_adi": "Brokoli Çorbası" | None,
         "guven": 0.93 | None,                 # modelin olasılığı (0-1)
         "kalan_yuzde": 41.5 | None,           # bölmede kalan yemek; ölçülemediyse None
         "miktar_olculemedi": False,           # doluluk modeli yok ve yemeğin alanı bulunamadı
         "kalan_yontemi": "seviye" | "seviye+alan" | "alan",   # kalanın nasıl ölçüldüğü (src/kalan.py)
         "doluluk": "dolu" | "kismen" | "bitmis" | None,   # doluluk modeli (src/doluluk.py) yoksa None
         "doluluk_adi": "Hiç yenmemiş" | "Az yenmiş" | "Bitmiş", "doluluk_guven": 0.91 | None,
         "menu_uyarisi": "Menüde yok ..." | None,   # yalnızca tarih verildiyse
         "adaylar": [{"yemek", "yemek_adi", "olasilik"}, ...]},   # en olası 5
        ...],
     "gorseller": {"duzeltilmis": "<base64 JPEG>", "maskeler": "<base64 JPEG>"}}   # gorseller=True ise
    Tepsi bulunamazsa: {"tepsi_bulundu": False, "hata": "..."}

Komut satırından:
    python -m src.servis data/ornekler/artik_001.jpg [--tarih 2026-12-10] [--knn]
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.doluluk import model_yukle as doluluk_modeli_yukle  # noqa: E402
from src.pipeline import analiz_et, siniflandirici_hazirla  # noqa: E402
from src.segment import maskeleri_ciz  # noqa: E402
from src.tray_template import KOK, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MODEL_YOLU, YoloSiniflandirici  # noqa: E402

BOLME_ADLARI = {"corba": "Çorba", "tatli_yogurt": "Tatlı / yoğurt",
                "ana_yemek_1": "Ana bölme 1", "ana_yemek_2": "Ana bölme 2"}
ADAY_SAYISI = 5


class _KNNYok:
    """k-NN kapalıyken yer tutucu: hiç oy vermez (YOLO ana yöntemdir, k-NN yalnızca karşılaştırma)."""

    def oylar(self, v, izinli=None):
        return {}

    def predict(self, X, izinli=None):
        return [None] * len(X)


def _base64_jpeg(bgr, en=900):
    olcek = en / bgr.shape[1]
    kucuk = cv2.resize(bgr, (en, int(bgr.shape[0] * olcek)), interpolation=cv2.INTER_AREA) if olcek < 1 else bgr
    return base64.b64encode(cv2.imencode(".jpg", kucuk, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()).decode()


class TepsiServisi:
    def __init__(self, model_yolu=MODEL_YOLU, knn=False):
        """model_yolu: ONNX modeli. knn=True: k-NN karşılaştırması da hesaplanır (açılışta referans
        görsellerinin öznitelikleri çıkarıldığı için yavaş açılır; sonuç değişmez, yalnızca knn_sinif eklenir)."""
        self.yolo = YoloSiniflandirici(model_yolu)
        self.doluluk = doluluk_modeli_yukle()             # models/doluluk_cls.onnx yoksa None
        self.bilgi, self.sablon = bolmeleri_yukle(), sablonu_yukle()
        db = self._db()
        self.adlar = menu_mod.sinif_adlari(db)
        self.knn = siniflandirici_hazirla(menu_mod.tum_siniflar(db))[0] if knn else _KNNYok()
        b = self.yolo.bilgi
        self.model_bilgisi = {"egitim_tarihi": b.get("egitim_tarihi"), "baslangic_modeli": b.get("baslangic_modeli"),
                              "sinif_sayisi": len(self.yolo.siniflar)}

    @staticmethod
    def _db():
        db = menu_mod.baglan()
        if not menu_mod.menulu_tarihler(db):
            for csv_yolu in sorted((KOK / "data" / "menu").glob("*.csv")):
                menu_mod.csv_yukle(db, csv_yolu)
        return db

    def ad(self, sinif):
        return self.adlar.get(sinif) or sinif.replace("_", " ").capitalize()

    def analiz(self, goruntu, tarih=None, gorseller=False):
        """goruntu: dosya baytları (jpg/png/webp) ya da BGR numpy dizisi. tarih: "YYYY-AA-GG" verilirse
        o günün menüsü yalnızca uyarı için kullanılır (tahmin değişmez)."""
        t0 = time.time()
        if isinstance(goruntu, (bytes, bytearray, memoryview)):
            goruntu = cv2.imdecode(np.frombuffer(goruntu, np.uint8), cv2.IMREAD_COLOR)
        if goruntu is None:
            return {"tepsi_bulundu": False, "hata": "Görüntü okunamadı (jpg, png veya webp olmalı)."}
        gunun = menu_mod.gunun_menusu(self._db(), tarih) if tarih else []
        try:
            r = analiz_et(goruntu, gunun, self.knn, menu_kisiti=False, bolme_ipucu=False, ay_menusu=None,
                          bilgi=self.bilgi, sablon=self.sablon, yolo=self.yolo, doluluk_modeli=self.doluluk)
        except ValueError as e:
            return {"tepsi_bulundu": False,
                    "hata": f"Tepsi bulunamadı: {e}. Tepsinin tamamı kadrajda olacak şekilde, üstten çekin."}

        bolmeler = []
        for bolme, s in r["bolmeler"].items():
            yemek = s["sinif"]
            olculemedi = bool(s.get("kalan_olculemedi"))
            uyari = None
            if tarih and s.get("menu_durumu") == "menude_yok_uyari":
                uyari = "Menüde yok" + (f" (menüde en olası: {self.ad(s['menu_onerisi'])})"
                                        if s.get("menu_onerisi") else "")
            adaylar = s.get("ilk5") or []
            bolmeler.append({
                "bolme": bolme, "bolme_adi": BOLME_ADLARI.get(bolme, bolme),
                "durum": "yemek" if yemek else "bos",
                "yemek": yemek, "yemek_adi": self.ad(yemek) if yemek else None,
                "guven": None if s.get("guven") is None else round(float(s["guven"]), 3),
                "kalan_yuzde": None if (not yemek or olculemedi) else float(s["kalan_yuzde"]),
                "miktar_olculemedi": olculemedi,
                "kalan_yontemi": s.get("kalan_yontemi"),
                "doluluk": s.get("doluluk"), "doluluk_adi": s.get("doluluk_adi"),
                "doluluk_guven": s.get("doluluk_guven"),
                "doluluk_duzeltildi": bool(s.get("doluluk_duzeltildi")),   # çorba kenar kontrolü
                "menu_uyarisi": uyari,
                "adaylar": [{"yemek": a, "yemek_adi": self.ad(a), "olasilik": round(float(p), 3)}
                            for a, p in adaylar[:ADAY_SAYISI]] if yemek else [],
            })
            if s.get("knn_sinif") is not None:
                bolmeler[-1]["knn_sinif"] = s["knn_sinif"]

        sonuc = {"tepsi_bulundu": True, "sure_sn": round(time.time() - t0, 2), "tarih": tarih,
                 "model": self.model_bilgisi, "bolmeler": bolmeler}
        if gorseller:
            duz = r["ara"]["duzeltilmis"]
            sonuc["gorseller"] = {"duzeltilmis": _base64_jpeg(duz),
                                  "maskeler": _base64_jpeg(maskeleri_ciz(duz, r["ara"]["maskeler"]))}
        return sonuc


def main():
    p = argparse.ArgumentParser(description="Bir tepsi fotoğrafını analiz eder, sonucu JSON yazar.")
    p.add_argument("foto")
    p.add_argument("--tarih", help="menü uyarıları için gün (YYYY-AA-GG)")
    p.add_argument("--knn", action="store_true", help="k-NN karşılaştırmasını da hesapla (yavaş açılır)")
    a = p.parse_args()
    servis = TepsiServisi(knn=a.knn)
    print(json.dumps(servis.analiz(Path(a.foto).read_bytes(), tarih=a.tarih), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
