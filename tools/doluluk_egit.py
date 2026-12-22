"""Doluluk modelini (hiç yenmemiş / az yenmiş / bitmiş) eğitir ve test tepsilerinde ölçer.

Etiketler: data/gercek/etiketler.csv'deki "doluluk" sütunu (dolu / kismen / bitmis; belirsiz bölmelerde boş).
Eğitim/test ayrımı yemek etiketleriyle aynıdır (ayrim sütunu): aynı tepsi iki tarafta olmaz.
Boş tepsi fotoğraflarının (data/tepsi/bos_tepsi.jpg, data/bos_tepsiler/*.jpg) bölmeleri eğitime "bitmis" olarak eklenir.

Görüntüler uygulamadaki gibi hazırlanır: tepsi düzeltilir, beyaz dengesi yapılır, bölmenin tamamı kırpılır
(tools/gercek_karsilastir.tepsi_hazirla + src.yolo.bolme_kirpimi). Model ImageNet'te önceden eğitilmiş
yolo26s-cls'den ince ayarlanır (transfer öğrenme); veri az olduğu için sabit tur sayısı kullanılır, en iyi
tur seçilmez. Test bölmeleri eğitimde kullanılmaz; yalnızca --olc ile bir kez ölçülür.

Kullanım:
    python tools/doluluk_egit.py              # kırpımları hazırla, eğit, models/doluluk_cls.onnx yaz, ölç
    python tools/doluluk_egit.py --olc        # yalnızca ölç: ciktilar/doluluk_testi.md
    python tools/doluluk_egit.py --tur 40 --cihaz cpu

Ölçümde karşılaştırma için eski yöntem de hesaplanır: bölütmenin yemek alanı / (bölme alanı x 0,85)
ile kalan yüzde; %10'dan az "bitmiş", %60'tan çok "hiç yenmemiş", arası "az yenmiş"; yemek modeli
bölmeye boş dediyse "bitmiş".
"""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.doluluk import DOLULUK_MODELI, SEVIYE_ADLARI, SEVIYELER, doluluk_tahmini  # noqa: E402
from src.segment import kalan_oranlari  # noqa: E402
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MODEL_YOLU, YoloSiniflandirici, bolme_kirpimi, bolme_tahmini  # noqa: E402
from tools.gercek_karsilastir import ETIKETLER, tepsi_hazirla  # noqa: E402

VERI = KOK / "data" / "doluluk_veri"
CALISMA = KOK / "runs" / "doluluk"
TABLO = KOK / "ciktilar" / "doluluk_testi.md"
BOS_TEPSILER = [KOK / "data" / "tepsi" / "bos_tepsi.jpg"] + sorted((KOK / "data" / "bos_tepsiler").glob("*.jpg"))
ESKI_ESIKLER = (10.0, 60.0)


def etiketleri_oku():
    with open(ETIKETLER, encoding="utf-8", newline="") as f:
        satirlar = [r for r in csv.DictReader(f) if r.get("doluluk") in SEVIYELER]
    if not satirlar:
        sys.exit("etiketler.csv'de doluluk etiketi yok (doluluk sütunu: dolu / kismen / bitmis).")
    return satirlar


def kirpimlari_hazirla(satirlar):
    """data/doluluk_veri/{train,val}/<seviye>/<foto>__<bolme>.jpg (val = test bölmeleri, yalnızca ölçüm)."""
    if VERI.exists():
        shutil.rmtree(VERI)
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    isler = [(r["foto"], r["bolme"], r["doluluk"], "train" if r["ayrim"] == "egitim" else "val") for r in satirlar]
    for yol in BOS_TEPSILER:
        if yol.exists():
            foto = yol.relative_to(KOK).as_posix()
            isler += [(foto, b, "bitmis", "train") for b in bolme_maskeleri(bilgi, sadece_analiz=True)
                      if not any(i[0] == foto and i[1] == b for i in isler)]      # paketli ekmek etiketli bölme boş değil
    sayi = Counter()
    for foto in sorted({i[0] for i in isler}):
        _, wb, _ = tepsi_hazirla(KOK / foto, bilgi, sablon)
        if wb is None:
            print(f"okunamadı: {foto}")
            continue
        for _, bolme, seviye, ayrim in (i for i in isler if i[0] == foto):
            hedef = VERI / ayrim / seviye
            hedef.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", bolme_kirpimi(wb, bilgi, bolme), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
                str(hedef / f"{Path(foto).stem}__{bolme}.jpg"))
            sayi[(ayrim, seviye)] += 1
        print(f"  {foto}")
    print("Kırpımlar:", dict(sorted(sayi.items())))
    return sayi


def egit(tur, cihaz, sayi):
    from ultralytics import YOLO
    model = YOLO("yolo26s-cls.pt")
    model.train(data=str(VERI), epochs=tur, imgsz=224, batch=16, device=cihaz, workers=2, seed=0, deterministic=True,
                val=False, plots=False, project=str(CALISMA.parent), name=CALISMA.name, exist_ok=True,
                fliplr=0.5, flipud=0.5, degrees=10, hsv_h=0.02, hsv_s=0.4, hsv_v=0.3, erasing=0.2)
    son = CALISMA / "weights" / "last.pt"
    onnx = Path(YOLO(str(son)).export(format="onnx", imgsz=224))
    DOLULUK_MODELI.parent.mkdir(exist_ok=True)
    shutil.copy(onnx, DOLULUK_MODELI)
    adlar = YOLO(str(son)).names
    DOLULUK_MODELI.with_suffix(".json").write_text(json.dumps({
        "siniflar": [adlar[i] for i in sorted(adlar)], "imgsz": 224, "baslangic_modeli": "yolo26s-cls.pt",
        "egitim_tarihi": datetime.now().isoformat(timespec="minutes"), "tur": tur, "agirlik": "last.pt",
        "veri": {f"{a}/{s}": n for (a, s), n in sorted(sayi.items())}}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Model yazıldı: {DOLULUK_MODELI.relative_to(KOK)}")


def eski_yontem(kalan_yuzde, bos):
    if bos or kalan_yuzde < ESKI_ESIKLER[0]:
        return "bitmis"
    return "dolu" if kalan_yuzde > ESKI_ESIKLER[1] else "kismen"


def olc(satirlar):
    if not DOLULUK_MODELI.exists():
        sys.exit(f"Model yok: {DOLULUK_MODELI.relative_to(KOK)}")
    model = YoloSiniflandirici(DOLULUK_MODELI)
    yemek = YoloSiniflandirici(MODEL_YOLU) if MODEL_YOLU.exists() else None
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    test = [r for r in satirlar if r["ayrim"] == "test"]
    kayit = []
    for foto in sorted({r["foto"] for r in test}):
        _, wb, maskeler = tepsi_hazirla(KOK / foto, bilgi, sablon)
        if wb is None:
            print(f"okunamadı: {foto}")
            continue
        oranlar = kalan_oranlari(maskeler, bilgi)
        for r in (r for r in test if r["foto"] == foto):
            tam = bolme_kirpimi(wb, bilgi, r["bolme"])
            bos = yemek is not None and bolme_tahmini(yemek, wb, maskeler[r["bolme"]], tam)["bos"]
            yeni = doluluk_tahmini(model, tam)["seviye"]
            kayit.append({"foto": Path(foto).stem, "bolme": r["bolme"], "gercek": r["doluluk"], "yeni": yeni,
                          "eski": eski_yontem(oranlar[r["bolme"]]["kalan_yuzde"], bos),
                          "kalan": round(oranlar[r["bolme"]]["kalan_yuzde"], 1)})
    n = len(kayit)
    md = [f"# Doluluk testi ({n} test bölmesi)", "",
          "Seviyeler: hiç yenmemiş (dolu), az yenmiş (kısmen), bitmiş. Test tepsileri eğitimde kullanılmadı.", "",
          "| Yöntem | Doğru |", "|---|---|"]
    for ad, anahtar in (("Eski: bölütme alanı / (bölme x 0,85), eşik %10 / %60", "eski"),
                        ("Yeni: doluluk modeli (yolo26s-cls ince ayar)", "yeni")):
        d = sum(k[anahtar] == k["gercek"] for k in kayit)
        md.append(f"| {ad} | %{100 * d / n:.1f} ({d}/{n}) |")
        print(f"{anahtar:5s} %{100 * d / n:.1f} ({d}/{n})")
    for anahtar in ("eski", "yeni"):
        md += ["", f"Karışıklık matrisi ({anahtar}; satır gerçek, sütun tahmin):", "",
               "| | " + " | ".join(SEVIYE_ADLARI[s] for s in SEVIYELER) + " |", "|---|---|---|---|"]
        for g in SEVIYELER:
            md.append(f"| {SEVIYE_ADLARI[g]} | "
                      + " | ".join(str(sum(k["gercek"] == g and k[anahtar] == t for k in kayit)) for t in SEVIYELER) + " |")
    md += ["", "Yanlışlar (yeni model):", "", "| Fotoğraf | Bölme | Gerçek | Tahmin | Eski yöntem (kalan %) |", "|---|---|---|---|---|"]
    md += [f"| {k['foto']} | {k['bolme']} | {k['gercek']} | {k['yeni']} | {k['eski']} ({k['kalan']}) |"
           for k in kayit if k["yeni"] != k["gercek"]]
    TABLO.parent.mkdir(exist_ok=True)
    TABLO.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Tablo: {TABLO.relative_to(KOK)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--olc", action="store_true", help="eğitmeden yalnızca mevcut modeli test tepsilerinde ölç")
    p.add_argument("--tur", type=int, default=30)
    p.add_argument("--cihaz", default=None, help="0 (GPU) ya da cpu; boşsa Ultralytics seçer")
    a = p.parse_args()
    satirlar = etiketleri_oku()
    if not a.olc:
        egit(a.tur, a.cihaz, kirpimlari_hazirla(satirlar))
    olc(satirlar)


if __name__ == "__main__":
    main()
