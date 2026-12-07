"""YOLO sınıflandırma modelini yemek referans görselleriyle eğitir ve ONNX'e aktarır.

Veri seti (data/yolo_veri/, repoya girmez) iki kaynaktan kurulur:
  1. data/referans/<sinif>/*.jpg  — referans görseller (test/ alt klasörü KULLANILMAZ;
     o görseller yalnızca son değerlendirme içindir).
  2. Sentetik bölme kırpımları — aynı referans görsellerin dokusu boş tepsi
     şablonundaki bir bölmeye düzensiz bir artık şeklinde yerleştirilir ve
     çalışma anındaki gibi kırpılır (src.yolo.yemek_kirpimi). Böylece model,
     tepside göreceği "çelik zemin üstünde yemek kalıntısı" görüntülerini de görür.
Her sınıfın görsellerinin %85'i eğitim, %15'i doğrulama (val) için ayrılır.

Kurulum (yalnızca eğitim yapacak bilgisayarda; PyTorch indirir):
    pip install -r requirements-yolo.txt

Kullanım:
    python tools/yolo_egit.py                       # tüm sınıflar, 40 tur
    python tools/yolo_egit.py --tarih 2026-12-10    # yalnızca o günün yemekleri
    python tools/yolo_egit.py --tur 60 --sentetik 60

Çıktı: models/yemek_yolo_cls.onnx ve models/yemek_yolo_cls.json (sınıflar, görüntü
boyutu, doğrulama doğruluğu). Uygulama ve değerlendirme bu dosyayı otomatik kullanır.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.simulate import (REFERANS_KLASORU, artik_maskesi, porsiyon_maskesi,  # noqa: E402
                          referans_gorselleri)
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MODEL_YOLU, yemek_kirpimi  # noqa: E402

VERI = KOK / "data" / "yolo_veri"


def siniflari_bul(tarih=None, en_az=8):
    """Eğitilecek sınıflar: referans klasöründe en az `en_az` görseli olanlar
    (tarih verilirse yalnızca o günün tepsideki yemekleri)."""
    if tarih:
        db = menu_mod.baglan()
        adaylar = [m["sinif"] for m in menu_mod.gunun_menusu(db, tarih) if m["kategori"] != "icecek"]
    else:
        adaylar = sorted(p.name for p in REFERANS_KLASORU.iterdir() if p.is_dir()) if REFERANS_KLASORU.exists() else []
    sayilar = {s: len(referans_gorselleri(s)) for s in adaylar}
    secilen = [s for s, n in sayilar.items() if n >= en_az]
    return secilen, sayilar


def sentetik_kirpim(doku_yolu, sablon, bolmeler, rng):
    """Referans dokusunu rastgele bir bölmeye artık olarak yerleştirip kırpar."""
    ad = list(bolmeler)[rng.integers(len(bolmeler))]
    bolme = bolmeler[ad]
    porsiyon = porsiyon_maskesi(bolme, rng.uniform(0.6, 0.9), rng)
    artik = artik_maskesi(porsiyon, rng.uniform(0.1, 0.9), rng)
    if (artik > 0).sum() < 500:
        return None
    x, y, w, h = cv2.boundingRect(bolme)
    g = cv2.imread(str(doku_yolu))
    if g is None:
        return None
    olcek = max(h / g.shape[0], w / g.shape[1]) * rng.uniform(1.0, 1.5)
    g = cv2.resize(g, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_LINEAR)
    y0, x0 = rng.integers(0, g.shape[0] - h + 1), rng.integers(0, g.shape[1] - w + 1)
    tam = np.zeros_like(sablon, dtype=np.float32)
    tam[y:y + h, x:x + w] = g[y0:y0 + h, x0:x0 + w]
    alfa = cv2.GaussianBlur(artik, (0, 0), 1.5).astype(np.float32)[:, :, None] / 255
    duz = sablon.astype(np.float32) * (1 - alfa) + tam * alfa
    # Işık ve renk sıcaklığı farkı
    duz *= rng.uniform(0.8, 1.15)
    duz[:, :, 0] *= rng.uniform(0.92, 1.08)
    duz[:, :, 2] *= rng.uniform(0.92, 1.08)
    duz = np.clip(duz, 0, 255).astype(np.uint8)
    return yemek_kirpimi(duz, artik)


def veri_setini_kur(siniflar, sentetik, rng, val_orani=0.15):
    if VERI.exists():
        shutil.rmtree(VERI)
    sablon = sablonu_yukle(renkli=True)
    bolmeler = bolme_maskeleri(bolmeleri_yukle(), sadece_analiz=True)
    ozet = {}
    for sinif in siniflar:
        yollar = referans_gorselleri(sinif)
        sira = rng.permutation(len(yollar))
        n_val = max(1, round(val_orani * len(yollar)))
        bolum = {"val": [yollar[i] for i in sira[:n_val]], "train": [yollar[i] for i in sira[n_val:]]}
        ozet[sinif] = {"train": 0, "val": 0}
        for ayrim, liste in bolum.items():
            hedef = VERI / ayrim / sinif
            hedef.mkdir(parents=True, exist_ok=True)
            for yol in liste:                                   # 1) referans görseller
                g = cv2.imread(str(yol))
                if g is None:
                    continue
                if max(g.shape[:2]) > 640:
                    o = 640 / max(g.shape[:2])
                    g = cv2.resize(g, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(hedef / f"ref_{yol.stem}.jpg"), g)
                ozet[sinif][ayrim] += 1
            adet = sentetik if ayrim == "train" else max(1, round(sentetik * val_orani))
            for i in range(adet):                               # 2) sentetik bölme kırpımları
                k = sentetik_kirpim(liste[rng.integers(len(liste))], sablon, bolmeler, rng)
                if k is not None:
                    cv2.imwrite(str(hedef / f"sen_{i:03d}.jpg"), k)
                    ozet[sinif][ayrim] += 1
    return ozet


def cihaz():
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def main():
    p = argparse.ArgumentParser(description="YOLO yemek sınıflandırma eğitimi")
    p.add_argument("--tarih", default=None, help="yalnızca bu günün yemekleri (YYYY-AA-GG)")
    p.add_argument("--model", default="yolo11n-cls.pt", help="başlangıç ağırlıkları (ultralytics)")
    p.add_argument("--tur", type=int, default=40, help="epoch sayısı")
    p.add_argument("--boyut", type=int, default=224)
    p.add_argument("--sentetik", type=int, default=40, help="sınıf başına sentetik bölme kırpımı")
    p.add_argument("--en-az", type=int, default=8, help="sınıf başına gereken en az referans görsel")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil: pip install -r requirements-yolo.txt")

    siniflar, sayilar = siniflari_bul(a.tarih, a.en_az)
    eksik = sorted(s for s, n in sayilar.items() if n < a.en_az)
    if eksik:
        print("Yeterli referans görseli olmayan sınıflar (atlandı):",
              ", ".join(f"{s} ({sayilar[s]})" for s in eksik))
    if len(siniflar) < 2:
        sys.exit("En az 2 sınıf için referans görsel gerekiyor (data/referans/<sinif>/).")

    rng = np.random.default_rng(a.tohum)
    print(f"Veri seti kuruluyor: {len(siniflar)} sınıf -> {VERI}")
    ozet = veri_setini_kur(siniflar, a.sentetik, rng)
    for s, o in ozet.items():
        print(f"  {s:<22} eğitim {o['train']:>4}  doğrulama {o['val']:>4}")

    model = YOLO(a.model)
    model.train(data=str(VERI), epochs=a.tur, imgsz=a.boyut, batch=32, device=cihaz(), seed=a.tohum,
                project=str(KOK / "runs" / "yolo"), name="yemek", exist_ok=True, patience=15, verbose=False)
    en_iyi = Path(model.trainer.best)
    egitilmis = YOLO(str(en_iyi))
    metrik = egitilmis.val(data=str(VERI), imgsz=a.boyut, split="val", verbose=False)
    onnx = Path(egitilmis.export(format="onnx", imgsz=a.boyut))

    MODEL_YOLU.parent.mkdir(exist_ok=True)
    shutil.copy(onnx, MODEL_YOLU)
    adlar = egitilmis.names
    bilgi = {
        "siniflar": [adlar[i] for i in sorted(adlar)],
        "imgsz": a.boyut,
        "baslangic_modeli": a.model,
        "egitim_tarihi": datetime.now().isoformat(timespec="minutes"),
        "tur": a.tur,
        "dogrulama_top1": round(float(metrik.top1), 4),
        "veri": ozet,
    }
    MODEL_YOLU.with_suffix(".json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDoğrulama doğruluğu (top-1): %{100 * bilgi['dogrulama_top1']:.1f}")
    print(f"Model: {MODEL_YOLU.relative_to(KOK)} (+ .json)")


if __name__ == "__main__":
    main()
