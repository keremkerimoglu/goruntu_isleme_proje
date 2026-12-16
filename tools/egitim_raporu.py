"""YOLO eğitiminin süresini ve sınıflandırma metriklerini rapor olarak yazar.

Eğitilmiş model (runs/yolo/yemek/weights/best.pt; ince ayarda last.pt) doğrulama görsellerinin
(data/yolo_veri/val/<sinif>/) her biri için çalıştırılır ve şunlar hesaplanır:
  * Doğruluk (accuracy), top-5 doğruluk
  * Her sınıf için kesinlik (precision), duyarlılık (recall), F1 ve destek (support)
  * Makro ve ağırlıklı ortalamalar, karışıklık matrisi, en çok karıştırılan sınıf çiftleri
  * Aynı metrikler ayrı ayrı: internet görselleri (ref_*) ve sentetik tepsi kesitleri (sen_*)
Metrikler NumPy ile bu dosyada hesaplanır; scikit-learn kuruluysa sonuçlar onunla
karşılaştırılarak doğrulanır.

Süre bilgisi Ultralytics'in results.csv dosyasındaki "time" sütunundan ve (varsa)
yolo_egit.py'nin yazdığı egitim_bilgisi.json dosyasından alınır.

Çıktılar (ciktilar/egitim_raporu/):
  rapor.md                okunabilir özet
  rapor.json              tüm sayılar
  sinif_metrikleri.csv    sınıf başına kesinlik, duyarlılık, F1, destek
  karisiklik_matrisi.csv  satır = gerçek sınıf, sütun = tahmin
  egitim_egrileri.csv     tur başına süre, kayıp ve doğruluk (Ultralytics results.csv)
  results.png, confusion_matrix_normalized.png   Ultralytics grafikleri (kopya)
Önceki eğitimlerin raporları silinmez: tools/yolo_egit.py yeni eğitim başlarken onları
ciktilar/eski/ altına kopyalar.

Kullanım:
    python tools/egitim_raporu.py                 # son eğitim (runs/yolo/yemek)
    python tools/egitim_raporu.py --cihaz cpu
    python tools/egitim_raporu.py --agirlik son   # son tur ağırlıkları (ince ayarda varsayılan)
yolo_egit.py eğitim bitince bunu kendisi çağırır.

Metrik tanımları (TP: doğru pozitif, FP: yanlış pozitif, FN: yanlış negatif):
    kesinlik   = TP / (TP + FP)   "bu sınıf dediklerinin ne kadarı doğru"
    duyarlılık = TP / (TP + FN)   "bu sınıfın örneklerinin ne kadarını buldu"
    F1         = 2 * kesinlik * duyarlılık / (kesinlik + duyarlılık)
"""
import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.tray_template import KOK  # noqa: E402

CALISMA = KOK / "runs" / "yolo" / "yemek"
VAL = KOK / "data" / "yolo_veri" / "val"
CIKTI = KOK / "ciktilar" / "egitim_raporu"
UZANTILAR = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------------------------------
# Metrikler (NumPy)
# --------------------------------------------------------------------------
def karisiklik_matrisi(gercek, tahmin, n):
    """n x n matris; [i, j] = gerçek sınıfı i olup j tahmin edilen örnek sayısı."""
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (np.asarray(gercek), np.asarray(tahmin)), 1)
    return m


def sinif_metrikleri(m):
    """Karışıklık matrisinden sınıf başına kesinlik, duyarlılık, F1 ve destek."""
    tp = np.diag(m).astype(float)
    tahmin_toplam = m.sum(axis=0).astype(float)   # TP + FP (sütun toplamı)
    gercek_toplam = m.sum(axis=1).astype(float)   # TP + FN (satır toplamı)
    with np.errstate(divide="ignore", invalid="ignore"):
        kesinlik = np.where(tahmin_toplam > 0, tp / tahmin_toplam, 0.0)
        duyarlilik = np.where(gercek_toplam > 0, tp / gercek_toplam, 0.0)
        f1 = np.where(kesinlik + duyarlilik > 0, 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik), 0.0)
    return kesinlik, duyarlilik, f1, gercek_toplam.astype(int)


def ozet_metrikler(m, top5_dogru=None):
    kesinlik, duyarlilik, f1, destek = sinif_metrikleri(m)
    var = destek > 0                     # doğrulamada örneği olan sınıflar
    agirlik = destek / max(1, destek.sum())
    sonuc = {
        "ornek_sayisi": int(m.sum()),
        "dogruluk": float(np.trace(m) / max(1, m.sum())),
        "makro_kesinlik": float(kesinlik[var].mean()) if var.any() else 0.0,
        "makro_duyarlilik": float(duyarlilik[var].mean()) if var.any() else 0.0,
        "makro_f1": float(f1[var].mean()) if var.any() else 0.0,
        "agirlikli_kesinlik": float((kesinlik * agirlik).sum()),
        "agirlikli_duyarlilik": float((duyarlilik * agirlik).sum()),
        "agirlikli_f1": float((f1 * agirlik).sum()),
    }
    if top5_dogru is not None and len(top5_dogru):
        sonuc["top5_dogruluk"] = float(np.mean(top5_dogru))
    return sonuc


def en_cok_karisanlar(m, adlar, k=10):
    """Köşegen dışındaki en büyük k hücre: (gerçek, tahmin, sayı, gerçek sınıfın yüzdesi)."""
    kopya = m.copy()
    np.fill_diagonal(kopya, 0)
    sira = np.argsort(kopya, axis=None)[::-1][:k]
    sonuc = []
    for s in sira:
        i, j = np.unravel_index(s, kopya.shape)
        if kopya[i, j] == 0:
            break
        sonuc.append({"gercek": adlar[i], "tahmin": adlar[j], "sayi": int(kopya[i, j]),
                      "oran": float(kopya[i, j] / max(1, m[i].sum()))})
    return sonuc


def sklearn_ile_dogrula(gercek, tahmin, n, kesinlik, duyarlilik, f1):
    """Kendi hesabımızı scikit-learn ile karşılaştırır; kurulu değilse None döner."""
    try:
        from sklearn.metrics import precision_recall_fscore_support
    except ImportError:
        return None
    p, r, f, _ = precision_recall_fscore_support(gercek, tahmin, labels=list(range(n)), zero_division=0)
    return bool(np.allclose(p, kesinlik) and np.allclose(r, duyarlilik) and np.allclose(f, f1))


# --------------------------------------------------------------------------
# Tahmin
# --------------------------------------------------------------------------
def dogrulama_gorselleri(adlar):
    """[(yol, sinif_no, tur)] — tur: 'internet' (ref_*) ya da 'sentetik' (sen_*)."""
    ad_no = {ad: i for i, ad in adlar.items()}
    liste = []
    for klasor in sorted(p for p in VAL.iterdir() if p.is_dir()):
        if klasor.name not in ad_no:
            continue
        for yol in sorted(klasor.iterdir()):
            if yol.suffix.lower() in UZANTILAR:
                tur = "sentetik" if yol.name.startswith("sen_") else "internet"
                liste.append((yol, ad_no[klasor.name], tur))
    return liste


def tahmin_et(model, liste, imgsz, cihaz, yigin=64):
    """Her görsel için (top1, top5 listesi)."""
    top1, top5 = [], []
    for i in range(0, len(liste), yigin):
        yollar = [str(y) for y, _, _ in liste[i:i + yigin]]
        for r in model.predict(yollar, imgsz=imgsz, device=cihaz, verbose=False):
            top1.append(int(r.probs.top1))
            top5.append([int(x) for x in r.probs.top5])
    return np.array(top1), top5


# --------------------------------------------------------------------------
# Süre
# --------------------------------------------------------------------------
def egitim_egrileri(calisma):
    yol = calisma / "results.csv"
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8") as f:
        satirlar = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return satirlar


def sure_bilgisi(egriler, bilgi, agirlik="best.pt"):
    sonuc = {}
    if egriler and "time" in egriler[-1]:
        # Süre sütunu birikimlidir; eğitim yarıda kalıp sürdürüldüyse sıfırdan yeniden başlayabilir.
        # Bu durumda her parçanın son değeri toplanır.
        toplam, onceki = 0.0, 0.0
        for r in egriler:
            t = float(r["time"])
            if t < onceki:
                toplam += onceki
            onceki = t
        toplam += onceki
        sonuc["egitim_suresi_sn"] = round(toplam, 1)
        sonuc["tur_sayisi"] = len(egriler)
        sonuc["tur_basina_ortalama_sn"] = round(toplam / len(egriler), 1)
        # Ultralytics best.pt'yi (top-1 + top-5) / 2'ye göre seçer; aynı ölçüt kullanılır.
        en_iyi = max(egriler, key=lambda r: float(r.get("metrics/accuracy_top1", 0) or 0)
                     + float(r.get("metrics/accuracy_top5", 0) or 0))
        sonuc["en_iyi_tur"] = int(float(en_iyi["epoch"]))
        sonuc["kullanilan_tur"] = len(egriler) if agirlik == "last.pt" else sonuc["en_iyi_tur"]
    if bilgi:
        for k in ("duvar_saati_sn", "bekleme_sn", "net_hesaplama_sn", "not"):
            if k in bilgi:
                sonuc[k] = bilgi[k]
    return sonuc


def sure_yazi(sn):
    sn = int(round(sn))
    return f"{sn // 3600} sa {sn % 3600 // 60} dk {sn % 60} sn" if sn >= 3600 else f"{sn // 60} dk {sn % 60} sn"


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------
def yuzde(x):
    return f"%{100 * x:.1f}"


def rapor_olustur(cihaz=None, calisma=CALISMA, cikti=CIKTI, agirlik="best.pt"):
    from ultralytics import YOLO

    en_iyi = calisma / "weights" / agirlik
    if not en_iyi.exists():
        sys.exit(f"Eğitilmiş model bulunamadı: {en_iyi}")
    if not VAL.exists():
        sys.exit(f"Doğrulama görselleri bulunamadı: {VAL} (önce tools/yolo_egit.py)")
    bilgi_yolu = calisma / "egitim_bilgisi.json"
    bilgi = json.loads(bilgi_yolu.read_text(encoding="utf-8")) if bilgi_yolu.exists() else {}

    model = YOLO(str(en_iyi))
    adlar = model.names
    n = len(adlar)
    sira_adlar = [adlar[i] for i in range(n)]
    imgsz = int(bilgi.get("ayarlar", {}).get("boyut", 224))
    if cihaz is None:
        try:
            import torch
            cihaz = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            cihaz = "cpu"

    liste = dogrulama_gorselleri(adlar)
    print(f"Doğrulama: {len(liste)} görsel, {n} sınıf. Tahminler yapılıyor...")
    tahmin, top5 = tahmin_et(model, liste, imgsz, cihaz)
    gercek = np.array([s for _, s, _ in liste])
    turler = np.array([t for _, _, t in liste])
    top5_dogru = np.array([g in t5 for g, t5 in zip(gercek, top5)])

    m = karisiklik_matrisi(gercek, tahmin, n)
    kesinlik, duyarlilik, f1, destek = sinif_metrikleri(m)
    genel = ozet_metrikler(m, top5_dogru)
    turlere_gore = {}
    for tur in ("internet", "sentetik"):
        secim = turler == tur
        if secim.any():
            turlere_gore[tur] = ozet_metrikler(karisiklik_matrisi(gercek[secim], tahmin[secim], n),
                                               top5_dogru[secim])
    sklearn_ayni = sklearn_ile_dogrula(gercek, tahmin, n, kesinlik, duyarlilik, f1)
    karisanlar = en_cok_karisanlar(m, sira_adlar)
    egriler = egitim_egrileri(calisma)
    sure = sure_bilgisi(egriler, bilgi, agirlik)
    sure["sabir"] = calisma_ayari(calisma, "patience")

    rapor = {
        "olusturma": datetime.now().isoformat(timespec="minutes"),
        "model": str(en_iyi.relative_to(KOK)),
        "sinif_sayisi": n,
        "egitim": {k: bilgi[k] for k in ("cihaz", "gpu", "torch", "ultralytics", "ayarlar", "veri_ozeti") if k in bilgi},
        "sure": sure,
        "genel": genel,
        "gorsel_turune_gore": turlere_gore,
        "sklearn_ile_ayni": sklearn_ayni,
        "en_cok_karisanlar": karisanlar,
        "siniflar": [{"sinif": sira_adlar[i], "kesinlik": float(kesinlik[i]), "duyarlilik": float(duyarlilik[i]),
                      "f1": float(f1[i]), "destek": int(destek[i])} for i in range(n)],
    }

    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "rapor.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(cikti / "sinif_metrikleri.csv", "w", encoding="utf-8", newline="") as f:
        y = csv.writer(f)
        y.writerow(["sinif", "kesinlik", "duyarlilik", "f1", "destek"])
        for s in sorted(rapor["siniflar"], key=lambda r: r["f1"]):
            y.writerow([s["sinif"], f"{s['kesinlik']:.4f}", f"{s['duyarlilik']:.4f}", f"{s['f1']:.4f}", s["destek"]])
    with open(cikti / "karisiklik_matrisi.csv", "w", encoding="utf-8", newline="") as f:
        y = csv.writer(f)
        y.writerow(["gercek \\ tahmin"] + sira_adlar)
        for i, satir in enumerate(m):
            y.writerow([sira_adlar[i]] + [int(v) for v in satir])
    if egriler:
        with open(cikti / "egitim_egrileri.csv", "w", encoding="utf-8", newline="") as f:
            y = csv.DictWriter(f, fieldnames=list(egriler[0].keys()))
            y.writeheader()
            y.writerows(egriler)
    for ad in ("results.png", "confusion_matrix_normalized.png"):
        if (calisma / ad).exists():
            shutil.copy(calisma / ad, cikti / ad)
    (cikti / "rapor.md").write_text(markdown(rapor), encoding="utf-8")

    print(f"Doğruluk {yuzde(genel['dogruluk'])} | makro F1 {yuzde(genel['makro_f1'])} | "
          f"top-5 {yuzde(genel.get('top5_dogruluk', 0))}")
    print(f"Rapor: {(cikti / 'rapor.md').relative_to(KOK)}")
    return rapor


def markdown(r):
    g, sure, e = r["genel"], r["sure"], r["egitim"]
    ayar = e.get("ayarlar", {})
    satir = [f"# YOLO yemek sınıflandırma — eğitim raporu", "",
             f"Oluşturma: {r['olusturma']} · Model: `{r['model']}` · Sınıf sayısı: {r['sinif_sayisi']}", ""]

    satir += ["## Eğitim süresi ve ayarları", "", "| | |", "| --- | --- |"]
    if "egitim_suresi_sn" in sure:
        satir.append(f"| Eğitim süresi (Ultralytics) | {sure_yazi(sure['egitim_suresi_sn'])} |")
    if "duvar_saati_sn" in sure:
        satir.append(f"| Toplam geçen süre | {sure_yazi(sure['duvar_saati_sn'])} |")
    if "bekleme_sn" in sure:
        satir.append(f"| Isı sınırı için bekleme | {sure_yazi(sure['bekleme_sn'])} |")
    if "net_hesaplama_sn" in sure:
        satir.append(f"| Net hesaplama süresi (bekleme hariç) | {sure_yazi(sure['net_hesaplama_sn'])} |")
    if "tur_sayisi" in sure:
        satir.append(f"| Tamamlanan tur (epoch) | {sure['tur_sayisi']} (planlanan {ayar.get('tur', '?')}, "
                     f"erken durdurma sabrı {sure.get('sabir') or '?'}) |")
        satir.append(f"| Tur başına ortalama | {sure['tur_basina_ortalama_sn']} sn |")
        satir.append(f"| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | {sure['en_iyi_tur']} |")
        if sure.get("kullanilan_tur") != sure["en_iyi_tur"]:
            satir.append(f"| Kullanılan ağırlık | son tur ({sure['kullanilan_tur']}): ince ayarda doğrulama seti "
                         f"gerçek tepsi içermediği için en iyi tura göre seçilmez |")
    if e.get("gpu") or e.get("cihaz"):
        satir.append(f"| Cihaz | {e.get('gpu') or e.get('cihaz')} |")
    if ayar:
        satir.append(f"| Başlangıç modeli | {ayar.get('model')} (önceden eğitilmiş, transfer öğrenme) |")
        satir.append(f"| Görüntü boyutu / batch | {ayar.get('boyut')} px / {ayar.get('batch')} |")
        satir.append(f"| Donanım sınırı | yük %{ayar.get('yuk')}, tur arası mola {ayar.get('mola')} sn |")
    if e.get("torch"):
        satir.append(f"| Sürümler | PyTorch {e['torch']}, Ultralytics {e.get('ultralytics')} |")
    satir.append("")

    satir += ["## Genel sonuçlar (doğrulama seti)", "",
              "| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |", "| --- | --- | --- | --- |"]
    tg = r["gorsel_turune_gore"]
    for anahtar, ad in [("ornek_sayisi", "Örnek sayısı"), ("dogruluk", "Doğruluk (accuracy)"),
                        ("top5_dogruluk", "Top-5 doğruluk"), ("makro_kesinlik", "Makro kesinlik (precision)"),
                        ("makro_duyarlilik", "Makro duyarlılık (recall)"), ("makro_f1", "Makro F1"),
                        ("agirlikli_f1", "Ağırlıklı F1")]:
        def hucre(d):
            if anahtar not in d:
                return "-"
            return str(d[anahtar]) if anahtar == "ornek_sayisi" else yuzde(d[anahtar])
        satir.append(f"| {ad} | {hucre(g)} | {hucre(tg.get('internet', {}))} | {hucre(tg.get('sentetik', {}))} |")
    satir.append("")
    if r["sklearn_ile_ayni"] is not None:
        satir.append("Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile "
                     + ("**aynı** çıktı." if r["sklearn_ile_ayni"] else "**farklı** çıktı (kontrol edin)."))
        satir.append("")
    satir += ["Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden "
              "oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca "
              "değerlendirilir.", ""]

    siniflar = sorted(r["siniflar"], key=lambda s: s["f1"])
    for baslik, liste in [("En düşük F1'e sahip 10 sınıf", siniflar[:10]),
                          ("En yüksek F1'e sahip 10 sınıf", siniflar[::-1][:10])]:
        satir += [f"## {baslik}", "", "| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |", "| --- | --- | --- | --- | --- |"]
        satir += [f"| {s['sinif']} | {yuzde(s['kesinlik'])} | {yuzde(s['duyarlilik'])} | {yuzde(s['f1'])} | "
                  f"{s['destek']} |" for s in liste]
        satir.append("")

    if r["en_cok_karisanlar"]:
        satir += ["## En çok karıştırılan sınıflar", "", "| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |",
                  "| --- | --- | --- | --- |"]
        satir += [f"| {k['gercek']} | {k['tahmin']} | {k['sayi']} | {yuzde(k['oran'])} |" for k in r["en_cok_karisanlar"]]
        satir.append("")

    satir += ["## Dosyalar", "",
              "- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri",
              "- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)",
              "- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk",
              "- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)", ""]
    return "\n".join(satir)


def calisma_ayari(calisma, anahtar):
    """Ultralytics'in args.yaml dosyasından tek bir ayar (yoksa None)."""
    yol = Path(calisma) / "args.yaml"
    if not yol.exists():
        return None
    for satir in yol.read_text(encoding="utf-8").splitlines():
        k, _, v = satir.partition(":")
        if k.strip() == anahtar:
            return v.strip()
    return None


def varsayilan_agirlik(calisma=CALISMA):
    """İnce ayar eğitiminde son tur (last.pt), diğerlerinde en iyi tur (best.pt); bkz. yolo_egit.agirlik_secimi."""
    yol = Path(calisma) / "egitim_ayarlari.json"
    if yol.exists() and json.loads(yol.read_text(encoding="utf-8")).get("ince_ayar"):
        return "last.pt"
    return "best.pt"


def main():
    p = argparse.ArgumentParser(description="YOLO eğitim raporu (süre ve metrikler)")
    p.add_argument("--cihaz", default=None, help="cpu ya da 0 (varsayılan: varsa ekran kartı)")
    p.add_argument("--agirlik", choices=["en-iyi", "son"], default=None,
                   help="en-iyi: best.pt, son: last.pt (varsayılan: ince ayarda son, diğerlerinde en-iyi)")
    a = p.parse_args()
    cihaz = 0 if a.cihaz == "0" else a.cihaz
    agirlik = {"en-iyi": "best.pt", "son": "last.pt"}.get(a.agirlik) or varsayilan_agirlik()
    rapor_olustur(cihaz, agirlik=agirlik)


if __name__ == "__main__":
    main()
