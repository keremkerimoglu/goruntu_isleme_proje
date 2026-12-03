"""Değerlendirme: her adım kendi metriğiyle, sentetik tepsilerin doğru değerlerine göre.

Metrikler
  * Tepsi tespiti   : başarı oranı (ortalama köşe hatası < tepsi köşegeninin %2'si),
                      ortalama köşe hatası (piksel)
  * Segmentasyon    : IoU (şablon koordinatında, sentetik yemek maskesine göre)
  * Yemek tanıma    : doğruluk, karışıklık matrisi
  * Kalan oran      : ortalama mutlak hata (yüzde puanı)

Deneyler (yalnızca sınıflandırmayı etkiler; tespit ve segmentasyon bir kez yapılır)
  * Menü kısıtı     : tüm ayın yemekleri vs yalnızca günün menüsü
  * Bölme ipucu     : bölme kategorisi kullanılmadan / kullanılarak
  * Öznitelik katkısı: yalnızca renk, yalnızca doku, ikisi birlikte

Kullanım:
    python -m src.simulate --tarih 2026-12-10 --adet 100
    python -m src.evaluate data/sentetik/2026-12-10
Sonuçlar ciktilar/degerlendirme/ altına (rapor.md, sonuclar.json, karisiklik_*.png) yazılır.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src import menu as menu_mod
from src.classify import ana_bolmeleri_ayir, izinli_siniflar
from src.features import GRUPLAR, oznitelik_vektoru
from src.pipeline import analiz_et, siniflandirici_hazirla
from src.tray_template import KOK, bolmeleri_yukle, sablonu_yukle

DENEYLER = [
    # (ad, menü kısıtı, bölme ipucu, öznitelik grubu)
    ("Tam sistem (menü + bölme, renk+doku)", True, True, "renk+doku"),
    ("Menü kısıtı yok (tüm ay)", False, True, "renk+doku"),
    ("Menü kısıtı yok, bölme ipucu yok", False, False, "renk+doku"),
    ("Menü var, bölme ipucu yok", True, False, "renk+doku"),
    ("Yalnızca renk", True, True, "renk"),
    ("Yalnızca doku", True, True, "doku"),
    ("Tüm ay, yalnızca renk", False, False, "renk"),
    ("Tüm ay, yalnızca doku", False, False, "doku"),
]


def kose_hatasi(tahmin, gercek):
    """Köşe hatası: tahmin edilen her köşenin karşılık gelen gerçek köşeye uzaklığı.

    Köşe sırası yön seçimine bağlı olduğundan, sıranın 4 dairesel kaydırması
    denenir; en küçük ortalama hata kullanılır (yanlış yön ayrıca raporlanır).
    """
    t, g = np.float32(tahmin), np.float32(gercek)
    hatalar = [np.linalg.norm(np.roll(t, -k, axis=0) - g, axis=1).mean() for k in range(4)]
    k = int(np.argmin(hatalar))
    return float(hatalar[k]), k == 0


def iou(a, b):
    a, b = a > 0, b > 0
    birlesim = (a | b).sum()
    return None if birlesim == 0 else float((a & b).sum() / birlesim)


def karisiklik_matrisi(gercek, tahmin, siniflar):
    idx = {s: i for i, s in enumerate(siniflar)}
    M = np.zeros((len(siniflar), len(siniflar) + 1), int)   # son sütun: tahmin yok
    for g, t in zip(gercek, tahmin):
        M[idx[g], idx[t] if t in idx else len(siniflar)] += 1
    return M


def karisiklik_ciz(M, siniflar, adlar, yol, baslik):
    """Karışıklık matrisini PNG olarak çizer (matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etiketler = [adlar.get(s, s) for s in siniflar]
    fig, ax = plt.subplots(figsize=(1.1 * len(siniflar) + 3, 0.9 * len(siniflar) + 2.5))
    ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(M.shape[1]), etiketler + ["(yok)"], rotation=35, ha="right")
    ax.set_yticks(range(M.shape[0]), etiketler)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center",
                        color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(baslik)
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def degerlendir(klasor, cikti=None, sinir=None, k=5, ilerleme=True):
    klasor = Path(klasor)
    cikti = Path(cikti or KOK / "ciktilar" / "degerlendirme")
    cikti.mkdir(parents=True, exist_ok=True)
    db = menu_mod.baglan()
    adlar = menu_mod.sinif_adlari(db)
    ay = menu_mod.ay_menusu(db)
    ay_siniflari = menu_mod.tum_siniflar(db)
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()

    # Her öznitelik grubu için ayrı sınıflandırıcı (referans kümesi aynı görseller)
    knnler = {}
    for grup in GRUPLAR:
        knnler[grup], ref = siniflandirici_hazirla(ay_siniflari, grup=grup, k=k)
    kaynaklar, acik_renkli = ref.kaynak, ref.acik_renkliler()

    dosyalar = sorted(p for p in klasor.glob("*.jpg"))[:sinir]
    kayitlar = []
    baslangic = time.time()
    for n, yol in enumerate(dosyalar, 1):
        gercek = json.loads(yol.with_suffix(".json").read_text(encoding="utf-8"))
        gercek_maske = cv2.imread(str(yol.with_name(yol.stem + "_maske.png")), cv2.IMREAD_GRAYSCALE)
        gunun = menu_mod.gunun_menusu(db, gercek["tarih"])
        goruntu = cv2.imread(str(yol))

        t = time.time()
        try:
            r = analiz_et(goruntu, gunun, knnler["renk+doku"], bilgi=bilgi, sablon=sablon,
                          ay_menusu=ay, acik_renkli_siniflar=acik_renkli)
        except ValueError as e:      # tepsi bulunamadı
            kayitlar.append({"dosya": yol.name, "hata": str(e)})
            continue
        sure = time.time() - t
        kh, yon_dogru = kose_hatasi(r["tespit"]["koseler_orijinal"], gercek["koseler"])
        kosegen = np.linalg.norm(np.float32(gercek["koseler"][0]) - np.float32(gercek["koseler"][2]))

        kayit = {"dosya": yol.name, "sure": sure, "kose_hatasi": kh, "yon_dogru": yon_dogru,
                 "tespit_basarili": bool(kh < 0.02 * kosegen and yon_dogru), "bolmeler": {}}
        wb = r["ara"]["on_beyaz_dengesi"]
        for bolme, tahmin in r["bolmeler"].items():
            g = gercek["bolmeler"][bolme]
            maske = r["ara"]["maskeler"][bolme]
            b = {"gercek_sinif": g["sinif"], "gercek_kalan": g["kalan_yuzde"],
                 "tahmin_kalan": tahmin["kalan_yuzde"], "tahmin_sinif": tahmin["sinif"]}
            # IoU: bölmenin tamamında, şablon koordinatında
            b["iou"] = iou(maske, gercek_maske & _bolme_maskesi(bilgi, bolme))
            # Deneyler: aynı segmentasyon üzerinde farklı sınıflandırma ayarları
            b["deneyler"] = {}
            if g["sinif"] is not None and (maske > 0).sum() >= 200:
                for ad, menu_k, ipucu, grup in DENEYLER:
                    v = oznitelik_vektoru(wb, maske, grup)
                    izinli = izinli_siniflar(bolme, gunun if menu_k else ay, ipucu)
                    b["deneyler"][ad] = {"tahmin": knnler[grup].predict([v], izinli)[0],
                                         "oylar": knnler[grup].oylar(v, izinli), "izinli": sorted(izinli or [])}
            kayit["bolmeler"][bolme] = b
        # Ana bölme ayrıştırması deneylerde de uygulanır
        for ad, *_ in DENEYLER:
            t_ = {bl: v["deneyler"][ad]["tahmin"] for bl, v in kayit["bolmeler"].items() if ad in v["deneyler"]}
            o_ = {bl: v["deneyler"][ad]["oylar"] for bl, v in kayit["bolmeler"].items() if ad in v["deneyler"]}
            i_ = {bl: v["deneyler"][ad]["izinli"] for bl, v in kayit["bolmeler"].items() if ad in v["deneyler"]}
            ana_bolmeleri_ayir(t_, o_, i_)
            for bl, s in t_.items():
                kayit["bolmeler"][bl]["deneyler"][ad]["tahmin"] = s
        kayitlar.append(kayit)
        if ilerleme:
            gecen = time.time() - baslangic
            print(f"\r{n}/{len(dosyalar)}  ({gecen:.0f} sn, kalan ~{gecen / n * (len(dosyalar) - n):.0f} sn)",
                  end="", flush=True)
    if ilerleme:
        print()

    ozet = ozetle(kayitlar, adlar, cikti)
    ozet["referans_kaynaklari"] = kaynaklar
    (cikti / "sonuclar.json").write_text(json.dumps({"ozet": ozet, "kayitlar": kayitlar}, ensure_ascii=False,
                                                    indent=1, default=str), encoding="utf-8")
    (cikti / "rapor.md").write_text(rapor_md(ozet, adlar), encoding="utf-8")
    return ozet


_BOLME_CACHE = {}


def _bolme_maskesi(bilgi, bolme):
    if bolme not in _BOLME_CACHE:
        from src.tray_template import bolme_maskeleri
        _BOLME_CACHE.update(bolme_maskeleri(bilgi))
    return _BOLME_CACHE[bolme]


def ozetle(kayitlar, adlar, cikti):
    gecerli = [k for k in kayitlar if "hata" not in k]
    ozet = {"goruntu_sayisi": len(kayitlar), "tepsi_bulunamayan": len(kayitlar) - len(gecerli)}
    if not gecerli:
        return ozet
    ozet["tespit_basari_orani"] = float(np.mean([k["tespit_basarili"] for k in gecerli]))
    ozet["ortalama_kose_hatasi_px"] = float(np.mean([k["kose_hatasi"] for k in gecerli]))
    ozet["medyan_kose_hatasi_px"] = float(np.median([k["kose_hatasi"] for k in gecerli]))
    ozet["ortalama_sure_sn"] = float(np.mean([k["sure"] for k in gecerli]))

    bolmeler = [(k, b, v) for k in gecerli for b, v in k["bolmeler"].items()]
    ious = [v["iou"] for _, _, v in bolmeler if v["iou"] is not None]
    ozet["ortalama_iou"] = float(np.mean(ious)) if ious else None
    ozet["iou_bolme"] = {b: float(np.mean([v["iou"] for _, bb, v in bolmeler if bb == b and v["iou"] is not None] or [np.nan]))
                         for b in sorted({b for _, b, _ in bolmeler})}
    hatalar = [abs(v["tahmin_kalan"] - v["gercek_kalan"]) for _, _, v in bolmeler]
    ozet["kalan_mae"] = float(np.mean(hatalar))
    ozet["kalan_mae_bolme"] = {b: float(np.mean([abs(v["tahmin_kalan"] - v["gercek_kalan"])
                                                 for _, bb, v in bolmeler if bb == b]))
                               for b in sorted({b for _, b, _ in bolmeler})}
    # Yemek bazında kalan oran hatası (beyaz yemekler gibi zor durumları gösterir)
    yemek_hata = {}
    for _, _, v in bolmeler:
        if v["gercek_sinif"]:
            yemek_hata.setdefault(v["gercek_sinif"], []).append(abs(v["tahmin_kalan"] - v["gercek_kalan"]))
    ozet["kalan_mae_yemek"] = {s: float(np.mean(h)) for s, h in yemek_hata.items()}

    # Tanıma: tam sistem tahmini (hat çıktısı) — boş bölmeler hariç
    tanima = [(v["gercek_sinif"], v["tahmin_sinif"]) for _, _, v in bolmeler
              if v["gercek_sinif"] and v["deneyler"]]
    ozet["tanima_ornek_sayisi"] = len(tanima)
    ozet["deneyler"] = {}
    for ad, *_ in DENEYLER:
        ciftler = [(v["gercek_sinif"], v["deneyler"][ad]["tahmin"]) for _, _, v in bolmeler
                   if ad in v["deneyler"]]
        if not ciftler:
            continue
        dogru = np.mean([g == t for g, t in ciftler])
        ozet["deneyler"][ad] = float(dogru)
        siniflar = sorted({g for g, _ in ciftler} | {t for _, t in ciftler if t})
        M = karisiklik_matrisi([g for g, _ in ciftler], [t for _, t in ciftler], siniflar)
        dosya_adi = "karisiklik_" + "".join(c if c.isalnum() else "_" for c in ad.lower())[:40] + ".png"
        karisiklik_ciz(M, siniflar, adlar, cikti / dosya_adi, f"{ad}\ndoğruluk %{100 * dogru:.1f}")
        if ad == DENEYLER[0][0]:
            ozet["karisiklik_matrisi"] = {"siniflar": siniflar, "matris": M.tolist()}
    return ozet


def rapor_md(ozet, adlar):
    s = ["# Değerlendirme sonuçları", ""]
    s.append(f"Görüntü sayısı: {ozet['goruntu_sayisi']} (tepsi bulunamayan: {ozet['tepsi_bulunamayan']})")
    if "tespit_basari_orani" not in ozet:
        return "\n".join(s)
    prosedurel = sorted(s_ for s_, k in ozet.get("referans_kaynaklari", {}).items() if k == "prosedurel")
    if prosedurel:
        s += ["", "> **Uyarı:** Şu sınıflar için referans görsel yoktu, prosedürel test dokusu kullanıldı. "
                  "Bu sınıfların tanıma sonuçları gerçek performansı göstermez: " + ", ".join(prosedurel)]
    s += ["", "## Adım bazında metrikler", "", "| Adım | Metrik | Değer |", "|---|---|---|",
          f"| Tepsi tespiti | Başarı oranı (köşe hatası < köşegenin %2'si) | %{100 * ozet['tespit_basari_orani']:.1f} |",
          f"| Tepsi tespiti | Ortalama / medyan köşe hatası | {ozet['ortalama_kose_hatasi_px']:.1f} / "
          f"{ozet['medyan_kose_hatasi_px']:.1f} px |",
          f"| Yemek segmentasyonu | Ortalama IoU | {ozet['ortalama_iou']:.3f} |",
          f"| Yemek tanıma | Doğruluk (tam sistem) | %{100 * ozet['deneyler'].get(DENEYLER[0][0], 0):.1f} |",
          f"| Kalan oran | Ortalama mutlak hata | {ozet['kalan_mae']:.1f} puan |",
          f"| Süre | Görüntü başına | {ozet['ortalama_sure_sn']:.1f} sn |", ""]
    s += ["## Bölme bazında", "", "| Bölme | IoU | Kalan oran MAE |", "|---|---|---|"]
    for b in ozet["iou_bolme"]:
        s.append(f"| {b} | {ozet['iou_bolme'][b]:.3f} | {ozet['kalan_mae_bolme'][b]:.1f} |")
    s += ["", "## Yemek bazında kalan oran hatası", "", "| Yemek | MAE (puan) |", "|---|---|"]
    for y, h in sorted(ozet["kalan_mae_yemek"].items(), key=lambda t: -t[1]):
        s.append(f"| {adlar.get(y, y)} | {h:.1f} |")
    s += ["", "## Deneyler (yemek tanıma doğruluğu)", "", "| Deney | Doğruluk |", "|---|---|"]
    for ad, d in ozet["deneyler"].items():
        s.append(f"| {ad} | %{100 * d:.1f} |")
    s.append("")
    return "\n".join(s)


def main(argv=None):
    p = argparse.ArgumentParser(description="Sentetik tepsilerle değerlendirme")
    p.add_argument("klasor", help="simulate.py çıktı klasörü")
    p.add_argument("--cikti", default=None)
    p.add_argument("--sinir", type=int, default=None, help="en fazla bu kadar görüntü")
    p.add_argument("--k", type=int, default=5)
    a = p.parse_args(argv)
    ozet = degerlendir(a.klasor, a.cikti, a.sinir, a.k)
    print(rapor_md(ozet, menu_mod.sinif_adlari(menu_mod.baglan())))


if __name__ == "__main__":
    main()
