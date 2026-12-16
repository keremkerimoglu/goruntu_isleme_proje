"""Değerlendirme: her adım kendi metriğiyle, sentetik tepsilerin doğru değerlerine göre.

Metrikler
  * Tepsi tespiti   : başarı oranı (ortalama köşe hatası < tepsi köşegeninin %2'si),
                      ortalama köşe hatası (piksel)
  * Segmentasyon    : IoU (şablon koordinatında, sentetik yemek maskesine göre)
  * Yemek tanıma    : doğruluk, karışıklık matrisi
  * Kalan oran      : regresyon metrikleri — MAE, RMSE, R², ortalama sapma (yüzde puanı)
                      ve tahmin-gerçek saçılım grafiği (kalan_sacilim.png)

Deneyler (yalnızca sınıflandırmayı etkiler; tespit ve segmentasyon bir kez yapılır)
  * Menü kısıtı     : tüm ayın yemekleri vs yalnızca günün menüsü
  * Bölme ipucu     : bölme kategorisi kullanılmadan / kullanılarak
  * Öznitelik katkısı: yalnızca renk, yalnızca doku, ikisi birlikte

Kullanım:
    python -m src.simulate --tarih 2026-12-10 --adet 100
    python -m src.evaluate data/sentetik/2026-12-10
Sonuçlar ciktilar/degerlendirme/ altına (rapor.md, sonuclar.json, karisiklik_*.png,
kalan_sacilim.png) yazılır.

Kalan oran bir sayı (yüzde) tahmini olduğu için regresyon metrikleriyle ölçülür
(y: gerçek, ŷ: tahmin, ȳ: gerçeklerin ortalaması, n: bölme sayısı):
    MAE  = Σ|y − ŷ| / n                 ortalama mutlak hata
    RMSE = √(Σ(y − ŷ)² / n)             büyük hataları daha çok cezalandırır
    R²   = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²    1: kusursuz, 0: hep ortalamayı söylemek kadar iyi
    sapma = Σ(ŷ − y) / n                 + ise sistem artığı fazla, − ise az tahmin ediyor
Yemek tanıma sınıflandırma olduğu için orada R²/RMSE anlamlı değildir; doğruluk,
kesinlik, duyarlılık ve F1 kullanılır (bkz. tools/egitim_raporu.py).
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
from src.pipeline import BOS_BOLME_PIKSEL, analiz_et, siniflandirici_hazirla
from src.tray_template import KOK, bolmeleri_yukle, sablonu_yukle
from src.yolo import menuyle_karsilastir, model_yukle, yemek_kirpimi

DENEYLER = [
    # (ad, menü kısıtı, bölme ipucu, öznitelik grubu, yöntem)
    # menü kısıtı None: hiçbir kısıt yok (YOLO'nun eğitildiği tüm sınıflar)
    ("k-NN: tam sistem (menü + bölme, renk+doku)", True, True, "renk+doku", "knn"),
    ("k-NN: menü kısıtı yok (tüm ay)", False, True, "renk+doku", "knn"),
    ("k-NN: menü kısıtı yok, bölme ipucu yok", False, False, "renk+doku", "knn"),
    ("k-NN: menü var, bölme ipucu yok", True, False, "renk+doku", "knn"),
    ("k-NN: yalnızca renk", True, True, "renk", "knn"),
    ("k-NN: yalnızca doku", True, True, "doku", "knn"),
    ("k-NN: tüm ay, yalnızca renk", False, False, "renk", "knn"),
    ("k-NN: tüm ay, yalnızca doku", False, False, "doku", "knn"),
    ("YOLO: menü + bölme", True, True, None, "yolo"),
    ("YOLO: menü kısıtı yok (tüm ay)", False, True, None, "yolo"),
    ("YOLO: ham tahmin (hiç kısıt yok)", None, None, None, "yolo"),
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


def regresyon_metrikleri(gercek, tahmin):
    """Kalan oran tahmini için MAE, RMSE, R², ortalama sapma ve Pearson r (NumPy)."""
    y = np.asarray(gercek, dtype=float)
    t = np.asarray(tahmin, dtype=float)
    if len(y) == 0:
        return None
    hata = t - y
    ss_res = float(np.sum(hata ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r = float(np.corrcoef(y, t)[0, 1]) if len(y) > 1 and y.std() > 0 and t.std() > 0 else None
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(hata))),
        "rmse": float(np.sqrt(np.mean(hata ** 2))),
        "r2": (1 - ss_res / ss_tot) if ss_tot > 0 else None,
        "sapma": float(np.mean(hata)),
        "pearson_r": r,
    }


def regresyon_sklearn_ile_ayni(gercek, tahmin, metrik):
    """Kendi R²/RMSE/MAE hesabımızı scikit-learn ile karşılaştırır (kurulu değilse None)."""
    try:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    except ImportError:
        return None
    if metrik is None or metrik["r2"] is None:
        return None
    return bool(np.isclose(mean_absolute_error(gercek, tahmin), metrik["mae"])
                and np.isclose(np.sqrt(mean_squared_error(gercek, tahmin)), metrik["rmse"])
                and np.isclose(r2_score(gercek, tahmin), metrik["r2"]))


def kalan_sacilim_ciz(gercek, tahmin, gruplar, yol, metrik):
    """Tahmin-gerçek saçılım grafiği (bölmeye göre renkli, y = x çizgisiyle) ve hata histogramı."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y, t = np.asarray(gercek, float), np.asarray(tahmin, float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
    for grup in sorted(set(gruplar)):
        secim = np.array([g == grup for g in gruplar])
        a1.scatter(y[secim], t[secim], s=16, alpha=0.6, label=grup)
    a1.plot([0, 100], [0, 100], color="black", lw=1, ls="--", label="kusursuz tahmin (y = x)")
    a1.set(xlim=(-2, 102), ylim=(-2, 102), xlabel="Gerçek kalan oran (%)", ylabel="Tahmin edilen kalan oran (%)")
    r2 = "—" if metrik["r2"] is None else f"{metrik['r2']:.3f}"
    a1.set_title(f"Tahmin – gerçek (n = {metrik['n']})\nR² = {r2} · RMSE = {metrik['rmse']:.1f} · "
                 f"MAE = {metrik['mae']:.1f} puan")
    a1.legend(fontsize=8, loc="upper left")
    a1.grid(alpha=0.3)
    a2.hist(t - y, bins=30, color="#4c72b0", alpha=0.8)
    a2.axvline(0, color="black", lw=1, ls="--")
    a2.set(xlabel="Hata: tahmin − gerçek (yüzde puanı)", ylabel="Bölme sayısı",
           title=f"Hata dağılımı (ortalama sapma {metrik['sapma']:+.1f} puan)")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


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
    yolo = model_yukle()
    deneyler = [d for d in DENEYLER if d[4] == "knn" or yolo is not None]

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
                          ay_menusu=ay, acik_renkli_siniflar=acik_renkli, yolo=yolo)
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
            if g["sinif"] is not None and (maske > 0).sum() >= BOS_BOLME_PIKSEL:
                kirpim = yemek_kirpimi(wb, maske) if yolo is not None else None
                olasilik = yolo.olasiliklar(kirpim) if kirpim is not None else None
                for ad, menu_k, ipucu, grup, yontem in deneyler:
                    izinli = None if menu_k is None else izinli_siniflar(bolme, gunun if menu_k else ay, ipucu)
                    if yontem == "knn":
                        v = oznitelik_vektoru(wb, maske, grup)
                        b["deneyler"][ad] = {"tahmin": knnler[grup].predict([v], izinli)[0],
                                             "oylar": knnler[grup].oylar(v, izinli), "izinli": sorted(izinli or [])}
                    elif olasilik is not None:
                        m = menuyle_karsilastir(olasilik, izinli)
                        b["deneyler"][ad] = {"tahmin": m["sinif"], "oylar": m["adaylar"] or {m["sinif"]: 1.0},
                                             "izinli": sorted(izinli or []), "menu_durumu": m["menu_durumu"]}
            kayit["bolmeler"][bolme] = b
        # Ana bölme ayrıştırması deneylerde de uygulanır
        for ad, *_ in deneyler:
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
    ozet["hat_yontemi"] = "YOLO" if yolo is not None else "k-NN"
    if yolo is not None:
        ozet["yolo_model"] = {"siniflar": yolo.siniflar, **{k_: v for k_, v in yolo.bilgi.items() if k_ != "veri"}}
        durumlar = [v["deneyler"]["YOLO: menü + bölme"].get("menu_durumu")
                    for k_ in kayitlar if "hata" not in k_ for v in k_["bolmeler"].values()
                    if "YOLO: menü + bölme" in v["deneyler"]]
        ozet["yolo_menude_yok_orani"] = float(np.mean([d == "menude_yok" for d in durumlar])) if durumlar else None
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

    # Kalan oran regresyon metrikleri (R², RMSE, MAE, sapma) ve saçılım grafiği.
    # "Yemekli bölmeler": içine yemek konmuş bölmeler. Boş bölmeler (gerçek ve tahmin
    # ikisi de 0) R²'yi yapay olarak yükseltebileceği için ayrıca raporlanır.
    gercek = [v["gercek_kalan"] for _, _, v in bolmeler]
    tahmin = [v["tahmin_kalan"] for _, _, v in bolmeler]
    yemekli = [(v["gercek_kalan"], v["tahmin_kalan"], b) for _, b, v in bolmeler if v["gercek_sinif"]]
    ozet["kalan_regresyon"] = {
        "tum_bolmeler": regresyon_metrikleri(gercek, tahmin),
        "yemekli_bolmeler": regresyon_metrikleri([g for g, _, _ in yemekli], [t for _, t, _ in yemekli]),
    }
    ozet["kalan_regresyon_bolme"] = {
        b: regresyon_metrikleri([g for g, _, bb in yemekli if bb == b], [t for _, t, bb in yemekli if bb == b])
        for b in sorted({b for _, _, b in yemekli})}
    ozet["kalan_sklearn_ile_ayni"] = regresyon_sklearn_ile_ayni(
        [g for g, _, _ in yemekli], [t for _, t, _ in yemekli], ozet["kalan_regresyon"]["yemekli_bolmeler"])
    if yemekli:
        kalan_sacilim_ciz([g for g, _, _ in yemekli], [t for _, t, _ in yemekli], [b for _, _, b in yemekli],
                          cikti / "kalan_sacilim.png", ozet["kalan_regresyon"]["yemekli_bolmeler"])

    # Tanıma: tam sistem tahmini (hat çıktısı) — boş bölmeler hariç
    tanima = [(v["gercek_sinif"], v["tahmin_sinif"]) for _, _, v in bolmeler
              if v["gercek_sinif"] and v["deneyler"]]
    ozet["tanima_ornek_sayisi"] = len(tanima)
    ozet["hat_dogrulugu"] = float(np.mean([g == t for g, t in tanima])) if tanima else None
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
        ozet.setdefault("karisiklik_matrisleri", {})[ad] = {"siniflar": siniflar, "matris": M.tolist()}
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
          f"| Yemek tanıma | Doğruluk (hat çıktısı, {ozet.get('hat_yontemi', 'k-NN')}) | "
          f"%{100 * (ozet.get('hat_dogrulugu') or 0):.1f} |",
          f"| Kalan oran | Ortalama mutlak hata | {ozet['kalan_mae']:.1f} puan |",
          f"| Süre | Görüntü başına | {ozet['ortalama_sure_sn']:.1f} sn |", ""]
    reg = ozet.get("kalan_regresyon", {})
    if reg:
        def sayi(m, k, fmt):
            return "—" if not m or m.get(k) is None else format(m[k], fmt)
        s += ["## Kalan oran tahmini (regresyon)", "",
              "| Kapsam | n | MAE (puan) | RMSE (puan) | R² | Ortalama sapma (puan) | Pearson r |",
              "|---|---|---|---|---|---|---|"]
        for ad, anahtar in [("Yemekli bölmeler", "yemekli_bolmeler"), ("Tüm bölmeler (boşlar dahil)", "tum_bolmeler")]:
            m = reg.get(anahtar)
            s.append(f"| {ad} | {sayi(m, 'n', 'd')} | {sayi(m, 'mae', '.1f')} | {sayi(m, 'rmse', '.1f')} | "
                     f"{sayi(m, 'r2', '.3f')} | {sayi(m, 'sapma', '+.1f')} | {sayi(m, 'pearson_r', '.3f')} |")
        for b, m in ozet.get("kalan_regresyon_bolme", {}).items():
            s.append(f"| Bölme: {b} | {sayi(m, 'n', 'd')} | {sayi(m, 'mae', '.1f')} | {sayi(m, 'rmse', '.1f')} | "
                     f"{sayi(m, 'r2', '.3f')} | {sayi(m, 'sapma', '+.1f')} | {sayi(m, 'pearson_r', '.3f')} |")
        s += ["", "Saçılım grafiği: `kalan_sacilim.png` (noktalar y = x çizgisine ne kadar yakınsa tahmin o kadar iyi).",
              "R², RMSE ve MAE NumPy ile hesaplandı" + (
                  "; scikit-learn sonucu ile **aynı** çıktı." if ozet.get("kalan_sklearn_ile_ayni") else
                  "; scikit-learn sonucu ile **farklı** çıktı (kontrol edin)." if ozet.get("kalan_sklearn_ile_ayni") is False
                  else "."), ""]
    s += ["## Bölme bazında", "", "| Bölme | IoU | Kalan oran MAE |", "|---|---|---|"]
    for b in ozet["iou_bolme"]:
        s.append(f"| {b} | {ozet['iou_bolme'][b]:.3f} | {ozet['kalan_mae_bolme'][b]:.1f} |")
    s += ["", "## Yemek bazında kalan oran hatası", "", "| Yemek | MAE (puan) |", "|---|---|"]
    for y, h in sorted(ozet["kalan_mae_yemek"].items(), key=lambda t: -t[1]):
        s.append(f"| {adlar.get(y, y)} | {h:.1f} |")
    s += ["", "## Deneyler (yemek tanıma doğruluğu)", "", "| Deney | Doğruluk |", "|---|---|"]
    for ad, d in ozet["deneyler"].items():
        s.append(f"| {ad} | %{100 * d:.1f} |")
    if ozet.get("yolo_menude_yok_orani") is not None:
        s += ["", f"YOLO'nun ham tahmininin günün menüsünde olmadığı (menüden düzeltilen) bölmeler: "
                  f"%{100 * ozet['yolo_menude_yok_orani']:.1f}"]
    elif ozet.get("hat_yontemi") == "k-NN":
        s += ["", "YOLO modeli bulunamadı (models/yemek_yolo_cls.onnx); yalnızca k-NN deneyleri çalıştı."]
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
