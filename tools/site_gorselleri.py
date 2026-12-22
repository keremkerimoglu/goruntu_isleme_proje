"""Sitedeki hazır görselleri kendi tepsi fotoğraflarımızdan üretir (src/static/hat ve src/static/ornek).

    hat/     Yöntem sayfasındaki altı adım: HAT_FOTOGRAFI'nın gerçek ara sonuçları
    ornek/   Yemek tanıma sayfasındaki örnekler: tepsilerden kesilmiş bölmeler; dosya adı yemeğin sınıf adıdır

Model ya da hat değişirse yeniden çalıştırın (proje kök klasöründen):
    python tools/site_gorselleri.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK))
from src import menu as menu_mod  # noqa: E402
from src.arayuz.parcalar import seviye  # noqa: E402
from src.arayuz.sahne_verisi import isi_haritasi  # noqa: E402
from src.doluluk import model_yukle as doluluk_modeli_yukle  # noqa: E402
from src.pipeline import analiz_et  # noqa: E402
from src.servis import _KNNYok  # noqa: E402
from src.tray_template import bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import bolme_kirpimi, model_yukle  # noqa: E402

STATIK = KOK / "src" / "static"
HAT_FOTOGRAFI = "gercek/2026-12-10/2026-12-10_006.jpg"
ORNEKLER = [                                              # (data/ altındaki fotoğraf, bölme, yemeğin sınıfı)
    ("dolu/2026-12-14_dolu_006.jpg", "ana_yemek_1", "snitzel"),
    ("dolu/2026-12-08_dolu_001.jpg", "ana_yemek_2", "kuru_fasulye"),
    ("gercek/2026-12-10/2026-12-10_006.jpg", "corba", "mercimek_corbasi"),
    ("dolu/2026-12-14_dolu_006.jpg", "ana_yemek_2", "pirinc_pilavi"),
    ("gercek/2026-12-10/2026-12-10_006.jpg", "ana_yemek_2", "zeytinyagli_fasulye"),
    ("gercek/2026-12-14/2026-12-14_017.jpg", "ana_yemek_1", "patates_puresi"),
]
SEVIYE_RENGI = {"dolu": (43, 64, 181), "kismen": (18, 154, 207), "bitmis": (47, 112, 86)}      # BGR


def yaz(yol, bgr, en, kalite=84):
    o = en / bgr.shape[1]
    yol.parent.mkdir(parents=True, exist_ok=True)
    kucuk = cv2.resize(bgr, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else bgr
    yol.write_bytes(cv2.imencode(".jpg", kucuk, [cv2.IMWRITE_JPEG_QUALITY, kalite])[1].tobytes())
    print(f"{yol.relative_to(KOK).as_posix()}: {kucuk.shape[1]}x{kucuk.shape[0]}, {yol.stat().st_size / 1024:.0f} KB")


def kose_resmi(foto, koseler):
    """Fotoğraf 3:2 çerçevede ortalanır; tepsinin dışı koyulaşır, köşeler işaretlenir."""
    h, w = foto.shape[:2]
    H, W = max(h, int(w / 1.5)), max(w, int(h * 1.5))
    zemin = np.full((H, W, 3), (33, 26, 15), np.uint8)
    y0, x0 = (H - h) // 2, (W - w) // 2
    zemin[y0:y0 + h, x0:x0 + w] = foto
    n = np.int32(np.float32(koseler) + (x0, y0))
    maske = cv2.fillPoly(np.zeros((H, W), np.uint8), [n], 255)
    koyu = cv2.addWeighted(zemin, 0.4, np.zeros_like(zemin), 0, 0)
    zemin[maske == 0] = koyu[maske == 0]
    cv2.polylines(zemin, [n], True, (255, 162, 126), W // 170, cv2.LINE_AA)
    for p in n:
        cv2.circle(zemin, [int(v) for v in p], W // 60, (196, 73, 33), -1, cv2.LINE_AA)
        cv2.circle(zemin, [int(v) for v in p], W // 95, (255, 255, 255), -1, cv2.LINE_AA)
    return zemin


def maske_resmi(duz, maskeler):
    """Yemek alanları renkli kalır, gerisi solar."""
    m = np.zeros(duz.shape[:2], np.uint8)
    for v in maskeler.values():
        m |= (v > 0).astype(np.uint8) * 255
    gri = cv2.cvtColor(cv2.cvtColor(duz, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    sonuc = cv2.addWeighted(gri, 0.45, np.zeros_like(gri), 0, 8)
    sonuc[m > 0] = duz[m > 0]
    konturlar, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(sonuc, konturlar, -1, (255, 255, 255), 4, cv2.LINE_AA)
    return sonuc


def sonuc_resmi(duz, bolmeler, bilgi):
    """Her bölme, kalan yemek kadar durum rengiyle dolar."""
    renk = duz.copy()
    for ad, s in bolmeler.items():
        if not s["sinif"]:
            continue
        x0, y0, x1, y1 = bilgi["bolmeler"][ad]["kutu"]
        r, kalan = bilgi["bolmeler"][ad]["yaricap"], s["kalan_yuzde"] / 100
        kutu = np.zeros(duz.shape[:2], np.uint8)
        cv2.rectangle(kutu, (x0 + r, y0), (x1 - r, y1), 255, -1)
        cv2.rectangle(kutu, (x0, y0 + r), (x1, y1 - r), 255, -1)
        for c in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(kutu, c, r, 255, -1)
        cerceve = cv2.morphologyEx(kutu, cv2.MORPH_GRADIENT, np.ones((13, 13), np.uint8))
        kutu[:int(y1 - (y1 - y0) * kalan)] = 0
        renk[(kutu | cerceve) > 0] = SEVIYE_RENGI[s.get("doluluk") or seviye(s["kalan_yuzde"])]
    return cv2.addWeighted(renk, 0.72, duz, 0.28, 0)


def main():
    db = menu_mod.baglan()
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    yolo, doluluk = model_yukle(), doluluk_modeli_yukle()
    onceki = {}

    def analiz(yol):
        if yol not in onceki:
            foto = cv2.imdecode(np.fromfile(str(KOK / "data" / yol), np.uint8), cv2.IMREAD_COLOR)
            onceki[yol] = foto, analiz_et(foto, menu_mod.gunun_menusu(db, "2026-12-14"), _KNNYok(), menu_kisiti=False,
                                          bolme_ipucu=False, bilgi=bilgi, sablon=sablon, yolo=yolo, doluluk_modeli=doluluk)
        return onceki[yol]

    foto, r = analiz(HAT_FOTOGRAFI)
    ara = r["ara"]
    kirpimlar = [cv2.resize(bolme_kirpimi(ara["on_beyaz_dengesi"], bilgi, b), (596, 396), interpolation=cv2.INTER_AREA)
                 for b in ("corba", "tatli_yogurt", "ana_yemek_1", "ana_yemek_2")]
    kirpimlar = [cv2.copyMakeBorder(g, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(240, 237, 233)) for g in kirpimlar]
    for dosya, g in {"1_kose": kose_resmi(foto, r["tespit"]["koseler_orijinal"]), "2_duz": ara["duzeltilmis"],
                     "3_isi": isi_haritasi(ara["uzaklik"]), "4_maske": maske_resmi(ara["duzeltilmis"], ara["maskeler"]),
                     "5_kirpim": np.vstack([np.hstack(kirpimlar[:2]), np.hstack(kirpimlar[2:])]),
                     "6_sonuc": sonuc_resmi(ara["duzeltilmis"], r["bolmeler"], bilgi)}.items():
        yaz(STATIK / "hat" / f"{dosya}.jpg", g, 720)

    for yol, bolme, sinif in ORNEKLER:
        _, r = analiz(yol)
        bulunan = r["bolmeler"][bolme]["sinif"]
        if bulunan != sinif:
            print(f"  uyarı: {yol} {bolme} bölmesinde {sinif} beklenirken {bulunan} bulundu")
        yaz(STATIK / "ornek" / f"{sinif}.jpg", bolme_kirpimi(r["ara"]["duzeltilmis"], bilgi, bolme), 480)


if __name__ == "__main__":
    main()
