"""Bir günün bütün tepsi fotoğraflarını analiz edip "hangi yemek ne kadar sevildi" raporunu üretir.

Uygulamadaki "Günlük analiz > Toplu analiz" düğmesinin komut satırı karşılığı: aynı ayarlar
(YOLO ana yöntem, menü kısıtı kapalı, doluluk modeli + alan ile kalan). Sonuçlar veritabanına
yazılmaz; rapor dosyalarına yazılır.

Fotoğraflar: data/gercek/<tarih>/*.jpg (yemek sonrası, çöpe dökülmeden önce çekilmiş tepsiler).
Not: data/gercek/etiketler.csv'de "egitim" ayrımındaki tepsiler doluluk modelinin eğitiminde
kullanıldı; günlük rapor bütün tepsileri içerir (bağımsız ölçüm için tools/kalan_degerlendir.py).

Çıktılar: ciktilar/gun_analizi.md, ciktilar/gun_analizi.png, ciktilar/gun_analizi.json

Kullanım:
    python tools/gun_analizi.py                       # data/gercek altındaki her gün
    python tools/gun_analizi.py --tarih 2026-12-14
    python tools/gun_analizi.py --tarih 2026-12-14 --servis 3000
    python tools/gun_analizi.py --onceki     # fotoğrafları yeniden işlemeden, kayıtlı tepsi sonuçlarından
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.analiz import gunluk_analiz  # noqa: E402
from src.doluluk import model_yukle as doluluk_modeli_yukle  # noqa: E402
from src.pipeline import analiz_et, siniflandirici_hazirla  # noqa: E402
from src.tray_template import KOK, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import model_yukle  # noqa: E402

GERCEK = KOK / "data" / "gercek"
MD = KOK / "ciktilar" / "gun_analizi.md"
PNG = KOK / "ciktilar" / "gun_analizi.png"
BEGENI_RENK = {"Sevildi": "#2a9d8f", "Orta": "#e9c46a", "Sevilmedi": "#e76f51"}


def veritabani():
    db = menu_mod.baglan()
    if not menu_mod.menulu_tarihler(db):
        for csv_yolu in sorted((KOK / "data" / "menu").glob("*.csv")):
            menu_mod.csv_yukle(db, csv_yolu)
    return db


def gunu_analiz_et(tarih, db, knn, ref, yolo, doluluk, bilgi, sablon, servis=None):
    gunun = menu_mod.gunun_menusu(db, tarih)
    fotolar = sorted(p for p in (GERCEK / tarih).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    tepsiler, ayrinti = [], []
    for yol in fotolar:
        t0 = time.time()
        goruntu = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
        try:
            r = analiz_et(goruntu, gunun, knn, menu_kisiti=False, bolme_ipucu=False, ay_menusu=None,
                          bilgi=bilgi, sablon=sablon, acik_renkli_siniflar=ref.acik_renkliler(),
                          yolo=yolo, doluluk_modeli=doluluk)
        except ValueError as e:
            print(f"  {yol.name}: tepsi bulunamadı ({e})")
            continue
        tepsi = {b: {"sinif": s["sinif"], "kalan_yuzde": s["kalan_yuzde"]} for b, s in r["bolmeler"].items()}
        tepsiler.append(tepsi)
        ayrinti.append({"foto": yol.name, "bolmeler": {
            b: {"sinif": s["sinif"], "doluluk": s.get("doluluk"), "kalan_yuzde": s["kalan_yuzde"],
                "kalan_yontemi": s.get("kalan_yontemi")} for b, s in r["bolmeler"].items()}})
        print(f"  {yol.name} ({time.time() - t0:.1f} sn): " + ", ".join(
            f"{b}={s['sinif'] or 'boş'}/{s['kalan_yuzde']:.0f}" for b, s in r["bolmeler"].items()))
    a = gunluk_analiz(tepsiler, gunun, servis, adlar=menu_mod.sinif_adlari(db))
    a["menu"] = [m["ad"] for m in gunun]
    return a, ayrinti


def ciz(gunler, yol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eksenler = plt.subplots(len(gunler), 1, figsize=(8, 2.1 + 0.42 * sum(
        len(a["begeni_siralamasi"]) for a in gunler.values())), squeeze=False)
    for ax, (tarih, a) in zip(eksenler[:, 0], gunler.items()):
        ys = a["begeni_siralamasi"][::-1]
        adlar = [y["ad"] + ("" if y["menude"] else " *") for y in ys]
        ax.barh(adlar, [y["yenen_yuzde"] for y in ys], color=[BEGENI_RENK[y["begeni"]] for y in ys])
        for i, y in enumerate(ys):
            ax.text(min(y["yenen_yuzde"] + 1, 88), i, f"%{y['yenen_yuzde']:.0f} · {y['begeni']}", va="center",
                    fontsize=8)
        ax.axvline(90, color="#555", lw=0.8, ls="--")
        ax.axvline(70, color="#999", lw=0.8, ls=":")
        ax.set_xlim(0, 100)
        ax.set_title(f"{tarih} · {a['n_tepsi']} tepsi · israf %{a['toplam'].get('israf_orani_yuzde', 0):.0f}",
                     fontsize=10, loc="left")
        ax.set_xlabel("Yenen oran (%)  — kesikli: %90 sevildi, noktalı: %70 orta eşiği", fontsize=8)
        ax.tick_params(labelsize=8)
    fig.text(0.01, 0.003, "* menüde yok: yalnızca görüldüğü tepsilerden", fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def kayitli_tepsilerden(ayrinti, tarih, db, servis=None):
    """gun_analizi.json'daki tepsi sonuçlarından günlük analizi yeniden hesaplar (fotoğraf işlemeden)."""
    gunun = menu_mod.gunun_menusu(db, tarih)
    tepsiler = [{b: {"sinif": s["sinif"], "kalan_yuzde": s["kalan_yuzde"]} for b, s in t["bolmeler"].items()}
                for t in ayrinti]
    a = gunluk_analiz(tepsiler, gunun, servis, adlar=menu_mod.sinif_adlari(db))
    a["menu"] = [m["ad"] for m in gunun]
    return a


def rapor(gunler):
    md = ["# Günlük analiz: hangi yemek ne kadar sevildi?", "",
          "Her gün için o günün tepsi fotoğrafları (yemek sonrası) analiz edildi: YOLO yemeği tanır, doluluk "
          "modeli ve alan oranı kalan miktarı ölçer. Yenen oran = 100 − ortalama kalan. Beğeni eşikleri: "
          "yenen ≥ %90 sevildi, %70–90 orta, < %70 sevilmedi (PNAE artık yöntemi kabul eşiği). "
          "Menüdeki yemek bir tepside görülmediyse o tepside bitirilmiş sayılır.", "",
          "![Beğeni grafikleri](gun_analizi.png)", ""]
    for tarih, a in gunler.items():
        md += [f"## {tarih} ({a['n_tepsi']} tepsi)", "", f"Menü: {', '.join(a['menu'])}", "", a["ozet"], "",
               "| Yemek | Yenen % | Beğeni | Hiç dokunulmamış tepsi % | Görüldüğü tepsi | Çöpe giden porsiyon |",
               "|---|---|---|---|---|---|"]
        for y in a["begeni_siralamasi"]:
            porsiyon = f"{y['cope_giden_porsiyon']:.1f}" if y["menude"] else "— (menüde yok)"
            md.append(f"| {y['ad']} | %{y['yenen_yuzde']:.0f} | {y['begeni']} | %{y['dokunulmamis_orani']:.0f} | "
                      f"{y['gorulen_tepsi']} | {porsiyon} |")
        if a.get("nadir_tanimalar"):
            md += ["", "Tek tük tanımalar (sıralamaya alınmadı; çoğu bardak, paket gibi nesnelerde modelin "
                       "yanılması): " + ", ".join(f"{v['ad']} ({v['gorulen_tepsi']})" for v in a["nadir_tanimalar"])]
        md.append("")
    return "\n".join(md)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tarih", action="append", help="YYYY-AA-GG (birden çok verilebilir); yoksa her gün")
    p.add_argument("--servis", type=int, help="servis (kişi) sayısı; yoksa tepsi sayısı")
    p.add_argument("--onceki", action="store_true",
                   help="fotoğrafları yeniden işleme; ciktilar/gun_analizi.json'daki tepsi sonuçlarını kullan")
    a = p.parse_args()
    tarihler = a.tarih or sorted(d.name for d in GERCEK.iterdir() if d.is_dir())
    db = veritabani()
    if a.onceki:
        ayrintilar = json.loads(MD.with_suffix(".json").read_text(encoding="utf-8"))["tepsiler"]
        gunler = {t: kayitli_tepsilerden(ayrintilar[t], t, db, a.servis) for t in tarihler if t in ayrintilar}
        ciz(gunler, PNG)
        MD.write_text(rapor(gunler), encoding="utf-8")
        MD.with_suffix(".json").write_text(json.dumps({"gunler": gunler, "tepsiler": ayrintilar}, ensure_ascii=False,
                                                      indent=1), encoding="utf-8")
        for t, g in gunler.items():
            print(f"{t}: {g['ozet']}")
        print(f"\nYazıldı: {MD.relative_to(KOK)}, {PNG.relative_to(KOK)}")
        return
    yolo, doluluk = model_yukle(), doluluk_modeli_yukle()
    if yolo is None:
        print("Uyarı: YOLO modeli yok; tanıma k-NN ile yapılacak.")
    if doluluk is None:
        print("Uyarı: doluluk modeli yok; kalan yalnızca alandan hesaplanacak.")
    print("k-NN referansları hazırlanıyor (karşılaştırma için)...")
    knn, ref = siniflandirici_hazirla(menu_mod.tum_siniflar(db))
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    gunler, ayrintilar = {}, {}
    for tarih in tarihler:
        print(f"\n{tarih}")
        gunler[tarih], ayrintilar[tarih] = gunu_analiz_et(tarih, db, knn, ref, yolo, doluluk, bilgi, sablon,
                                                          a.servis)
        print(" ", gunler[tarih]["ozet"])
    MD.parent.mkdir(parents=True, exist_ok=True)
    ciz(gunler, PNG)
    MD.write_text(rapor(gunler), encoding="utf-8")
    MD.with_suffix(".json").write_text(json.dumps({"gunler": gunler, "tepsiler": ayrintilar}, ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
    print(f"\nYazıldı: {MD.relative_to(KOK)}, {PNG.relative_to(KOK)}")


if __name__ == "__main__":
    main()
