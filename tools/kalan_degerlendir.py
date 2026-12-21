"""Kalan miktar yöntemlerini etiketli test tepsilerinde karşılaştırır.

Gerçek değer: data/gercek/etiketler.csv "doluluk" sütunu (dolu = hiç yenmemiş, kismen = az yenmiş,
bitmis = bitmiş/boş). Gram cinsinden tartım olmadığı için kalan yüzde seviyelere çevrilerek ölçülür
(yuzdeden_seviye: <%15 bitmiş, >=%85 dolu, arası kısmen) ve ayrıca uç seviyelerde yüzde hatası verilir:
dolu bölmede gerçek kalan %100, bitmiş bölmede %0 kabul edilir.

Yöntemler:
    alan_eski : eski bölütme (yalnızca Otsu eşiği), payda sabit: bölmenin %85'i
    alan_yeni : histerezisli bölütme, payda yemeğin tam porsiyon alanı (tools/tam_porsiyon.py)
    hibrit    : doluluk modeli seviyesi + kısmende alan (src.kalan)
    hibrit_kenar: hibrit + çorba kenar kontrolü (model "dolu" dediği çorbada eğimli duvar görünüyorsa
              "az yenmiş"; uygulamanın kullandığı yöntem). Eşik etiketli çorbaların hepsine bakılarak
              seçildi (yalnızca 19 "dolu" denen çorba bölmesi var): bu satırın test sonucu iyimserdir.
Yemek adı etiketten alınır: ölçülen şey yalnızca miktar, tanıma hatası karışmaz.
Varsayılan olarak yalnızca test ayrımı (tam porsiyon alanları ve doluluk modeli eğitim ayrımından öğrenildi).

Çıktılar: ciktilar/kalan_testi.md, ciktilar/kalan_testi.png

Kullanım:
    python tools/kalan_degerlendir.py
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import doluluk  # noqa: E402
from src.evaluate import karisiklik_matrisi  # noqa: E402
from src.kalan import (corba_kenar_olcumu, corba_mu, corba_seviyesini_duzelt, kalan_tahmini,  # noqa: E402
                       yuzdeden_seviye)
from src.preprocess import on_isle  # noqa: E402
from src.segment import duvar_maskesi, tam_porsiyon_yukle, yemek_segmentasyonu  # noqa: E402
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import bolme_kirpimi  # noqa: E402
from tools.gercek_karsilastir import ETIKETLER, tepsi_hazirla  # noqa: E402

SEVIYELER = ("dolu", "kismen", "bitmis")
YONTEMLER = {
    "alan_eski": "Alan (eski: Otsu, sabit %85 payda)",
    "alan_yeni": "Alan (histerezis + yemek başına tam porsiyon)",
    "hibrit": "Doluluk modeli + alan",
    "hibrit_kenar": "Doluluk modeli + alan + çorba kenar kontrolü (uygulama)",
}
MD = KOK / "ciktilar" / "kalan_testi.md"
PNG = KOK / "ciktilar" / "kalan_testi.png"


def siniflandirma_metrikleri(gercek, tahmin, siniflar=SEVIYELER):
    """Doğruluk, sınıf başına kesinlik/duyarlılık/F1, makro F1 (NumPy, sklearn gerekmez)."""
    g, t = np.asarray(gercek), np.asarray(tahmin)
    sinif = {}
    for s in siniflar:
        tp = int(((g == s) & (t == s)).sum())
        p_ = tp / max(int((t == s).sum()), 1)
        r_ = tp / max(int((g == s).sum()), 1)
        f1 = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
        sinif[s] = {"kesinlik": p_, "duyarlilik": r_, "f1": f1, "destek": int((g == s).sum())}
    return {"dogruluk": float((g == t).mean()) if len(g) else 0.0,
            "makro_f1": float(np.mean([v["f1"] for v in sinif.values()])), "siniflar": sinif}


def satirlari_oku(ayrimlar):
    with open(ETIKETLER, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f)
                if r["ayrim"] in ayrimlar and r.get("doluluk") in SEVIYELER and r["sinif"] != "belirsiz"]


def olc(satirlar, tp, model):
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    duvar = duvar_maskesi(bilgi)
    fotolar = defaultdict(list)
    for r in satirlar:
        fotolar[r["foto"]].append(r)
    kayitlar = []
    for foto, rr in fotolar.items():
        duz, wb, yeni = tepsi_hazirla(KOK / foto, bilgi, sablon)
        if duz is None:
            continue
        _, adim = on_isle(duz, sigma=1.0, beyaz_dengesi=True, kontrast=True, maske=duvar)
        eski = yemek_segmentasyonu(adim["beyaz_dengesi"], bilgi, acik_renkli=list(bolmeler),
                                   histerezis_esik=False)["maskeler"]
        for r in rr:
            b = r["bolme"]
            yemek = None if r["sinif"] in ("bos", "yemek_degil") else r["sinif"].split("+")[0]
            px = (bolmeler[b] > 0).sum()
            a_eski, a_yeni = float((eski[b] > 0).sum() / px), float((yeni[b] > 0).sum() / px)
            seviye = doluluk.doluluk_tahmini(model, bolme_kirpimi(wb, bilgi, b))["seviye"]
            kenar = None
            if seviye == "dolu" and corba_mu(yemek):
                kenar = corba_kenar_olcumu(wb, bolmeler[b], duvar)["kenar_px"]
            seviye_k, _ = corba_seviyesini_duzelt(seviye, yemek, {"kenar_px": kenar})
            kalan = {"alan_eski": min(100.0, 100 * a_eski / 0.85),
                     "alan_yeni": kalan_tahmini(None, a_yeni, yemek, b, tp)["kalan_yuzde"],
                     "hibrit": kalan_tahmini(seviye, a_yeni, yemek, b, tp)["kalan_yuzde"],
                     "hibrit_kenar": kalan_tahmini(seviye_k, a_yeni, yemek, b, tp)}
            yontem = kalan["hibrit_kenar"]["kalan_yontemi"]
            kalan["hibrit_kenar"] = kalan["hibrit_kenar"]["kalan_yuzde"]
            kayitlar.append({"foto": foto, "bolme": b, "yemek": yemek, "gercek": r["doluluk"],
                             "model_seviye": seviye, "seviye_kenar": seviye_k, "corba_kenar_px": kenar,
                             "hibrit_yontem": yontem, "kalan": kalan})
        print(f"{Path(foto).name}: " + ", ".join(
            f"{k['bolme']}={k['gercek'][:5]}/{k['kalan']['hibrit_kenar']:.0f}" for k in kayitlar[-len(rr):]))
    return kayitlar


def ozetle(kayitlar):
    ozet = {}
    g = [k["gercek"] for k in kayitlar]
    for y in YONTEMLER:
        t = [k["model_seviye"] if y == "hibrit" else k["seviye_kenar"] if y == "hibrit_kenar"
             else yuzdeden_seviye(k["kalan"][y]) for k in kayitlar]
        m = siniflandirma_metrikleri(g, t)
        m["karisiklik"] = karisiklik_matrisi(g, t, list(SEVIYELER))[:, :3].tolist()
        for s, hedef in (("dolu", 100.0), ("bitmis", 0.0)):
            v = [abs(k["kalan"][y] - hedef) for k in kayitlar if k["gercek"] == s]
            m[f"mae_{s}"] = float(np.mean(v)) if v else None
        v = [k["kalan"][y] for k in kayitlar if k["gercek"] == "kismen"]
        m["kismen_ortalama"] = float(np.mean(v)) if v else None
        ozet[y] = m
    return ozet


def ciz(ozet, yol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    adlar = ["Hiç yenmemiş", "Az yenmiş", "Bitmiş"]
    fig, eksenler = plt.subplots(1, len(ozet), figsize=(5.0 * len(ozet), 4.8))
    for ax, (y, m) in zip(eksenler, ozet.items()):
        M = np.array(m["karisiklik"])
        ax.imshow(M, cmap="Blues", vmin=0)
        ax.set_xticks(range(3), adlar, rotation=20)
        ax.set_yticks(range(3), adlar)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, M[i, j], ha="center", va="center",
                        color="white" if M[i, j] > M.max() / 2 else "black")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ad_ = YONTEMLER[y].replace(" + çorba", "\n+ çorba").replace(" (eski", "\n(eski").replace(" (hister", "\n(hister")
        ax.set_title(f"{ad_}\ndoğruluk %{100 * m['dogruluk']:.0f} · makro F1 {m['makro_f1']:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def rapor(ozet, kayitlar, tp, ayrim):
    fotolar = len({k["foto"] for k in kayitlar})
    yontem_say = defaultdict(int)
    for k in kayitlar:
        if k["seviye_kenar"] == "kismen":
            yontem_say[k["hibrit_yontem"]] += 1
    md = [f"# Kalan miktar testi ({ayrim} ayrımı: {fotolar} fotoğraf, {len(kayitlar)} bölme)", "",
          "Gerçek değer: elle etiketlenen doluluk seviyesi (hiç yenmemiş / az yenmiş / bitmiş). Yüzde veren "
          "yöntemlerde seviye: <%15 bitmiş, ≥%85 hiç yenmemiş, arası az yenmiş. Yemek adı etiketten alındı.", "",
          "| Yöntem | Doğruluk | Makro F1 | Hiç yenmemişte hata (gerçek %100) | Bitmişte hata (gerçek %0) "
          "| Az yenmişte ortalama tahmin |",
          "|---|---|---|---|---|---|"]
    f = lambda v: "—" if v is None else f"{v:.1f} puan"  # noqa: E731
    for y, m in ozet.items():
        md.append(f"| {YONTEMLER[y]} | %{100 * m['dogruluk']:.1f} | {m['makro_f1']:.3f} | {f(m['mae_dolu'])} | "
                  f"{f(m['mae_bitmis'])} | %{m['kismen_ortalama']:.0f} |")
    md += ["", "## Sınıf başına (kesinlik / duyarlılık / F1)", "",
           "| Yöntem | " + " | ".join(["Hiç yenmemiş", "Az yenmiş", "Bitmiş"]) + " |", "|---|---|---|---|"]
    for y, m in ozet.items():
        md.append(f"| {YONTEMLER[y]} | " + " | ".join(
            f"{v['kesinlik']:.2f} / {v['duyarlilik']:.2f} / {v['f1']:.2f} (n={v['destek']})"
            for v in m["siniflar"].values()) + " |")
    md += ["", "## Tam porsiyon alanları (eğitim tepsilerinden, tools/tam_porsiyon.py)", "",
           "| Yemek | Tam porsiyon / bölme alanı | Dolu örnek |", "|---|---|---|"]
    for y, o in tp.get("yemekler", {}).items():
        md.append(f"| {y} | {o:.2f} | {tp.get('ornek_sayisi', {}).get(y, '')} |")
    for y in tp.get("olculemeyen", []):
        md.append(f"| {y} | ölçülemiyor (çeliğe çok yakın): yalnızca seviye | "
                  f"{tp.get('ornek_sayisi', {}).get(y, '')} |")
    md += ["", f"Az yenmiş bölmelerde kullanılan değer: alanı ölçülebilen yemekte alan / tam porsiyon "
               f"({yontem_say['seviye+alan']} bölme), diğerlerinde %{tp.get('kismen_yuzde', 50):.0f} "
               f"({yontem_say['seviye']} bölme; eğitimdeki az yenmiş bölmelerin medyanı).", "",
           "Çorba kenar kontrolü: doluluk modeli bir çorbaya \"hiç yenmemiş\" dediğinde, çorba yüzeyinin bölme "
           "kenarından ne kadar içeride olduğu ölçülür (eğimli duvarlar: çorba azaldıkça duvar görünür). "
           f"{sum(1 for k in kayitlar if k['corba_kenar_px'] is not None)} çorba bölmesi ölçüldü, "
           f"{sum(1 for k in kayitlar if k['seviye_kenar'] != k['model_seviye'])} tanesi \"az yenmiş\"e çevrildi. "
           "Eşik (52 px) etiketli bütün çorbalara bakılarak seçildi; bu satırın test sonucu iyimserdir.", "",
           "![Karışıklık matrisleri](kalan_testi.png)", ""]
    return "\n".join(md)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--hepsi", action="store_true", help="eğitim ayrımını da değerlendir (yalnızca bilgi için)")
    a = p.parse_args()
    ayrimlar = {"egitim", "test"} if a.hepsi else {"test"}
    model = doluluk.model_yukle()
    if model is None:
        sys.exit("Doluluk modeli yok (models/doluluk_cls.onnx) ya da onnxruntime kurulu değil.")
    tp = tam_porsiyon_yukle()
    kayitlar = olc(satirlari_oku(ayrimlar), tp, model)
    ozet = ozetle(kayitlar)
    MD.parent.mkdir(parents=True, exist_ok=True)
    ciz(ozet, PNG)
    MD.write_text(rapor(ozet, kayitlar, tp, "eğitim + test" if a.hepsi else "test"), encoding="utf-8")
    (MD.with_suffix(".json")).write_text(json.dumps({"ozet": ozet, "kayitlar": kayitlar}, ensure_ascii=False,
                                                    indent=1), encoding="utf-8")
    print("\n" + MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
