"""Gerçek tepsi fotoğraflarında modelleri menü kısıtı olmadan (tüm sınıflar arasında) karşılaştırır.

Etiket dosyası (data/gercek/etiketler.csv) varsa doğruluğu da ölçer. Sütunlar:
    foto, bolme, sinif, ayrim (egitim/test), not
    sinif: yemek adı ya da bos / yemek_degil / belirsiz. Boş ve yemek dışı nesneli (peçete, bardak)
           bölmelerde doğru cevap "boş"tur; belirsiz bölmeler değerlendirilmez.
           Bir bölmede iki yemek varsa "+" ile yazılır, baskın olan önce (snitzel+patates_puresi):
           ikisinden birini söyleyen tahmin doğru sayılır; eğitim kırpımı ilk yemeğin sınıfına gider.
Varsayılan olarak yalnızca "test" tepsileri değerlendirilir: bunlar eğitimde hiç kullanılmaz
(eğitim tepsilerinden kırpımları tools/gercek_aktar.py çıkarır).

Her yemekli bölme iki şekilde sınıflandırılır:
    uygulama: uygulamadaki gibi (src.yolo.bolme_tahmini): bölütmenin bulduğu yemeğin kırpımı;
              bölütme bir şey bulamazsa ve model boş bölme sınıfını biliyorsa bölmenin tamamı.
              Model "bos_bolme" derse bölme boştur. Eski modellerde bölütme bulamadıysa boş.
    bolme   : her zaman bölmenin tamamı. Bölütme hatalarından bağımsız olarak yalnızca modeli ölçer.
Elle işaretlenmiş köşeler (<foto>.koseler.json, tools/kose_sec.py) varsa otomatik tespit
yerine onlar kullanılır. Beyaz yemek ipucu her bölmede açıktır (menüye bakılmadığı için).

Varsayılan modeller: ciktilar/eski/ altındaki her eğitimin modeli (v1, v2, ...) ve son model.
Çıktılar: ciktilar/gercek_tepsi_testi.jpg (pano) ve ciktilar/gercek_tepsi_testi.md (tablolar).

Kullanım:
    python tools/gercek_karsilastir.py               # etiketli test tepsileri
    python tools/gercek_karsilastir.py --hepsi       # eğitim tepsileri de (yalnızca bilgi için)
    python tools/gercek_karsilastir.py --foto data/gercek/2026-12-11/*.jpg   # etiketsiz, yalnızca tahmin
    python tools/gercek_karsilastir.py --model v3=ciktilar/eski/v3_.../model/yemek_yolo_cls.onnx --model son=models/yemek_yolo_cls.onnx
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import on_isle, yeniden_boyutlandir  # noqa: E402
from src.segment import duvar_maskesi, yemek_segmentasyonu  # noqa: E402
from src.tray_detect import otomatik_duzelt  # noqa: E402
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle, tepsiyi_duzelt  # noqa: E402
from src.yolo import (BOS_SINIF, MODEL_YOLU, YoloSiniflandirici, bolme_kirpimi,  # noqa: E402,F401
                      bolme_tahmini)

ETIKETLER = KOK / "data" / "gercek" / "etiketler.csv"
PANO = KOK / "ciktilar" / "gercek_tepsi_testi.jpg"
TABLO = KOK / "ciktilar" / "gercek_tepsi_testi.md"
YEMEK_DISI = {"bos", "yemek_degil", "belirsiz"}
BOS_ETIKETLER = {"bos", "yemek_degil"}                   # doğru cevap: boş


def kabul_edilenler(sinif):
    """"snitzel+patates_puresi" -> {"snitzel", "patates_puresi"}; tek yemekte tek elemanlı küme."""
    return set(sinif.split("+")) if sinif else set()


def dogru_mu(tahmin, beklenen):
    """Beklenen None ise (boş bölme) tahmin de None olmalı; yoksa tahmin yemeklerden biri olmalı."""
    return tahmin is None if beklenen is None else tahmin in kabul_edilenler(beklenen)


def varsayilan_modeller():
    modeller = {}
    for d in sorted((KOK / "ciktilar" / "eski").glob("v*_*"), key=lambda d: int(d.name[1:].split("_")[0])):
        yol = d / "model" / MODEL_YOLU.name
        if yol.exists():
            modeller[d.name.split("_")[0]] = yol
    if MODEL_YOLU.exists():
        modeller["son"] = MODEL_YOLU
    return modeller


def tepsi_hazirla(yol, bilgi, sablon):
    """Fotoğrafı düzeltir, ön işler, bölütler. Dönüş: (düzeltilmiş, beyaz dengeli, {bölme: maske})."""
    goruntu = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
    if goruntu is None:
        return None, None, None
    kucuk = yeniden_boyutlandir(goruntu, 1600)
    olcek = kucuk.shape[1] / goruntu.shape[1]
    kose_yolu = Path(yol).with_suffix(".koseler.json")
    if kose_yolu.exists():                               # elle işaretlenmiş köşeler
        koseler = np.float32(json.loads(kose_yolu.read_text(encoding="utf-8"))["koseler"]) * olcek
        duz, _, _ = tepsiyi_duzelt(kucuk, koseler, sablon, bilgi)
    else:
        duz, _, _ = otomatik_duzelt(kucuk, sablon, bilgi)
    _, adim = on_isle(duz, sigma=1.0, beyaz_dengesi=True, kontrast=True, maske=duvar_maskesi(bilgi))
    wb = adim["beyaz_dengesi"]
    analiz = bolme_maskeleri(bilgi, sadece_analiz=True)
    return duz, wb, yemek_segmentasyonu(wb, bilgi, acik_renkli=list(analiz))["maskeler"]


def etiketleri_oku(ayrimlar):
    if not ETIKETLER.exists():
        return {}
    fotolar = defaultdict(dict)
    with open(ETIKETLER, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["ayrim"] in ayrimlar:
                fotolar[r["foto"]][r["bolme"]] = r["sinif"]
    return fotolar


def yaz(kare, metin, y, renk=(255, 255, 255)):
    cv2.putText(kare, metin, (3, y), 0, 0.42, (0, 0, 0), 3)
    cv2.putText(kare, metin, (3, y), 0, 0.42, renk, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", action="append", default=[], help="AD=YOL (birden çok verilebilir)")
    p.add_argument("--foto", nargs="*", help="etiketsiz fotoğraflar (verilirse etiket dosyası kullanılmaz)")
    p.add_argument("--hepsi", action="store_true", help="eğitim tepsilerini de değerlendir (yalnızca bilgi için)")
    a = p.parse_args()

    yollar = dict(m.split("=", 1) for m in a.model) if a.model else varsayilan_modeller()
    if not yollar:
        sys.exit("Model bulunamadı.")
    modeller = {ad: YoloSiniflandirici(yol) for ad, yol in yollar.items()}
    etiketler = {} if a.foto else etiketleri_oku({"test", "egitim"} if a.hepsi else {"test"})
    if a.foto:
        fotolar = [Path(f) for f in a.foto]
    elif etiketler:
        fotolar = [KOK / f for f in etiketler]
    else:
        fotolar = sorted((KOK / "data" / "gercek").glob("*/*.jpg")) + sorted((KOK / "data" / "ornekler").glob("*.jpg"))
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    analiz = bolme_maskeleri(bilgi, sadece_analiz=True)

    dogru = {ad: {"uygulama": 0, "bolme": 0} for ad in modeller}
    bos_dogru = {ad: {"uygulama": 0, "bolme": 0} for ad in modeller}
    m_bos = 0
    sinif_dogru = {ad: defaultdict(lambda: [0, 0]) for ad in modeller}
    detay, satirlar, n = [], [], 0
    for yol in fotolar:
        duz, wb, maskeler = tepsi_hazirla(yol, bilgi, sablon)
        if duz is None:
            print(f"okunamadı: {yol}")
            continue
        goreli = yol.relative_to(KOK).as_posix() if yol.is_absolute() else yol.as_posix()
        etiket = etiketler.get(goreli, {})
        print(f"\n{yol.name}")
        kareler = [cv2.resize(duz, (300, 200))]
        for bolme in analiz:
            gercek = etiket.get(bolme)
            if etiket and gercek not in BOS_ETIKETLER and gercek in YEMEK_DISI:
                print(f"  {bolme:14s} ({gercek}: değerlendirilmez)")
                continue
            bos_bekleniyor = gercek in BOS_ETIKETLER
            beklenen = None if bos_bekleniyor else gercek
            maske = maskeler[bolme]
            tam = bolme_kirpimi(wb, bilgi, bolme)
            maske_var = (maske > 0).sum() >= 200
            kare = cv2.resize(tam, (200, 200))
            satir = f"  {bolme:14s}" + (f" gerçek {gercek:22s}|" if etiket else " |")
            kayit = {"foto": goreli, "bolme": bolme, "gercek": gercek, "maske_var": bool(maske_var)}
            for i, (ad, model) in enumerate(modeller.items()):
                karar = bolme_tahmini(model, wb, maske, tam)
                tahmin_u = None if karar["bos"] else max(karar["olasiliklar"], key=karar["olasiliklar"].get)
                ob = model.olasiliklar(tam)
                tahmin_b = max(ob, key=ob.get)
                tahmin_b = None if tahmin_b == BOS_SINIF else tahmin_b
                kayit[ad] = {"uygulama": tahmin_u, "bolme": tahmin_b, "kaynak": karar["kaynak"]}
                if etiket:
                    hedef = bos_dogru if bos_bekleniyor else dogru
                    hedef[ad]["uygulama"] += dogru_mu(tahmin_u, beklenen)
                    hedef[ad]["bolme"] += dogru_mu(tahmin_b, beklenen)
                    if not bos_bekleniyor:
                        sinif_dogru[ad][gercek][0] += dogru_mu(tahmin_u, gercek)
                        sinif_dogru[ad][gercek][1] += 1
                isaret = "" if not etiket else (" ✓" if dogru_mu(tahmin_u, beklenen) else " ✗")
                satir += f" {ad}: {tahmin_u or 'boş'}{isaret} |"
                renk = (255, 255, 255) if not etiket else ((80, 255, 80) if dogru_mu(tahmin_u, beklenen) else (80, 80, 255))
                yaz(kare, f"{ad}: {(tahmin_u or 'bos')[:17]}", 16 + 18 * i, renk)
            if etiket and bos_bekleniyor:
                m_bos += 1
            elif etiket:
                n += 1
                yaz(kare, f"gercek: {gercek[:20]}", 200 - 24, (0, 255, 255))
            yaz(kare, bolme, 200 - 6, (0, 255, 255))
            kareler.append(kare)
            detay.append(kayit)
            print(satir)
        satirlar.append(np.hstack(kareler))

    if satirlar:
        genislik = max(s.shape[1] for s in satirlar)
        satirlar = [cv2.copyMakeBorder(s, 0, 6, 0, genislik - s.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    for s in satirlar]
        PANO.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", np.vstack(satirlar))[1].tofile(str(PANO))
        print(f"\nPano: {PANO.relative_to(KOK)}")
    if not n:
        return

    md = [f"# Gerçek tepsi testi ({'eğitim + test' if a.hepsi else 'test'} tepsileri, {len(fotolar)} fotoğraf, "
          f"{n} yemekli + {m_bos} boş bölme)",
          "", "Menüye bakılmadan, modelin bildiği bütün yemekler arasından seçim. Boş bölmeler: yemek yok ya da "
          "yalnızca peçete, bardak, paket; doğru cevap \"boş\".", "",
          "| Model | Yemekli bölme, uygulamadaki gibi | Yemekli bölme, bölmenin tamamı | Boş bölmeye boş dedi (uygulama) | Boş bölmeye boş dedi (bölmenin tamamı) |",
          "|---|---|---|---|---|"]
    print(f"\nDoğruluk ({n} yemekli, {m_bos} boş bölme):")
    for ad in modeller:
        u, b = dogru[ad]["uygulama"] / n, dogru[ad]["bolme"] / n
        bu, bb = bos_dogru[ad]["uygulama"], bos_dogru[ad]["bolme"]
        md.append(f"| {ad} | %{100 * u:.1f} ({dogru[ad]['uygulama']}/{n}) | %{100 * b:.1f} ({dogru[ad]['bolme']}/{n}) "
                  f"| {bu}/{m_bos} | {bb}/{m_bos} |")
        print(f"  {ad:5s} uygulamadaki gibi %{100 * u:5.1f} ({dogru[ad]['uygulama']}/{n}) | bölmenin tamamı %{100 * b:5.1f} "
              f"({dogru[ad]['bolme']}/{n}) | boş bölme {bu}/{m_bos} (uygulama), {bb}/{m_bos} (bölmenin tamamı)")
    siniflar = sorted({k["gercek"] for k in detay if k["gercek"]})
    md += ["", "Yemek başına doğru sayısı (uygulamadaki gibi):", "",
           "| Yemek | " + " | ".join(modeller) + " |", "|---|" + "---|" * len(modeller)]
    for s in siniflar:
        md.append(f"| {s} | " + " | ".join(f"{sinif_dogru[ad][s][0]}/{sinif_dogru[ad][s][1]}" for ad in modeller) + " |")
    md += ["", "Bölme bölme tahminler (uygulamadaki gibi / bölmenin tamamı):", "",
           "| Fotoğraf | Bölme | Gerçek | " + " | ".join(modeller) + " |", "|---|---|---|" + "---|" * len(modeller)]
    for k in detay:
        if k["gercek"]:
            md.append(f"| {Path(k['foto']).stem} | {k['bolme']} | {k['gercek']} | "
                      + " | ".join(f"{k[ad]['uygulama'] or 'boş'} / {k[ad]['bolme'] or 'boş'}" for ad in modeller) + " |")
    TABLO.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Tablolar: {TABLO.relative_to(KOK)}")


if __name__ == "__main__":
    main()
