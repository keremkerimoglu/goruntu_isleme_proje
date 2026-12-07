"""Günlük israf analizi: "N kişiye verilen X yemeğinin %Y'si çöpe gitti".

Girdi, o gün analiz edilen tepsilerin bölme sonuçlarıdır (her tepsi çöpe
dökülmeden hemen önce fotoğraflanır). Tabldotta her kişiye menüdeki her
yemekten bir porsiyon verildiği varsayılır.

  * Tepsi başına yemek kalanı: yemeğin tanındığı bölmenin kalan yüzdesi.
    Yemek tepside hiçbir bölmede bulunamadıysa tamamen yenmiş (%0) sayılır.
  * Servis sayısı (N): elle girildiyse o değer, yoksa analiz edilen tepsi
    sayısı (her tepsi bir kişi demektir).
  * Çöpe giden porsiyon = N x ortalama kalan oran
    Çöpe giden kg        = çöpe giden porsiyon x porsiyon gramajı
  * N, analiz edilen tepsi sayısından (n) büyükse tepsiler bir örneklemdir ve
    sonuç %95 güven aralığıyla verilir:
        ortalama +- 1.96 * s / sqrt(n) * sqrt((N - n) / (N - 1))
    (son çarpan sonlu kitle düzeltmesi: tepsilerin tamamı analiz edildiyse
    belirsizlik sıfırdır.)
"""
import json
import math
from pathlib import Path

import numpy as np

from src.tray_template import KOK

GRAMAJ_YOLU = KOK / "data" / "menu" / "gramajlar.json"


_BIRLER = {0: "ı", 1: "i", 2: "si", 3: "ü", 4: "ü", 5: "i", 6: "sı", 7: "si", 8: "i", 9: "u"}
_ONLAR = {1: "u", 2: "si", 3: "u", 4: "ı", 5: "si", 6: "ı", 7: "i", 8: "i", 9: "ı"}


def iyelik(sayi):
    """Sayıdan sonra gelen 3. tekil iyelik eki: 27 -> "'si" (yirmi yedisi), 30 -> "'u", 100 -> "'ü"."""
    n = abs(int(round(sayi)))
    if n == 0:
        return "'ı"
    if n % 10:
        return "'" + _BIRLER[n % 10]
    if n % 100:
        return "'" + _ONLAR[(n // 10) % 10]
    if n % 1000:
        return "'ü"          # yüz
    if n % 1000000:
        return "'i"          # bin
    return "'u"              # milyon


def gramajlari_yukle(yol=GRAMAJ_YOLU):
    yol = Path(yol)
    if yol.exists():
        return json.loads(yol.read_text(encoding="utf-8"))
    return {"kaynak": "varsayilan", "kategoriler": {"corba": 250, "ana": 200, "yan": 150, "ek": 120},
            "yemekler": {}}


def gramaj(sinif, kategori, gramajlar):
    return gramajlar.get("yemekler", {}).get(sinif) or gramajlar.get("kategoriler", {}).get(kategori) or 150


def tepsi_kalanlari(tepsi, yemekler):
    """Bir tepsi için {yemek: kalan yüzde}. Bulunamayan yemek: 0 (yenmiş).

    tepsi: {bolme: {"sinif", "kalan_yuzde"}}; yemekler: sınıf listesi
    """
    kalan = {y: 0.0 for y in yemekler}
    for b in tepsi.values():
        if b.get("sinif") in kalan:
            kalan[b["sinif"]] = max(kalan[b["sinif"]], float(b.get("kalan_yuzde") or 0.0))
    return kalan


def gunluk_analiz(tepsiler, gunun_menusu, servis_sayisi=None, gramajlar=None, adlar=None):
    """Günün israf özeti.

    tepsiler: [{bolme: {"sinif", "kalan_yuzde"}}, ...]
    gunun_menusu: menu.gunun_menusu çıktısı (içecekler analize girmez)
    servis_sayisi: o gün yemek verilen kişi sayısı; None ise tepsi sayısı
    Dönüş: {"n_tepsi", "servis_sayisi", "orneklem", "yemekler": [...], "toplam": {...}, "ozet": str}
    """
    gramajlar = gramajlar or gramajlari_yukle()
    adlar = adlar or {m["sinif"]: m.get("ad", m["sinif"]) for m in gunun_menusu}
    yemekler = [m for m in gunun_menusu if m["kategori"] != "icecek"]
    n = len(tepsiler)
    N = int(servis_sayisi) if servis_sayisi else n
    sonuc = {"n_tepsi": n, "servis_sayisi": N, "orneklem": N > n,
             "gramaj_kaynagi": gramajlar.get("kaynak", "varsayilan"), "yemekler": [], "toplam": {}}
    if n == 0:
        sonuc["ozet"] = "Bu gün için analiz edilmiş tepsi yok."
        return sonuc

    tablo = np.array([[tepsi_kalanlari(t, [m["sinif"] for m in yemekler])[m["sinif"]] for m in yemekler]
                      for t in tepsiler])                                     # n x yemek, yüzde
    fpc = math.sqrt((N - n) / (N - 1)) if N > n and N > 1 else 0.0          # sonlu kitle düzeltmesi
    for j, m in enumerate(yemekler):
        x = tablo[:, j]
        ort = float(x.mean())
        s = float(x.std(ddof=1)) if n > 1 else 0.0
        # Güven aralığı: tek tepsiyle ve genelleme varken hesaplanamaz (None)
        ci = round(1.96 * s / math.sqrt(n) * fpc, 1) if n > 1 else (None if N > n else 0.0)
        g = gramaj(m["sinif"], m["kategori"], gramajlar)
        porsiyon = N * ort / 100
        sonuc["yemekler"].append({
            "sinif": m["sinif"], "ad": adlar.get(m["sinif"], m["sinif"]), "kategori": m["kategori"],
            "ortalama_kalan_yuzde": round(ort, 1), "guven_araligi_yuzde": ci,
            "bos_tepsi_orani": round(float((x < 5).mean()) * 100, 1),      # neredeyse tamamen yenen tepsiler
            "gramaj_g": g, "cope_giden_porsiyon": round(porsiyon, 1),
            "cope_giden_kg": round(porsiyon * g / 1000, 2),
            "servis_kg": round(N * g / 1000, 2),
        })
    sonuc["yemekler"].sort(key=lambda y: -y["cope_giden_kg"])

    toplam_kg = sum(y["cope_giden_kg"] for y in sonuc["yemekler"])
    servis_kg = sum(y["servis_kg"] for y in sonuc["yemekler"])
    sonuc["toplam"] = {"cope_giden_kg": round(toplam_kg, 1), "servis_kg": round(servis_kg, 1),
                       "israf_orani_yuzde": round(100 * toplam_kg / servis_kg, 1) if servis_kg else 0.0}
    sonuc["ozet"] = ozet_metni(sonuc)
    return sonuc


def ozet_metni(a):
    """İnsan okunur tek paragraf özet."""
    if not a["yemekler"]:
        return "Bu gün için analiz edilmiş tepsi yok."
    t = a["toplam"]
    en = a["yemekler"][0]
    en_oran = max(a["yemekler"], key=lambda y: y["ortalama_kalan_yuzde"])
    s = (f"{a['servis_sayisi']} kişiye servis edilen yaklaşık {t['servis_kg']:.0f} kg yemeğin tahminen "
         f"{t['cope_giden_kg']:.0f} kg'ı (%{t['israf_orani_yuzde']:.0f}) çöpe gitti. "
         f"En çok israf edilen yemek {en['ad']}: {a['servis_sayisi']} porsiyonun "
         f"%{en['ortalama_kalan_yuzde']:.0f}{iyelik(en['ortalama_kalan_yuzde'])}, "
         f"yaklaşık {en['cope_giden_porsiyon']:.0f} porsiyon ({en['cope_giden_kg']:.0f} kg).")
    if en_oran["sinif"] != en["sinif"]:
        s += (f" Oran olarak en çok bırakılan ise {en_oran['ad']} "
              f"(porsiyon başına %{en_oran['ortalama_kalan_yuzde']:.0f}).")
    if a["orneklem"]:
        s += (f" Sonuçlar {a['n_tepsi']} tepsiden {a['servis_sayisi']} kişiye genellendi; "
              f"yüzdelerin %95 güven aralığı tabloda.")
    if a.get("gramaj_kaynagi") == "varsayilan":
        s += " Porsiyon gramajları varsayılandır; kg değerleri yaklaşıktır."
    return s
