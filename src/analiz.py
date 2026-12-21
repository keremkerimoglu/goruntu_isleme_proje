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
  * Beğeni (yenen oran = 100 - ortalama kalan): Brezilya okul yemeği programının (PNAE)
    "resto-ingestão" testindeki kabul eşiğine göre: yenen >= %90 sevildi, %70-90 orta,
    < %70 sevilmedi (%70, programın eski asgari kabul eşiği). Eşikler BEGENI_ESIKLERI'nde.
  * Menü yanlış ya da eksik olabilir (10 Aralık: menüde ıspanak, tepsilerde zeytinyağlı fasulye).
    Menüdeki bir yemek hiçbir tepside görülmediyse ve menüde olmayan, aynı türden (çorba / çorba
    değil) bir yemek tepsilerin en az %20'sinde (en az 2 tepside) tanındıysa, menüdeki yemeğin
    yerine o sayılır ("Zeytinyağlı Fasulye (menüde: Ispanak)").
  * Menüde olmayan diğer yemekler tepsilerin en az %10'unda (en az 2 tepside) görüldüyse ayrıca
    listelenir: kaç kişiye verildikleri bilinmediği için yalnızca görüldükleri tepsilerden ortalama
    alınır ve kg toplamına katılmazlar. Tek tük tanımalar (çoğu bardak, paket gibi nesnelerde
    modelin yanılması) yalnızca not olarak verilir.
"""
import json
import math
from pathlib import Path

import numpy as np

from src.menu import okunur_ad
from src.tray_template import KOK

GRAMAJ_YOLU = KOK / "data" / "menu" / "gramajlar.json"
BEGENI_ESIKLERI = (90.0, 70.0)          # yenen oran: >= 90 sevildi, >= 70 orta, altı sevilmedi
DOKUNULMAMIS_ESIK = 90.0                # kalan >= %90: yemeğe neredeyse hiç dokunulmamış
YERINE_GECME_ORANI = 0.20               # menüdeki görülmeyen yemeğin yerine geçmek için tepsi oranı
LISTELEME_ORANI = 0.10                  # menüde olmayan yemeğin listelenmesi için tepsi oranı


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


def bulunma(sayi):
    """İyelik + bulunma eki: 50 -> "'sinde", 30 -> "'unda", 0 -> "'ında"."""
    ek = iyelik(sayi)
    return ek + ("nda" if ek[-1] in "ıu" else "nde")


def gramajlari_yukle(yol=GRAMAJ_YOLU):
    yol = Path(yol)
    if yol.exists():
        return json.loads(yol.read_text(encoding="utf-8"))
    return {"kaynak": "varsayilan", "kategoriler": {"corba": 250, "ana": 200, "yan": 150, "ek": 120},
            "yemekler": {}}


def gramaj(sinif, kategori, gramajlar):
    return gramajlar.get("yemekler", {}).get(sinif) or gramajlar.get("kategoriler", {}).get(kategori) or 150


def begeni(yenen_yuzde, esikler=BEGENI_ESIKLERI):
    """Yenen orana göre "Sevildi" / "Orta" / "Sevilmedi"."""
    if yenen_yuzde >= esikler[0]:
        return "Sevildi"
    return "Orta" if yenen_yuzde >= esikler[1] else "Sevilmedi"


def tahmini_kategori(sinif):
    """Menüde olmayan bir yemeğin gramajı için kaba kategori."""
    return "corba" if sinif.endswith("_corbasi") else "yan"


def menu_duzeltmesi(gunun_yemekleri, gorulen, n):
    """Hiçbir tepside görülmeyen menü yemeği -> yerine sayılacak, sık görülen menü dışı yemek.

    gunun_yemekleri: menüdeki yemekler (içecekler hariç); gorulen: {sinif: görüldüğü tepsi sayısı}
    """
    menude = {m["sinif"] for m in gunun_yemekleri}
    esik = max(2, math.ceil(YERINE_GECME_ORANI * n))
    adaylar = sorted((s for s, k in gorulen.items() if s not in menude and k >= esik), key=lambda s: -gorulen[s])
    yerine = {}
    for m in gunun_yemekleri:
        if gorulen.get(m["sinif"], 0):
            continue
        corba = m["kategori"] == "corba"
        uygun = [s for s in adaylar if s not in yerine.values() and s.endswith("_corbasi") == corba]
        if uygun:
            yerine[m["sinif"]] = uygun[0]
    return yerine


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
    """Günün israf ve beğeni özeti.

    tepsiler: [{bolme: {"sinif", "kalan_yuzde"}}, ...]
    gunun_menusu: menu.gunun_menusu çıktısı (içecekler analize girmez)
    servis_sayisi: o gün yemek verilen kişi sayısı; None ise tepsi sayısı
    Dönüş: {"n_tepsi", "servis_sayisi", "orneklem", "yemekler": [...], "menude_olmayanlar": [...],
            "begeni_siralamasi": [...], "toplam": {...}, "ozet": str}
    """
    gramajlar = gramajlar or gramajlari_yukle()
    kayitli = dict(adlar or {m["sinif"]: m.get("ad", m["sinif"]) for m in gunun_menusu})

    def ad_bul(sinif):
        return kayitli[sinif] if sinif in kayitli else okunur_ad(sinif)

    yemekler = [m for m in gunun_menusu if m["kategori"] != "icecek"]
    menude = {m["sinif"] for m in gunun_menusu}
    n = len(tepsiler)
    N = int(servis_sayisi) if servis_sayisi else n
    sonuc = {"n_tepsi": n, "servis_sayisi": N, "orneklem": N > n,
             "gramaj_kaynagi": gramajlar.get("kaynak", "varsayilan"), "yemekler": [],
             "menude_olmayanlar": [], "nadir_tanimalar": [], "menu_duzeltmeleri": [],
             "begeni_siralamasi": [], "toplam": {}}
    if n == 0:
        sonuc["ozet"] = "Bu gün için analiz edilmiş tepsi yok."
        return sonuc

    gorulen = {}                                                              # sınıf -> görüldüğü tepsi sayısı
    for t in tepsiler:
        for s in {b.get("sinif") for b in t.values() if b.get("sinif")}:
            gorulen[s] = gorulen.get(s, 0) + 1
    yerine = menu_duzeltmesi(yemekler, gorulen, n)
    sonuc["menu_duzeltmeleri"] = [{"menude": m, "menude_ad": ad_bul(m), "yerine": y, "yerine_ad": ad_bul(y),
                                   "gorulen_tepsi": gorulen[y]} for m, y in yerine.items()]
    etkin = [yerine.get(m["sinif"], m["sinif"]) for m in yemekler]           # analizde sayılan sınıflar
    tablo = np.array([[tepsi_kalanlari(t, etkin)[s] for s in etkin]
                      for t in tepsiler]).reshape(n, len(yemekler))           # n x yemek, yüzde
    fpc = math.sqrt((N - n) / (N - 1)) if N > n and N > 1 else 0.0          # sonlu kitle düzeltmesi
    for j, (m, sinif) in enumerate(zip(yemekler, etkin)):
        x = tablo[:, j]
        ort = float(x.mean())
        s = float(x.std(ddof=1)) if n > 1 else 0.0
        # Güven aralığı: tek tepsiyle ve genelleme varken hesaplanamaz (None)
        ci = round(1.96 * s / math.sqrt(n) * fpc, 1) if n > 1 else (None if N > n else 0.0)
        g = gramaj(sinif, m["kategori"], gramajlar)
        porsiyon = N * ort / 100
        sonuc["yemekler"].append({
            "sinif": sinif, "ad": ad_bul(sinif) + (f" (menüde: {ad_bul(m['sinif'])})" if sinif != m["sinif"] else ""),
            "kategori": m["kategori"], "menudeki_sinif": m["sinif"],
            "ortalama_kalan_yuzde": round(ort, 1), "guven_araligi_yuzde": ci,
            "yenen_yuzde": round(100 - ort, 1), "begeni": begeni(100 - ort),
            "bos_tepsi_orani": round(float((x < 5).mean()) * 100, 1),      # neredeyse tamamen yenen tepsiler
            "dokunulmamis_orani": round(float((x >= DOKUNULMAMIS_ESIK).mean()) * 100, 1),
            "gorulen_tepsi": gorulen.get(sinif, 0),
            "gramaj_g": g, "cope_giden_porsiyon": round(porsiyon, 1),
            "cope_giden_kg": round(porsiyon * g / 1000, 2),
            "servis_kg": round(N * g / 1000, 2),
        })
    sonuc["yemekler"].sort(key=lambda y: -y["cope_giden_kg"])

    # Menüde olmayan, yerine de geçmeyen yemekler: yeterince sık görüldüyse yalnızca görüldükleri tepsilerden
    esik = max(2, math.ceil(LISTELEME_ORANI * n))
    sonuc["nadir_tanimalar"] = []
    for sinif in sorted(set(gorulen) - menude - set(etkin), key=lambda s: -gorulen[s]):
        if gorulen[sinif] < esik:
            sonuc["nadir_tanimalar"].append({"sinif": sinif, "ad": ad_bul(sinif), "gorulen_tepsi": gorulen[sinif]})
            continue
        x = np.array([tepsi_kalanlari(t, [sinif])[sinif] for t in tepsiler
                      if any(b.get("sinif") == sinif for b in t.values())])
        ort = float(x.mean())
        sonuc["menude_olmayanlar"].append({
            "sinif": sinif, "ad": ad_bul(sinif), "kategori": tahmini_kategori(sinif),
            "gorulen_tepsi": int(len(x)), "ortalama_kalan_yuzde": round(ort, 1),
            "yenen_yuzde": round(100 - ort, 1), "begeni": begeni(100 - ort),
            "dokunulmamis_orani": round(float((x >= DOKUNULMAMIS_ESIK).mean()) * 100, 1)})

    # Beğeni sıralaması: önce menüdekiler (her tepsiye verildikleri için güvenilir), en çok yenenden
    sonuc["begeni_siralamasi"] = sorted(
        [{**y, "menude": True} for y in sonuc["yemekler"]], key=lambda y: -y["yenen_yuzde"]) + sorted(
        [{**y, "menude": False} for y in sonuc["menude_olmayanlar"]], key=lambda y: -y["yenen_yuzde"])

    toplam_kg = sum(y["cope_giden_kg"] for y in sonuc["yemekler"])
    servis_kg = sum(y["servis_kg"] for y in sonuc["yemekler"])
    sonuc["toplam"] = {"cope_giden_kg": round(toplam_kg, 1), "servis_kg": round(servis_kg, 1),
                       "israf_orani_yuzde": round(100 * toplam_kg / servis_kg, 1) if servis_kg else 0.0}
    sonuc["ozet"] = ozet_metni(sonuc)
    return sonuc


def begeni_metni(a):
    """"En çok sevilen ..., en az sevilen ..." cümleleri (menüdeki yemeklerden)."""
    y = sorted(a["yemekler"], key=lambda v: -v["yenen_yuzde"])
    if not y:
        return ""
    en, son = y[0], y[-1]
    s = f"En çok sevilen {en['ad']}: porsiyonun %{en['yenen_yuzde']:.0f}{iyelik(en['yenen_yuzde'])} yendi ({en['begeni'].lower()})."
    if len(y) > 1:
        s += (f" En az sevilen {son['ad']}: %{son['yenen_yuzde']:.0f}{iyelik(son['yenen_yuzde'])} yendi "
              f"({son['begeni'].lower()}; tepsilerin %{son['dokunulmamis_orani']:.0f}"
              f"{bulunma(son['dokunulmamis_orani'])} neredeyse hiç dokunulmamış).")
    for d in a.get("menu_duzeltmeleri", []):
        s += (f" Menüde {d['menude_ad']} yazıyor ama hiçbir tepside görülmedi; {d['gorulen_tepsi']} tepside "
              f"{d['yerine_ad']} tanındı ve analizde onun yerine sayıldı.")
    hic = [v["ad"] for v in y if v["gorulen_tepsi"] == 0]
    if hic:
        s += f" {', '.join(hic)} hiçbir tepside görülmedi: herkes bitirmiş sayıldı (menü bilgisi yanlışsa sonuç da yanlıştır)."
    if a.get("menude_olmayanlar"):
        s += " Menüde olmayan ama tepsilerde tanınan: " + ", ".join(
            f"{v['ad']} ({v['gorulen_tepsi']} tepsi, %{v['yenen_yuzde']:.0f} yendi)" for v in a["menude_olmayanlar"]) + "."
    return s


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
    b = begeni_metni(a)
    return s + (" " + b if b else "")
