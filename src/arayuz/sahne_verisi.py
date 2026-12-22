"""Analiz sonucunu tepsi sahnesinin (sahne.js) kullanacağı sade veriye çevirir.

Sahne, görüntü işleme hattının gerçek ara sonuçlarını oynatır; burada uydurma bir şey üretilmez:
    fotoğraf ve bulunan dört köşe    -> tarayıcı perspektif düzeltmeyi bu köşelerle canlandırır (homografi)
    düzeltilmiş tepsi (1200x800)
    çelikten renk uzaklığı haritası  -> ISI_RENKLERI ile boyanır
    yemek maskelerinin sınırları     -> SVG yolu (kendini çizen çizgi)
    bölme başına yemek, seviye, kalan yüzde
"""
import base64

import cv2
import numpy as np

BOLME_ADLARI = {"corba": "Çorba", "tatli_yogurt": "Tatlı / yoğurt",
                "ana_yemek_1": "Ana bölme 1", "ana_yemek_2": "Ana bölme 2"}
# Uzaklık haritasının renkleri (RGB): çelik gibi duran yer koyu, yemek açık ve sıcak
ISI_RENKLERI = [(0.00, (16, 27, 34)), (0.18, (27, 47, 112)), (0.42, (52, 92, 214)),
                (0.66, (232, 128, 44)), (1.00, (255, 238, 178))]


def jpeg_veri(bgr, en_fazla=1100, kalite=84):
    """BGR görüntüyü küçültüp tarayıcının doğrudan gösterebileceği data: adresine çevirir."""
    o = en_fazla / max(bgr.shape[:2])
    if o < 1:
        bgr = cv2.resize(bgr, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
    veri = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, kalite])[1]
    return "data:image/jpeg;base64," + base64.b64encode(veri.tobytes()).decode()


def isi_haritasi(uzaklik, en_az_tavan=70):
    """0-255 uzaklık haritasını ISI_RENKLERI ile boyar (BGR).

    En açık renk haritanın en yüksek değerlerine (yüzde 99'luk dilim) denk gelir; yoksa çoğu fotoğraf kapkaranlık
    görünür. en_az_tavan: boş tepside gürültünün yemek gibi parlamasını önler.
    """
    tavan = max(en_az_tavan, float(np.percentile(uzaklik, 99)))
    x = np.clip(np.arange(256) / tavan, 0, 1)
    durak = [d for d, _ in ISI_RENKLERI]
    lut = np.stack([np.interp(x, durak, [r[k] for _, r in ISI_RENKLERI]) for k in (2, 1, 0)], axis=1)
    return lut.astype(np.uint8)[np.asarray(uzaklik, np.uint8)]


def maske_yolu(maske, en_az_alan=250, sadelik=1.6):
    """Yemek maskesinin sınırlarını SVG yol metnine çevirir (şablon koordinatı, 1200x800; delikler dahil)."""
    konturlar, _ = cv2.findContours((np.asarray(maske) > 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    parcalar = []
    for k in sorted(konturlar, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(k) < en_az_alan:
            break
        n = cv2.approxPolyDP(k, sadelik, True).reshape(-1, 2)
        if len(n) >= 3:
            parcalar.append("M" + "L".join(f"{x} {y}" for x, y in n) + "Z")
    return "".join(parcalar)


def bolme_verisi(bolme, s, kutu, ad, menu_metni="", yol=""):
    """Bir bölmenin sahnede ve sonuç listesinde gösterilecek bilgileri.

    durum: "dolu" | "kismen" | "bitmis" (yemek tanındı) | "bos" (bölmede yemek yok) | "taninamadi"
    """
    x0, y0, x1, y1 = (int(v) for v in kutu)
    d = {"id": bolme, "bolme": BOLME_ADLARI.get(bolme, bolme), "kutu": [x0, y0, x1 - x0, y1 - y0], "yol": yol,
         "yemek": None, "durum": "bos", "durum_adi": "Boş", "kalan": None, "notlar": [], "adaylar": []}
    if s.get("sinif"):
        d["yemek"] = ad(s["sinif"])
        d["durum"] = s.get("doluluk") or "kismen"
        d["durum_adi"] = s.get("doluluk_adi") or "Ölçülemedi"
        if not s.get("kalan_olculemedi"):
            d["kalan"] = int(round(float(s["kalan_yuzde"])))
        if menu_metni:
            d["notlar"].append(menu_metni)
        if s.get("doluluk_duzeltildi"):
            d["notlar"].append("Çorba yüzeyi kenardan içeride duruyor, yani seviyesi düşmüş: az yenmiş sayıldı")
        if s.get("foto_sayisi", 1) > 1:
            d["notlar"].append(f"{s['foto_sayisi']} fotoğrafın ortancası: "
                               + ", ".join(f"%{v:.0f}" for v in s["kalan_degerleri"]))
        d["adaylar"] = [[ad(c), round(float(p), 3)] for c, p in (s.get("ilk5") or [])[:3]]
    elif not s.get("model_bos_dedi"):
        d.update(durum="taninamadi", durum_adi="Yemek sayılmadı")
        if s.get("elenen_tahmin"):
            d["notlar"].append(f"Model {ad(s['elenen_tahmin'])} sandı ama emin değil ya da bu bir içecek bardağı")
    return d


def tepsi_basligi(bolmeler):
    """Sonucun tek cümlelik özeti: "3 bölmede yemek kalmış", "Tepsi bitmiş"..."""
    yemekli = [b for b in bolmeler if b["yemek"]]
    kalan = [b for b in yemekli if b["durum"] != "bitmis"]
    if not yemekli:
        return "Tepside yemek yok"
    if not kalan:
        return "Tepsi bitmiş"
    if len(kalan) == 1:
        return f"Yalnızca {kalan[0]['yemek']} kalmış" if len(yemekli) > 1 else f"{kalan[0]['yemek']} kalmış"
    if all(b["durum"] == "dolu" for b in yemekli):
        hepsi = all(b["durum"] != "taninamadi" for b in bolmeler)      # tanınmayan bölme varsa tepsinin tamamı bilinmiyor
        return "Tepsiye hiç dokunulmamış" if hepsi else f"{len(yemekli)} bölmeye hiç dokunulmamış"
    return f"{len(kalan)} bölmede yemek kalmış"


def sahne_verisi(anahtar, goruntu, r, bolmeler, bilgi, ad, menu_metni=lambda s: "", oynatma="yavas"):
    """sahne.js'e gidecek sözlük (yalnızca JSON'a çevrilebilir değerler).

    anahtar: bu analize özgü metin; değişince sahne baştan oynar
    oynatma: "yavas" (oturumdaki ilk tepsi), "hizli" (sonrakiler) ya da "sonuc" (daha önce izlendi, doğrudan son adım)
    r: pipeline.analiz_et çıktısı (gösterilen fotoğrafın); bolmeler: birleştirilmiş bölme sonuçları
    """
    h, w = goruntu.shape[:2]
    ara, kutular = r["ara"], bilgi["bolmeler"]
    liste = [bolme_verisi(b, s, kutular[b]["kutu"], ad, menu_metni(s) if s.get("sinif") else "",
                          maske_yolu(ara["maskeler"][b])) for b, s in bolmeler.items()]
    sabit = [[int(v[0]), int(v[1]), int(v[2] - v[0]), int(v[3] - v[1])]
             for v in (b["kutu"] for a, b in kutular.items() if a not in bolmeler)]
    return {"anahtar": anahtar, "foto": jpeg_veri(goruntu), "oran": round(w / h, 5),
            "koseler": [[round(float(x) / w, 5), round(float(y) / h, 5)]
                        for x, y in r["tespit"]["koseler_orijinal"]],
            "duz": jpeg_veri(ara["duzeltilmis"], 1200, 86),
            "isi": jpeg_veri(isi_haritasi(ara["uzaklik"]), 700, 80),
            "yaricap": int(next(iter(kutular.values()))["yaricap"]), "sabit_kutular": sabit,
            "bolmeler": liste, "baslik": tepsi_basligi(liste), "oynatma": oynatma}
