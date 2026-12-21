"""Uçtan uca tahmin hattı: fotoğraf -> bölme başına yemek adı ve kalan yüzde.

Adımlar (raporda ve arayüzde aynı sırayla gösterilir):
  1. Yeniden boyutlandırma
  2. Tepsi tespiti ve perspektif düzeltme (otomatik veya elle köşe)
  3. Ön işleme: Gauss filtresi, gray-world beyaz dengesi (tepsi duvarlarına göre), CLAHE
  4. Bölmeler: şablon maskeleri
  5. Yemek segmentasyonu ve kalan oran
  6. Öznitelik çıkarma ve k-NN (günün menüsü + bölme ipucu ile sınırlı)
"""
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.classify import KNN, ana_bolmeleri_ayir, eksik_ana_yemegi_tamamla, izinli_siniflar
from src.doluluk import SEVIYE_ADLARI, doluluk_tahmini
from src.features import oznitelik_vektoru, renk_istatistikleri
from src.preprocess import on_isle, yeniden_boyutlandir
from src.kalan import corba_kenar_olcumu, corba_mu, corba_seviyesini_duzelt, kalan_tahmini
from src.segment import duvar_maskesi, tam_porsiyon_yukle, yemek_segmentasyonu
from src.simulate import porsiyon_maskesi, prosedurel_doku, referans_gorselleri
from src.tray_detect import otomatik_duzelt
from src.tray_template import bolme_maskeleri, bolmeleri_yukle, sablonu_yukle, tepsiyi_duzelt
from src.yolo import BOS_SINIF, bolme_kirpimi, bolme_tahmini, menuyle_karsilastir


# --------------------------------------------------------------------------
# Referans veritabanı ve sınıflandırıcı
# --------------------------------------------------------------------------
@dataclass
class ReferansKumesi:
    X: np.ndarray
    y: np.ndarray
    kaynak: dict = field(default_factory=dict)   # sinif -> "gorsel" / "prosedurel"
    lab: dict = field(default_factory=dict)      # sinif -> ortalama Lab (0-1)

    def acik_renkliler(self, l_min=0.75, renk_maks=0.06):
        """Ortalama rengi beyaza yakın sınıflar (yoğurt, pilav, sütlaç...).

        Segmentasyonda bu yemeklerin konabileceği bölmelerde beyaz yemek ipucu açılır.
        """
        return {s for s, (L, a, b) in self.lab.items()
                if L > l_min and np.hypot(a - 0.5, b - 0.5) < renk_maks}


ONBELLEK_KLASORU = Path(__file__).resolve().parent.parent / "data" / "onbellek" / "oznitelik"


def _onbellek_anahtari(grup, yollar):
    """Görsel listesi (ad, boyut, değişme zamanı) ve öznitelik grubundan karma: biri değişirse yeniden hesaplanır."""
    h = hashlib.sha1(grup.encode())
    for yol in yollar:
        st = yol.stat()
        h.update(f"{yol.name}|{st.st_size}|{int(st.st_mtime)}\n".encode())
    return h.hexdigest()


def _onbellek_dosyasi(sinif, grup, ayrim):
    return ONBELLEK_KLASORU / grup / (f"{sinif}.npz" if ayrim == "referans" else f"{sinif}_{ayrim}.npz")


def _onbellekten_oku(sinif, grup, yollar, ayrim="referans"):
    dosya = _onbellek_dosyasi(sinif, grup, ayrim)
    try:
        with np.load(dosya) as d:
            if str(d["anahtar"]) == _onbellek_anahtari(grup, yollar):
                return d["X"], d["lab"]
    except (OSError, KeyError, ValueError):
        pass
    return None


def _onbellege_yaz(sinif, grup, yollar, X, lab, ayrim="referans"):
    try:
        dosya = _onbellek_dosyasi(sinif, grup, ayrim)
        dosya.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dosya, anahtar=_onbellek_anahtari(grup, yollar), X=X, lab=lab)
    except OSError:
        pass                                             # yazılamazsa önbelleksiz devam


def referans_kumesi(siniflar, grup="renk+doku", prosedurel_ornek=20, tohum=0, ayrim="referans",
                    onbellek_kullan=True):
    """Her sınıfın referans görsellerinden öznitelik çıkarır.

    Referans görselin tamamı yemek kabul edilir (görseller yalnızca yemek
    bölgesi kalacak şekilde kırpılmıştır). Bir sınıf için görsel yoksa
    TEST AMAÇLI prosedürel dokular kullanılır ve kaynak="prosedurel" işaretlenir.

    Öznitelikler sınıf başına data/onbellek/oznitelik/<grup>/<sinif>.npz dosyasına yazılır: binlerce
    görselin özniteliğini çıkarmak dakikalar sürdüğü için arayüz yalnızca ilk açılışta (ya da o
    sınıfın görselleri değişince) bekler. Sonuç önbellekli ve önbelleksiz aynıdır.
    """
    rng = np.random.default_rng(tohum)
    bilgi = bolmeleri_yukle()
    ornek_bolme = bolme_maskeleri(bilgi)["ana_yemek_1"]
    x, y_, w, h = cv2.boundingRect(ornek_bolme)
    X, Y, kaynak, lab = [], [], {}, {}
    for sinif in siniflar:
        yollar = referans_gorselleri(sinif, ayrim=ayrim)
        ornekler = []   # (görüntü, maske)
        if yollar:
            kaynak[sinif] = "gorsel"
            onbellek = _onbellekten_oku(sinif, grup, yollar, ayrim) if onbellek_kullan else None
            if onbellek is None:
                vektorler, renkler = [], []
                for yol in yollar:
                    g = cv2.imread(str(yol))
                    if g is not None:
                        g = yeniden_boyutlandir(g, 400)
                        vektorler.append(oznitelik_vektoru(g, None, grup))
                        renkler.append(renk_istatistikleri(g, None)[:3])
                onbellek = (np.array(vektorler), np.array(renkler))
                if onbellek_kullan:
                    _onbellege_yaz(sinif, grup, yollar, *onbellek, ayrim=ayrim)
            vektorler, renkler = onbellek
            X.extend(vektorler)
            Y.extend([sinif] * len(vektorler))
            if len(renkler):
                lab[sinif] = renkler.mean(axis=0)
            continue
        else:
            for _ in range(prosedurel_ornek):
                doku = prosedurel_doku(sinif, h, w, rng)
                maske = porsiyon_maskesi(ornek_bolme[y_:y_ + h, x:x + w], rng.uniform(0.1, 0.8), rng)
                ornekler.append((doku, maske))
            kaynak[sinif] = "prosedurel"
        for g, maske in ornekler:
            X.append(oznitelik_vektoru(g, maske, grup))
            Y.append(sinif)
        if ornekler:
            lab[sinif] = np.mean([renk_istatistikleri(g, m)[:3] for g, m in ornekler], axis=0)
    return ReferansKumesi(np.array(X), np.array(Y), kaynak, lab)


def siniflandirici_hazirla(siniflar, grup="renk+doku", k=5, **kw):
    ref = referans_kumesi(siniflar, grup, **kw)
    return KNN(k=k).fit(ref.X, ref.y), ref


# --------------------------------------------------------------------------
# Bölmelerdeki yemekleri tanıma
# --------------------------------------------------------------------------
BOS_BOLME_PIKSEL = 200   # bundan az yemek pikseli olan bölme boş sayılır


def bolmeleri_tani(wb_bgr, maskeler, izinli, knn, grup="renk+doku", yolo=None, gunun=None, bilgi=None):
    """Her bölmedeki yemeği tanır.

    wb_bgr: beyaz dengeli, düzeltilmiş tepsi görüntüsü
    maskeler: {bolme: yemek maskesi}; izinli: {bolme: aday yemekler veya None}
    gunun: günün yemekleri (set) veya None. Kısıt yokken (izinli None) tahmini
           değiştirmez; yalnızca menüde olmayan yemek için uyarı üretir.

    bilgi: tepsi şablonu; verilirse ve model boş bölme sınıfını biliyorsa bölütmenin
           yemek bulamadığı bölmelerde bölmenin tamamı sınıflandırılır (bkz. yolo.bolme_tahmini).

    YOLO varsa: kırpım -> YOLO olasılıkları -> menüyle karşılaştırma. YOLO
    menüdeki yemekleri tanımıyorsa (model_bilmiyor) k-NN'e dönülür.
    k-NN sonucu her durumda "knn_sinif" olarak kaydedilir (yöntem karşılaştırması).

    Dönüş: {bolme: {"sinif", "guven", "yontem", "menu_durumu", "menu_onerisi", "yolo_tahmin",
                    "yolo_guven", "knn_sinif", "kaynak", "model_bos_dedi", "ilk5", "oylar"}}
    kaynak: "maske" (yemek kırpımı) | "bolme" (bölmenin tamamı; kalan oran ölçülemez) | None
    model_bos_dedi: model bölmeye boş dedi (bölütmenin bulduğu şey yemek değil)
    ilk5: YOLO'nun kısıtsız en olası 5 yemeği [(sinif, olasılık), ...] (boş bölme sınıfı hariç)
    """
    sonuc, oylar = {}, {}
    for bolme, maske in maskeler.items():
        t = {"sinif": None, "guven": None, "yontem": None, "menu_durumu": "bos", "menu_onerisi": None,
             "yolo_tahmin": None, "yolo_guven": None, "knn_sinif": None, "kaynak": None, "model_bos_dedi": False,
             "ilk5": []}
        maske_bos = (maske > 0).sum() < BOS_BOLME_PIKSEL
        karar = None
        if yolo is not None and (not maske_bos or (bilgi is not None and BOS_SINIF in yolo.siniflar)):
            karar = bolme_tahmini(yolo, wb_bgr, maske,
                                  bolme_kirpimi(wb_bgr, bilgi, bolme) if bilgi is not None else wb_bgr)
            if karar["bos"]:
                t.update(yontem="yolo", model_bos_dedi=True, kaynak=karar["kaynak"])
                sonuc[bolme], oylar[bolme] = t, {}
                continue
        if maske_bos and karar is None:
            # Bölme boş: yemek tanınamaz. Bölmeye tek bir yemek uyuyorsa onu yaz.
            adaylar = sorted(izinli[bolme] or [])
            t["sinif"] = adaylar[0] if len(adaylar) == 1 else None
            t["yontem"] = "menu" if t["sinif"] else None
            sonuc[bolme], oylar[bolme] = t, {}
            continue

        # k-NN (yemek maskesi varken her zaman; YOLO yoksa ana yöntem, varsa karşılaştırma).
        # Öznitelikler CLAHE'siz (yalnızca beyaz dengeli) görüntüden alınır;
        # CLAHE yerel kontrastı değiştirdiği için renk ve doku histogramlarını bozar.
        knn_oylar = {}
        if not maske_bos:
            v = oznitelik_vektoru(wb_bgr, maske, grup)
            knn_oylar = knn.oylar(v, izinli[bolme])
            t["knn_sinif"] = knn.predict([v], izinli[bolme])[0]

        yolo_sonuc = None
        if karar is not None and karar["olasiliklar"]:
            t["kaynak"] = karar["kaynak"]
            t["ilk5"] = [(s, round(float(p), 3)) for s, p in
                         sorted(karar["olasiliklar"].items(), key=lambda kv: -kv[1])[:5]]
            yolo_sonuc = menuyle_karsilastir(karar["olasiliklar"], izinli[bolme], gunun)
        if yolo_sonuc and yolo_sonuc["menu_durumu"] != "model_bilmiyor":
            t.update(sinif=yolo_sonuc["sinif"], guven=yolo_sonuc["guven"], yontem="yolo",
                     menu_durumu=yolo_sonuc["menu_durumu"], menu_onerisi=yolo_sonuc["menu_onerisi"],
                     yolo_tahmin=yolo_sonuc["yolo_tahmin"], yolo_guven=yolo_sonuc["yolo_guven"])
            oylar[bolme] = yolo_sonuc["adaylar"] or {yolo_sonuc["sinif"]: yolo_sonuc["guven"]}
        else:
            t.update(sinif=t["knn_sinif"], yontem="knn",
                     guven=round(float(knn_oylar.get(t["knn_sinif"], 0.0)), 2) if t["knn_sinif"] else None,
                     menu_durumu=yolo_sonuc["menu_durumu"] if yolo_sonuc else
                     ("knn" if izinli[bolme] is not None else "kisitsiz"))
            if yolo_sonuc:
                t.update(yolo_tahmin=yolo_sonuc["yolo_tahmin"], yolo_guven=yolo_sonuc["yolo_guven"])
            oylar[bolme] = knn_oylar
        sonuc[bolme] = t

    tahminler = {b: t["sinif"] for b, t in sonuc.items()}
    ana_bolmeleri_ayir(tahminler, oylar, izinli)
    eksik_ana_yemegi_tamamla(tahminler, izinli)
    for b, s in tahminler.items():
        if s != sonuc[b]["sinif"]:
            sonuc[b]["sinif"] = s
            sonuc[b]["guven"] = round(float(oylar[b].get(s, 0.0)), 2) if oylar[b] else None
            if sonuc[b]["yontem"] is None:
                sonuc[b]["yontem"] = "menu"
    for b in sonuc:
        sonuc[b]["oylar"] = oylar[b]
    return sonuc


# --------------------------------------------------------------------------
# Tahmin
# --------------------------------------------------------------------------
# Tepside yemek olmayan şeyler (bardak, peçete, paket) için ayrı bir sınıf yok; model en benzer yemeği
# söylüyor. Etiketli 55 tepside: 31 yemek dışı bölmenin 28'ine model zaten "boş" dedi, 3'üne düşük
# güvenle yemek dedi (Türk kahvesi %57, %62; yoğurt %47). Yemekli bölmelerde güveni %65'in altındaki
# tahminlerin hepsi yanlıştı (6 bölme), doğru tahminlerin hepsi %75'in üstündeydi. Ayrıca tepside çay ve
# Türk kahvesi hep bardaktı. Bu yüzden bu iki sınıf ve güveni düşük tahminler "tanınamadı" sayılır.
YEMEK_DISI_SINIFLAR = {"cay", "turk_kahvesi"}
YEMEK_GUVEN_ESIGI = 0.65


def yemek_disi_eleme(tanima, esik=YEMEK_GUVEN_ESIGI):
    """YOLO'nun tepside içecek bardağı ya da düşük güvenle tahmin ettiği bölmeleri "tanınamadı" yapar."""
    for t in tanima.values():
        if t.get("yontem") != "yolo" or not t.get("sinif"):
            continue
        if t["sinif"] in YEMEK_DISI_SINIFLAR or (t.get("guven") is not None and t["guven"] < esik):
            t.update(elenen_tahmin=t["sinif"], sinif=None, menu_durumu="taninamadi")


def doluluk_alanlari(model, wb_bgr, bilgi, bolme, tanima):
    """Doluluk seviyesi (src.doluluk): hiç yenmemiş / az yenmiş / bitmiş.

    Model yoksa alanlar None'dır. Yemek modeli bölmeye boş dediyse bölme bitmiştir.
    Yemek tanınmadıysa da seviye yazılır (bölütmenin kaçırdığı bir kalıntıyı model görebilir).
    """
    if model is None:
        return {"doluluk": None, "doluluk_adi": None, "doluluk_guven": None}
    if tanima["model_bos_dedi"]:
        return {"doluluk": "bitmis", "doluluk_adi": SEVIYE_ADLARI["bitmis"], "doluluk_guven": None}
    d = doluluk_tahmini(model, bolme_kirpimi(wb_bgr, bilgi, bolme))
    return {"doluluk": d["seviye"], "doluluk_adi": d["seviye_adi"], "doluluk_guven": d["guven"]}


def analiz_et(goruntu, gunun_menusu, knn, koseler=None, grup="renk+doku",
              menu_kisiti=True, bolme_ipucu=True, ay_menusu=None, bilgi=None, sablon=None,
              acik_renkli_siniflar=(), yolo=None, doluluk_modeli=None):
    """Bir tepsi fotoğrafını analiz eder.

    goruntu: BGR fotoğraf
    gunun_menusu: menu.gunun_menusu çıktısı
    knn: eğitilmiş KNN
    koseler: verilirse elle seçilmiş köşeler (orijinal fotoğraf koordinatında);
             None ise tepsi otomatik bulunur.
    menu_kisiti / bolme_ipucu: kısıtları açıp kapatır (uygulamada varsayılan kapalı).
    ay_menusu: menü kısıtı kapalıyken kullanılacak tüm ayın yemekleri (sinif, kategori);
               None ise hiç kısıt yoktur (bütün yemekler) ve menü yalnızca uyarı için kullanılır.
    acik_renkli_siniflar: beyaza yakın yemekler (ReferansKumesi.acik_renkliler()).
    doluluk_modeli: src.doluluk.model_yukle() veya None; verilirse her bölmeye "doluluk"
          (dolu / kismen / bitmis), "doluluk_adi" ve "doluluk_guven" eklenir.
    yolo: YoloSiniflandirici veya None. Verilirse tanımanın ana yöntemi YOLO'dur,
          k-NN her bölmede karşılaştırma olarak da hesaplanır.

    Dönüş: sözlük — "bolmeler" (bölme başına sonuç) ve "ara" (ara adım görüntüleri)
    """
    bilgi = bilgi or bolmeleri_yukle()
    sablon = sablonu_yukle() if sablon is None else sablon
    ara = {"orijinal": goruntu}

    kucuk = yeniden_boyutlandir(goruntu, 1600)
    olcek = kucuk.shape[1] / goruntu.shape[1]
    if koseler is None:
        duz, M, tespit = otomatik_duzelt(kucuk, sablon, bilgi)
    else:
        duz, M, tespit = tepsiyi_duzelt(kucuk, np.float32(koseler) * olcek, sablon, bilgi)
    tespit["koseler_orijinal"] = (np.float32(tespit["koseler"]) / olcek).round(1).tolist()
    ara["duzeltilmis"] = duz

    duvar = duvar_maskesi(bilgi)
    on, on_adimlar = on_isle(duz, sigma=1.0, beyaz_dengesi=True, kontrast=True, maske=duvar)
    ara.update({f"on_{k}": v for k, v in on_adimlar.items()})

    analiz_bolmeleri = bolme_maskeleri(bilgi, sadece_analiz=True)
    izinli = {b: izinli_siniflar(b, gunun_menusu if menu_kisiti else ay_menusu, bolme_ipucu)
              for b in analiz_bolmeleri}
    # Bölmeye beyaz bir yemek konabiliyorsa o bölmede beyaz yemek ipucunu aç
    # (kısıt yokken her bölmeye her yemek konabilir: ipucu her bölmede açık)
    acik = [b for b, s in izinli.items() if s is None or set(s) & set(acik_renkli_siniflar)]
    gunun = {m["sinif"] for m in gunun_menusu if m.get("kategori") != "icecek"}

    seg = yemek_segmentasyonu(on_adimlar["beyaz_dengesi"], bilgi, acik_renkli=acik)
    ara["uzaklik"] = seg["uzaklik"]
    ara["maskeler"] = seg["maskeler"]
    tanima = bolmeleri_tani(on_adimlar["beyaz_dengesi"], seg["maskeler"], izinli, knn, grup, yolo,
                            gunun=gunun, bilgi=bilgi)
    for b, t in tanima.items():          # model boş dediyse bölütmenin bulduğu şey yemek değil
        if t["model_bos_dedi"]:
            seg["maskeler"][b][:] = 0

    yemek_disi_eleme(tanima)

    # Kalan miktar (src.kalan): doluluk seviyesi + yemeğin tam porsiyon alanına oranı
    tp = tam_porsiyon_yukle()
    sonuc = {}
    for bolme, t in tanima.items():
        dol = doluluk_alanlari(doluluk_modeli, on_adimlar["beyaz_dengesi"], bilgi, bolme, t)
        # Çorba kenar kontrolü (src.kalan): model "dolu" dediği çorbada eğimli duvar görünüyorsa "az yenmiş"
        dol["corba_kenar_px"], dol["doluluk_duzeltildi"] = None, False
        if dol["doluluk"] == "dolu" and corba_mu(t["sinif"]):
            olcum = corba_kenar_olcumu(on_adimlar["beyaz_dengesi"], analiz_bolmeleri[bolme], duvar)
            dol["corba_kenar_px"] = olcum["kenar_px"]
            yeni, dol["doluluk_duzeltildi"] = corba_seviyesini_duzelt(dol["doluluk"], t["sinif"], olcum)
            if dol["doluluk_duzeltildi"]:
                dol.update(doluluk=yeni, doluluk_adi=SEVIYE_ADLARI[yeni])
        yemek_px = int((seg["maskeler"][bolme] > 0).sum())
        alan_orani = yemek_px / max(int((analiz_bolmeleri[bolme] > 0).sum()), 1)
        k = kalan_tahmini(dol["doluluk"], alan_orani, t["sinif"], bolme, tp)
        sonuc[bolme] = {**t, **k,
                        # doluluk modeli yoksa ve yemek bölmenin tamamından tanındıysa
                        # bölütme alan bulamamıştır: miktar bilinmiyor
                        "kalan_olculemedi": (dol["doluluk"] is None and t["kaynak"] == "bolme"
                                             and t["sinif"] is not None),
                        "yemek_piksel": yemek_px,
                        "esik": round(seg["esikler"][bolme], 2),
                        **dol}
    return {"bolmeler": sonuc, "tespit": tespit, "ara": ara, "homografi": M, "olcek": olcek}


# --------------------------------------------------------------------------
# Aynı tepsinin birden fazla fotoğrafı
# --------------------------------------------------------------------------
def tepsileri_birlestir(bolme_sonuclari):
    """Aynı tepsinin farklı açılardan çekilmiş fotoğraflarının sonuçlarını birleştirir.

    bolme_sonuclari: [analiz_et(...)["bolmeler"], ...]
    Her bölmede kalan yüzde fotoğrafların medyanıdır; doluluk seviyesi ve diğer alanlar medyana en yakın
    fotoğraftan alınır (seviye ile yüzde tutarlı kalsın). Yemek, fotoğrafların çoğunun söylediği yemektir
    (eşitlikte medyan fotoğrafınki). Açı ve ışık değiştikçe bölütmenin bulduğu alan ve modelin kararı
    oynar; tek fotoğrafa göre daha kararlı bir sonuç verir.
    Eklenen alanlar: "foto_sayisi", "kalan_degerleri" (fotoğraf başına), "kalan_aralik" (en düşük, en yüksek).
    """
    if len(bolme_sonuclari) == 1:
        return {b: {**s, "foto_sayisi": 1, "kalan_degerleri": [s["kalan_yuzde"]],
                    "kalan_aralik": (s["kalan_yuzde"], s["kalan_yuzde"])}
                for b, s in bolme_sonuclari[0].items()}
    sonuc = {}
    for b in bolme_sonuclari[0]:
        hepsi = [r[b] for r in bolme_sonuclari if b in r]
        degerler = [float(s["kalan_yuzde"]) for s in hepsi]
        medyan = float(np.median(degerler))
        orta = min(hepsi, key=lambda s: abs(float(s["kalan_yuzde"]) - medyan))
        oylar = {}
        for s in hepsi:
            oylar[s["sinif"]] = oylar.get(s["sinif"], 0) + 1
        en_cok = max(oylar.values())
        adaylar = [c for c, n in oylar.items() if n == en_cok]
        sinif = orta["sinif"] if orta["sinif"] in adaylar else adaylar[0]
        sonuc[b] = {**orta, "sinif": sinif, "kalan_yuzde": round(medyan, 1), "foto_sayisi": len(hepsi),
                    "kalan_degerleri": [round(v, 1) for v in degerler],
                    "kalan_aralik": (round(min(degerler), 1), round(max(degerler), 1))}
    return sonuc
