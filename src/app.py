"""Streamlit arayüzü: tahmin ekranı, gün simülasyonu, israf grafiği, algoritma karşılaştırma.

Çalıştırma (proje kök klasöründen):
    streamlit run src/app.py
Telefondan erişim için README'deki "Telefondan erişim" bölümüne bakın.
"""
import sys
import time
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:          # streamlit betiği src/ içinden çalıştırır
    sys.path.insert(0, str(KOK))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import menu as menu_mod  # noqa: E402
from src.classify import ana_bolmeleri_ayir, izinli_siniflar  # noqa: E402
from src.features import oznitelik_vektoru  # noqa: E402
from src.karsilastirma import karsilastir  # noqa: E402
from src.pipeline import analiz_et, siniflandirici_hazirla  # noqa: E402
from src.preprocess import on_isle  # noqa: E402
from src.segment import (duvar_maskesi, kalan_oranlari, maskeleri_ciz,  # noqa: E402
                         yemek_segmentasyonu)
from src.simulate import tepsi_uret  # noqa: E402
from src.tray_template import bolmeleri_ciz, bolmeleri_yukle, sablonu_yukle  # noqa: E402

BOLME_ADLARI = {"corba": "Çorba", "tatli_yogurt": "Tatlı / yoğurt",
                "ana_yemek_1": "Ana bölme 1", "ana_yemek_2": "Ana bölme 2"}

st.set_page_config(page_title="Tabldot İsraf Analizi", page_icon="🍽️", layout="wide")


# --------------------------------------------------------------------------
# Önbellekli kaynaklar
# --------------------------------------------------------------------------
def db():
    """Her çalıştırmada yeni bağlantı (SQLite bağlantısı iş parçacıkları arasında paylaşılamaz)."""
    baglanti = menu_mod.baglan()
    if not menu_mod.menulu_tarihler(baglanti):
        for csv_yolu in sorted((KOK / "data" / "menu").glob("*.csv")):
            menu_mod.csv_yukle(baglanti, csv_yolu)
    return baglanti


@st.cache_resource(show_spinner="Referans öznitelikleri hazırlanıyor...")
def siniflandirici(grup, k):
    siniflar = menu_mod.tum_siniflar(db())
    knn, ref = siniflandirici_hazirla(siniflar, grup=grup, k=k)
    return knn, ref


@st.cache_resource
def sabitler():
    return bolmeleri_yukle(), sablonu_yukle(), sablonu_yukle(renkli=True), duvar_maskesi()


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr


def dosyadan_goruntu(dosya):
    veri = np.frombuffer(dosya.getvalue(), np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


# --------------------------------------------------------------------------
# Kenar çubuğu: tarih, menü, ayarlar
# --------------------------------------------------------------------------
baglanti = db()
adlar = menu_mod.sinif_adlari(baglanti)
tarihler = menu_mod.menulu_tarihler(baglanti)

with st.sidebar:
    st.header("Gün ve menü")
    varsayilan = tarihler.index("2026-12-10") if "2026-12-10" in tarihler else 0
    tarih = st.selectbox("Tarih", tarihler, index=varsayilan)
    gunun = menu_mod.gunun_menusu(baglanti, tarih)
    st.dataframe(pd.DataFrame([{"Yemek": m["ad"], "Kategori": m["kategori"]} for m in gunun]),
                 hide_index=True)

    st.header("Ayarlar")
    grup = st.selectbox("Öznitelikler", ["renk+doku", "renk", "doku"])
    k = st.slider("k (komşu sayısı)", 1, 15, 5, step=2)
    menu_kisiti = st.checkbox("Menü kısıtı (yalnızca günün yemekleri)", value=True)
    bolme_ipucu = st.checkbox("Bölme ipucu (bölmeye uygun kategori)", value=True)

knn, ref = siniflandirici(grup, k)
bilgi, sablon_gri, sablon_renkli, duvar = sabitler()
ay = menu_mod.ay_menusu(baglanti)
acik_renkli = ref.acik_renkliler()
prosedurel = sorted(s for s, kaynak in ref.kaynak.items() if kaynak == "prosedurel"
                    and s in {m["sinif"] for m in gunun})
if prosedurel:
    st.sidebar.warning("Referans görseli olmayan yemekler (test dokusu kullanılıyor): "
                       + ", ".join(adlar.get(s, s) for s in prosedurel))

st.title("🍽️ Tabldot Yemek İsrafı Analizi")
sekme_tahmin, sekme_sim, sekme_grafik, sekme_alg = st.tabs(
    ["Tahmin", "Gün simülasyonu", "İsraf grafiği", "Algoritma karşılaştırma"])


# --------------------------------------------------------------------------
# 1) Tahmin ekranı
# --------------------------------------------------------------------------
with sekme_tahmin:
    sol, sag = st.columns([1, 1])
    with sol:
        yuklenen = st.file_uploader("Tepsi fotoğrafı yükle", type=["jpg", "jpeg", "png", "webp"])
    with sag:
        kamera = st.camera_input("veya kamerayla çek") if st.toggle("Kamerayı aç") else None
    kaynak = kamera or yuklenen

    if kaynak is not None:
        goruntu = dosyadan_goruntu(kaynak)
        t0 = time.time()
        try:
            with st.spinner("Tepsi bulunuyor ve analiz ediliyor..."):
                r = analiz_et(goruntu, gunun, knn, grup=grup, menu_kisiti=menu_kisiti,
                              bolme_ipucu=bolme_ipucu, ay_menusu=ay, bilgi=bilgi, sablon=sablon_gri,
                              acik_renkli_siniflar=acik_renkli)
        except ValueError as e:
            st.error(f"Tepsi bulunamadı: {e}. Tepsinin tamamı kadrajda olacak şekilde, üstten çekin.")
            st.stop()
        st.session_state["son_duz"] = r["ara"]["duzeltilmis"]
        st.session_state["son_uzaklik"] = r["ara"]["uzaklik"]
        st.caption(f"Analiz süresi: {time.time() - t0:.1f} sn · tespit: "
                   f"{r['tespit'].get('tespit', {}).get('kazanan_kaynak', 'elle köşe')}")

        # Sonuç tablosu
        satirlar = []
        for bolme, s in r["bolmeler"].items():
            satirlar.append({"Bölme": BOLME_ADLARI.get(bolme, bolme),
                             "Yemek": adlar.get(s["sinif"], "—") if s["sinif"] else "— (boş / tanınamadı)",
                             "Kalan %": s["kalan_yuzde"],
                             "Güven": s["guven"]})
        st.subheader("Sonuç")
        st.dataframe(pd.DataFrame(satirlar), hide_index=True,
                     column_config={"Kalan %": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                              format="%.0f%%")})
        if st.button("Sonucu kaydet (israf grafiğine eklenir)"):
            menu_mod.sonuc_kaydet(baglanti, tarih, getattr(kaynak, "name", "kamera"), r["bolmeler"])
            st.success("Kaydedildi.")

        # Ara adımlar
        st.subheader("Ara adımlar")
        orj = goruntu.copy()
        koseler = np.int32(r["tespit"]["koseler_orijinal"])
        cv2.polylines(orj, [koseler], True, (0, 255, 0), max(3, orj.shape[1] // 300))
        cv2.circle(orj, tuple(koseler[0]), max(8, orj.shape[1] // 100), (0, 0, 255), -1)  # şablonun sol-üstü
        ara = r["ara"]
        c1, c2, c3 = st.columns(3)
        c1.image(rgb(orj), caption="1. Orijinal + bulunan tepsi (kırmızı: şablonun sol-üst köşesi)")
        c2.image(rgb(ara["duzeltilmis"]), caption="2. Perspektif düzeltme (1200×800)")
        c3.image(rgb(ara["on_beyaz_dengesi"]), caption="3. Gauss + gray-world beyaz dengesi")
        c4, c5, c6 = st.columns(3)
        c4.image(rgb(bolmeleri_ciz(ara["duzeltilmis"], bilgi)), caption="4. Bölme maskeleri")
        c5.image(cv2.applyColorMap(ara["uzaklik"], cv2.COLORMAP_INFERNO)[:, :, ::-1],
                 caption="5. Çelikten renk uzaklığı (Lab)")
        c6.image(rgb(maskeleri_ciz(ara["duzeltilmis"], ara["maskeler"])),
                 caption="6. Yemek maskeleri (Otsu + açma/kapama)")
        with st.expander("Ayrıntılar (k-NN oyları, eşikler, tespit raporu)"):
            st.json({"bolmeler": {b: {k_: v for k_, v in s.items()} for b, s in r["bolmeler"].items()},
                     "tespit": {k_: v for k_, v in r["tespit"].items() if k_ != "koseler"}})


# --------------------------------------------------------------------------
# 2) Gün simülasyonu
# --------------------------------------------------------------------------
def hizli_analiz(duz, gunun_menusu):
    """Sentetik tepsiyi perspektif adımı olmadan analiz eder (yalnızca segmentasyon + tanıma)."""
    _, adimlar = on_isle(duz, maske=duvar)
    wb = adimlar["beyaz_dengesi"]
    izinli = {b: izinli_siniflar(b, gunun_menusu if menu_kisiti else ay, bolme_ipucu)
              for b in BOLME_ADLARI}
    acik = [b for b, s in izinli.items() if s and set(s) & acik_renkli]
    seg = yemek_segmentasyonu(wb, bilgi, acik_renkli=acik)
    tahmin, oylar = {}, {}
    for b, m in seg["maskeler"].items():
        if (m > 0).sum() < 200:
            aday = sorted(izinli[b] or [])
            tahmin[b], oylar[b] = (aday[0] if len(aday) == 1 else None), {}
            continue
        v = oznitelik_vektoru(wb, m, grup)
        oylar[b] = knn.oylar(v, izinli[b])
        tahmin[b] = knn.predict([v], izinli[b])[0]
    ana_bolmeleri_ayir(tahmin, oylar, izinli)
    oran = kalan_oranlari(seg["maskeler"], bilgi, yemekler={b: s for b, s in tahmin.items() if s})
    return {b: {"sinif": tahmin[b], "kalan_yuzde": oran[b]["kalan_yuzde"],
                "guven": oylar[b].get(tahmin[b]) if tahmin[b] else None} for b in seg["maskeler"]}


with sekme_sim:
    st.write("Günün menüsüyle sentetik tepsiler üretilir, her biri analiz edilir ve yemek bazında "
             "israf sıralaması çıkarılır. Sentetik veride gerçek değerler bilindiği için tahmin "
             "ile gerçek yan yana gösterilir.")
    a1, a2, a3 = st.columns(3)
    adet = a1.number_input("Tepsi sayısı", 10, 300, 100, step=10)
    tohum = a2.number_input("Rastgelelik tohumu", 0, 9999, 0)
    tam_hat = a3.checkbox("Tam hat (fotoğraf + tepsi tespiti, yavaş)", value=False,
                          help="Kapalıyken perspektif adımı atlanır; tepsi başına ~0.3 sn yerine ~3 sn sürer.")
    if st.button("Simülasyonu çalıştır", type="primary"):
        rng = np.random.default_rng(int(tohum))
        ilerleme = st.progress(0.0, text="Başlıyor...")
        kayitlar, ornekler = [], []
        for i in range(int(adet)):
            foto, duz, _, gercek = tepsi_uret(gunun, rng, sablon_renkli, bilgi)
            if tam_hat:
                tahmin = analiz_et(foto, gunun, knn, grup=grup, menu_kisiti=menu_kisiti, bolme_ipucu=bolme_ipucu,
                                   ay_menusu=ay, bilgi=bilgi, sablon=sablon_gri,
                                   acik_renkli_siniflar=acik_renkli)["bolmeler"]
            else:
                tahmin = hizli_analiz(duz, gunun)
            for b in tahmin:
                g = gercek["bolmeler"][b]
                kayitlar.append({"tepsi": i, "bolme": b, "gercek_sinif": g["sinif"], "gercek_kalan": g["kalan_yuzde"],
                                 "tahmin_sinif": tahmin[b]["sinif"], "tahmin_kalan": tahmin[b]["kalan_yuzde"]})
            if i < 4:
                ornekler.append(foto)
            ilerleme.progress((i + 1) / adet, text=f"{i + 1}/{adet} tepsi")
        df = pd.DataFrame(kayitlar)
        st.session_state["sim_df"] = df
        st.session_state["sim_ornek"] = ornekler

    if "sim_df" in st.session_state:
        df = st.session_state["sim_df"]
        st.image([rgb(f) for f in st.session_state["sim_ornek"]], width=220, caption=["örnek tepsi"] * len(st.session_state["sim_ornek"]))
        servis = df[df.gercek_sinif.notna()]
        dogru = (servis.gercek_sinif == servis.tahmin_sinif).mean()
        mae = (df.tahmin_kalan - df.gercek_kalan).abs().mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Tepsi", int(df.tepsi.nunique()))
        m2.metric("Tanıma doğruluğu", f"%{100 * dogru:.1f}")
        m3.metric("Kalan oran hatası (MAE)", f"{mae:.1f} puan")

        def ozet(sinif_sutunu, kalan_sutunu):
            t = df[df[sinif_sutunu].notna()].groupby(sinif_sutunu)[kalan_sutunu]
            return pd.DataFrame({"Çöpe giden porsiyon": t.sum() / 100, "Porsiyon başına %": t.mean()})
        tah, ger = ozet("tahmin_sinif", "tahmin_kalan"), ozet("gercek_sinif", "gercek_kalan")
        tablo = tah.join(ger, lsuffix=" (tahmin)", rsuffix=" (gerçek)", how="outer").fillna(0)
        tablo.index = [adlar.get(s, s) for s in tablo.index]
        tablo = tablo.sort_values("Çöpe giden porsiyon (tahmin)", ascending=False)
        st.subheader("En çok çöpe giden yemek")
        g1, g2 = st.columns(2)
        g1.caption("Mutlak miktar (porsiyon)")
        g1.bar_chart(tablo[["Çöpe giden porsiyon (tahmin)", "Çöpe giden porsiyon (gerçek)"]], stack=False)
        g2.caption("Servis edilen porsiyon başına kalan (%)")
        g2.bar_chart(tablo[["Porsiyon başına % (tahmin)", "Porsiyon başına % (gerçek)"]], stack=False)
        st.dataframe(tablo.round(1))


# --------------------------------------------------------------------------
# 3) Günlük israf grafiği (kaydedilmiş gerçek fotoğraf sonuçları)
# --------------------------------------------------------------------------
with sekme_grafik:
    satirlar = menu_mod.israf_ozeti(baglanti, tarih)
    if not satirlar:
        st.info(f"{tarih} için kayıtlı sonuç yok. Tahmin ekranında bir fotoğrafı analiz edip "
                "'Sonucu kaydet'e basın.")
    else:
        df = pd.DataFrame(satirlar, columns=["sinif", "Tepsi", "Çöpe giden porsiyon", "Porsiyon başına %"])
        df["Yemek"] = [adlar.get(s, s) for s in df.sinif]
        df = df.set_index("Yemek").drop(columns="sinif")
        st.subheader(f"{tarih} israf sıralaması ({int(df['Tepsi'].max())} tepsiye kadar)")
        h1, h2 = st.columns(2)
        h1.caption("Mutlak miktar (porsiyon)")
        h1.bar_chart(df["Çöpe giden porsiyon"])
        h2.caption("Servis edilen porsiyon başına kalan (%)")
        h2.bar_chart(df["Porsiyon başına %"])
        st.dataframe(df.round(2))


# --------------------------------------------------------------------------
# 4) Algoritma karşılaştırma
# --------------------------------------------------------------------------
with sekme_alg:
    st.write("Ekibin NumPy ile yazdığı algoritmalar, aynı girdide OpenCV / scikit-learn karşılıklarıyla "
             "karşılaştırılır. Girdi: son analiz edilen düzeltilmiş tepsi (yoksa boş tepsi şablonu).")
    duz = st.session_state.get("son_duz", sablon_renkli)
    uzaklik = st.session_state.get("son_uzaklik")
    if st.button("Karşılaştırmayı çalıştır"):
        satirlar, gorseller = karsilastir(duz, uzaklik)
        st.dataframe(pd.DataFrame([{
            "Algoritma": s["algoritma"], "Kütüphane karşılığı": s["karsilik"],
            "Uyum %": round(s["uyum_yuzde"], 3), "En büyük fark": s["en_buyuk_fark"],
            "Bizim (ms)": round(s["bizim_ms"], 1), "Kütüphane (ms)": round(s["kutuphane_ms"], 1),
            "Not": s.get("not", "")} for s in satirlar]), hide_index=True)
        for ad, (bizim, kutuphane) in gorseller.items():
            b1, b2 = st.columns(2)
            b1.image(rgb(bizim), caption=f"{ad} — bizim")
            b2.image(rgb(kutuphane), caption=f"{ad} — kütüphane")
