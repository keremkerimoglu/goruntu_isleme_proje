"""Streamlit arayüzü: tahmin, günlük analiz, gün simülasyonu, algoritma karşılaştırma.

Çalıştırma (proje kök klasöründen):
    streamlit run src/app.py
Telefondan erişim için README'deki "Telefondan erişim" bölümüne bakın.
"""
import hashlib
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
from src.analiz import gunluk_analiz  # noqa: E402
from src.classify import izinli_siniflar  # noqa: E402
from src.doluluk import DOLULUK_MODELI  # noqa: E402
from src.doluluk import model_yukle as doluluk_modeli_yukle  # noqa: E402
from src.karsilastirma import karsilastir  # noqa: E402
from src.pipeline import analiz_et, bolmeleri_tani, siniflandirici_hazirla  # noqa: E402
from src.preprocess import on_isle  # noqa: E402
from src.segment import duvar_maskesi, kalan_oranlari, maskeleri_ciz, yemek_segmentasyonu  # noqa: E402
from src.simulate import tepsi_uret  # noqa: E402
from src.tray_template import bolmeleri_ciz, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MENU_DURUMU_METNI, MODEL_YOLU, model_yukle, yemek_kirpimi  # noqa: E402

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
    return siniflandirici_hazirla(siniflar, grup=grup, k=k)


@st.cache_resource(show_spinner="YOLO modeli yükleniyor...")
def yolo_modeli(_degisim_zamani):
    """Model dosyası değişince (yeniden eğitim) önbellek yenilenir."""
    return model_yukle()


@st.cache_resource(show_spinner="Doluluk modeli yükleniyor...")
def doluluk_modeli(_degisim_zamani):
    return doluluk_modeli_yukle()


@st.cache_resource
def sabitler():
    return bolmeleri_yukle(), sablonu_yukle(), sablonu_yukle(renkli=True), duvar_maskesi()


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr


def dosyadan_goruntu(dosya):
    return cv2.imdecode(np.frombuffer(dosya.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def ad(sinif):
    return adlar.get(sinif, sinif) if sinif else "—"


def menu_kontrol_metni(s):
    durum = s.get("menu_durumu")
    if durum == "menude_yok":
        return f"⚠️ YOLO \"{ad(s['yolo_tahmin'])}\" gördü; menüde yok, menüden en yakını seçildi"
    if durum == "menude_yok_uyari":
        oneri = f" (menüde en olası: {ad(s['menu_onerisi'])})" if s.get("menu_onerisi") else ""
        return f"⚠️ Menüde yok{oneri}"
    if durum == "dogrulandi" and s.get("yontem") == "yolo":
        return "✅ YOLO tahmini menüyle uyuşuyor"
    return MENU_DURUMU_METNI.get(durum, "")


# --------------------------------------------------------------------------
# Kenar çubuğu: tarih, menü, ayarlar
# --------------------------------------------------------------------------
baglanti = db()
adlar = menu_mod.sinif_adlari(baglanti)
tarihler = menu_mod.menulu_tarihler(baglanti)
model_var = MODEL_YOLU.exists()

with st.sidebar:
    st.header("Gün ve menü")
    varsayilan = tarihler.index("2026-12-10") if "2026-12-10" in tarihler else 0
    tarih = st.selectbox("Tarih", tarihler, index=varsayilan)
    gunun = menu_mod.gunun_menusu(baglanti, tarih)
    st.dataframe(pd.DataFrame([{"Yemek": m["ad"], "Kategori": m["kategori"]} for m in gunun]), hide_index=True)

    st.header("Tanıma")
    yontemler = ["YOLO", "k-NN"] if model_var else ["k-NN"]
    yontem = st.radio("Yöntem", yontemler, horizontal=True,
                      help="YOLO ana yöntem; k-NN (kendi kodumuz) her sonuçta karşılaştırma olarak da hesaplanır.")
    if not model_var:
        st.caption(f"YOLO modeli yok ({MODEL_YOLU.relative_to(KOK)}). Eğitim: `python tools/yolo_egit.py`")
    menu_kisiti = st.checkbox(
        "Menü kısıtı (yalnızca günün yemekleri)", value=False,
        help="Kapalıyken model bütün yemekler arasından seçer; menü yalnızca uyarı için kullanılır. "
             "Menü yanlış olabilir (10 Aralık: menüde ıspanak, tepside taze fasulye). Yalnızca son çare.")
    bolme_ipucu = st.checkbox(
        "Bölme ipucu (bölmeye uygun kategori)", value=False, disabled=not menu_kisiti,
        help="Yalnızca menü kısıtıyla çalışır. Bu yemekhanede çorba bazen ana yemek bölmesinde, "
             "kuru fasulye çorba bölmesinde veriliyor; bu yüzden kapalı.")
    with st.expander("k-NN ayarları"):
        grup = st.selectbox("Öznitelikler", ["renk+doku", "renk", "doku"])
        k = st.slider("k (komşu sayısı)", 1, 15, 5, step=2)

knn, ref = siniflandirici(grup, k)
yolo = yolo_modeli(MODEL_YOLU.stat().st_mtime if model_var else 0) if yontem == "YOLO" else None
if yontem == "YOLO" and yolo is None:
    st.sidebar.error("YOLO modeli yüklenemedi (onnxruntime kurulu mu?). k-NN kullanılıyor.")
bilgi, sablon_gri, sablon_renkli, duvar = sabitler()
acik_renkli = ref.acik_renkliler()
gunun_siniflari = {m["sinif"] for m in gunun if m["kategori"] != "icecek"}
if yolo is not None:
    bilinmeyen = sorted(gunun_siniflari - set(yolo.siniflar))
    if bilinmeyen:
        st.sidebar.warning("YOLO'nun tanımadığı yemekler (bunlarda k-NN kullanılır): "
                           + ", ".join(ad(s) for s in bilinmeyen))
prosedurel = sorted(s for s, kaynak in ref.kaynak.items() if kaynak == "prosedurel" and s in gunun_siniflari)
if prosedurel:
    st.sidebar.warning("k-NN için referans görseli olmayan yemekler (test dokusu kullanılıyor): "
                       + ", ".join(ad(s) for s in prosedurel))

st.title("🍽️ Tabldot Yemek İsrafı Analizi")
sekme_tahmin, sekme_gun, sekme_sim, sekme_alg = st.tabs(
    ["Tahmin", "Günlük analiz", "Gün simülasyonu", "Algoritma karşılaştırma"])


# --------------------------------------------------------------------------
# 1) Tahmin ekranı
# --------------------------------------------------------------------------
with sekme_tahmin:
    st.caption("Tepsi çöpe dökülmeden hemen önce, üstten ve tepsinin tamamı kadrajda olacak şekilde çekilmeli.")
    sol, sag = st.columns([1, 1])
    with sol:
        yuklenen = st.file_uploader("Tepsi fotoğrafı yükle", type=["jpg", "jpeg", "png", "webp"])
    with sag:
        kamera = st.camera_input("veya kamerayla çek") if st.toggle("Kamerayı aç") else None
    kaynak = kamera or yuklenen

    if kaynak is not None:
        veri = kaynak.getvalue()
        anahtar = hashlib.md5(veri).hexdigest() + f"|{tarih}|{yontem}|{grup}|{k}|{menu_kisiti}|{bolme_ipucu}"
        if st.session_state.get("son_anahtar") != anahtar:      # aynı fotoğraf için yeniden hesaplama
            goruntu = dosyadan_goruntu(kaynak)
            t0 = time.time()
            try:
                with st.spinner("Tepsi bulunuyor ve analiz ediliyor..."):
                    r = analiz_et(goruntu, gunun, knn, grup=grup, menu_kisiti=menu_kisiti,
                                  bolme_ipucu=bolme_ipucu, ay_menusu=None, bilgi=bilgi, sablon=sablon_gri,
                                  acik_renkli_siniflar=acik_renkli, yolo=yolo,
                                  doluluk_modeli=doluluk_modeli(DOLULUK_MODELI.stat().st_mtime
                                                                if DOLULUK_MODELI.exists() else 0))
            except ValueError as e:
                st.error(f"Tepsi bulunamadı: {e}. Tepsinin tamamı kadrajda olacak şekilde, üstten çekin.")
                st.stop()
            st.session_state.update(son_anahtar=anahtar, son_sonuc=r, son_goruntu=goruntu,
                                    son_sure=time.time() - t0, son_duz=r["ara"]["duzeltilmis"],
                                    son_uzaklik=r["ara"]["uzaklik"])
        r, goruntu = st.session_state["son_sonuc"], st.session_state["son_goruntu"]
        st.caption(f"Analiz süresi: {st.session_state['son_sure']:.1f} sn · tanıma: {yontem} · tespit: "
                   f"{r['tespit'].get('tespit', {}).get('kazanan_kaynak', 'elle köşe')}")

        satirlar = []
        for bolme, s in r["bolmeler"].items():
            satir = {"Bölme": BOLME_ADLARI.get(bolme, bolme),
                     "Yemek": (ad(s["sinif"]) + (" (bölmenin tamamından; miktar ölçülemedi)"
                                                 if s.get("kalan_olculemedi") else "")) if s["sinif"]
                     else ("— (boş)" if s.get("model_bos_dedi") else "— (boş / tanınamadı)"),
                     "Durum": s.get("doluluk_adi") or "—",
                     "Menü kontrolü": menu_kontrol_metni(s),
                     "Dolu %": None if s.get("kalan_olculemedi") else s["kalan_yuzde"],
                     "Boş %": None if s.get("kalan_olculemedi") else round(100 - s["kalan_yuzde"], 1),
                     "Güven": s["guven"]}
            if yolo is not None:
                satir["k-NN (kıyas)"] = ad(s["knn_sinif"])
            satirlar.append(satir)
        st.subheader("Sonuç")
        st.caption("Durum: doluluk modeli bölmenin tamamına bakar (hiç yenmemiş / az yenmiş / bitmiş). "
                   "Dolu %: bölütmenin bulduğu yemek alanı; açık renkli yemeklerde (çorba, pilav, yoğurt) "
                   "düşük ya da ölçülemez çıkabilir.")
        st.dataframe(pd.DataFrame(satirlar), hide_index=True,
                     column_config={"Dolu %": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                             format="%.0f%%")})
        kayitli = st.session_state.setdefault("kaydedilenler", set())
        if anahtar in kayitli:
            st.success("Bu tepsi kaydedildi.")
        elif st.button("Sonucu kaydet (günlük analize eklenir)", type="primary"):
            no = menu_mod.sonuc_kaydet(baglanti, tarih, getattr(kaynak, "name", "kamera"), r["bolmeler"])
            kayitli.add(anahtar)
            st.success(f"Tepsi #{no} kaydedildi. {tarih} için kayıtlı tepsi: "
                       f"{len(menu_mod.gunun_tepsileri(baglanti, tarih))}")

        st.subheader("Ara adımlar")
        orj = goruntu.copy()
        koseler = np.int32(r["tespit"]["koseler_orijinal"])
        cv2.polylines(orj, [koseler], True, (0, 255, 0), max(3, orj.shape[1] // 300))
        cv2.circle(orj, tuple(int(v) for v in koseler[0]), max(8, orj.shape[1] // 100), (0, 0, 255), -1)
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
        kirpimlar = [(b, yemek_kirpimi(ara["on_beyaz_dengesi"], m)) for b, m in ara["maskeler"].items()]
        kirpimlar = [(b, kp) for b, kp in kirpimlar if kp is not None]
        if kirpimlar:
            st.caption("7. Tanımaya giden yemek kırpımları")
            sutunlar = st.columns(len(kirpimlar))
            for sutun, (b, kp) in zip(sutunlar, kirpimlar):
                s = r["bolmeler"][b]
                ek = f" · YOLO: {ad(s['yolo_tahmin'])} %{100 * s['yolo_guven']:.0f}" if s.get("yolo_tahmin") else ""
                sutun.image(rgb(kp), caption=f"{BOLME_ADLARI[b]}{ek}")
        with st.expander("Ayrıntılar (olasılıklar / oylar, eşikler, tespit raporu)"):
            st.json({"bolmeler": r["bolmeler"],
                     "tespit": {k_: v for k_, v in r["tespit"].items() if k_ != "koseler"}})


# --------------------------------------------------------------------------
# 2) Günlük analiz
# --------------------------------------------------------------------------
def analiz_goster(a, baslik_eki=""):
    """gunluk_analiz çıktısını metrikler, özet, tablo ve grafikle gösterir."""
    if not a["yemekler"]:
        st.info(a["ozet"])
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Analiz edilen tepsi", a["n_tepsi"])
    m2.metric("Servis (kişi)", a["servis_sayisi"])
    m3.metric("Çöpe giden", f"{a['toplam']['cope_giden_kg']:.0f} kg")
    m4.metric("İsraf oranı", f"%{a['toplam']['israf_orani_yuzde']:.0f}")
    st.info(a["ozet"])
    df = pd.DataFrame([{
        "Yemek": y["ad"],
        "Porsiyon başına kalan %": y["ortalama_kalan_yuzde"],
        "± (%95)": y["guven_araligi_yuzde"],
        "Çöpe giden porsiyon": round(y["cope_giden_porsiyon"]),
        "Çöpe giden kg": y["cope_giden_kg"],
        "Servis kg": y["servis_kg"],
        "Gramaj (g)": y["gramaj_g"],
        "Tamamen yenen tepsi %": y["bos_tepsi_orani"],
    } for y in a["yemekler"]])
    g1, g2 = st.columns(2)
    g1.caption(f"Çöpe giden miktar (kg){baslik_eki}")
    g1.bar_chart(df.set_index("Yemek")["Çöpe giden kg"])
    g2.caption(f"Porsiyon başına kalan (%){baslik_eki}")
    g2.bar_chart(df.set_index("Yemek")["Porsiyon başına kalan %"])
    st.dataframe(df, hide_index=True)


with sekme_gun:
    tepsiler = menu_mod.gunun_tepsileri(baglanti, tarih)
    kayitli_servis = menu_mod.servis_sayisi_oku(baglanti, tarih)
    st.write(f"**{tarih}** için kaydedilmiş tepsi: **{len(tepsiler)}**. Her tepsi bir kişi sayılır; "
             "test için servis sayısı elle de girilebilir (sonuçlar o sayıya genellenir).")
    elle = st.checkbox("Servis sayısını elle gir", value=kayitli_servis is not None)
    if elle:
        sayi = st.number_input("O gün yemek verilen kişi sayısı", min_value=1, step=100,
                               value=int(kayitli_servis or 3000))
        if sayi != kayitli_servis:
            menu_mod.servis_sayisi_yaz(baglanti, tarih, int(sayi))
        servis = int(sayi)
    else:
        if kayitli_servis is not None:
            menu_mod.servis_sayisi_yaz(baglanti, tarih, None)
        servis = None
    analiz_goster(gunluk_analiz(tepsiler, gunun, servis, adlar=adlar))
    st.caption("Porsiyon gramajları: data/menu/gramajlar.json (varsayılan değerler; yemekhaneden alınıp güncellenmeli).")
    with st.expander("Bu günün kayıtlarını sil"):
        if st.checkbox(f"{tarih} için kaydedilmiş {len(tepsiler)} tepsinin tamamını silmek istiyorum"):
            if st.button("Kayıtları sil"):
                menu_mod.gunun_sonuclarini_sil(baglanti, tarih)
                st.session_state["kaydedilenler"] = set()
                st.rerun()


# --------------------------------------------------------------------------
# 3) Gün simülasyonu
# --------------------------------------------------------------------------
def hizli_analiz(duz, gunun_menusu):
    """Sentetik tepsiyi perspektif adımı olmadan analiz eder (yalnızca segmentasyon + tanıma)."""
    _, adimlar = on_isle(duz, maske=duvar)
    wb = adimlar["beyaz_dengesi"]
    izinli = {b: izinli_siniflar(b, gunun_menusu if menu_kisiti else None, bolme_ipucu) for b in BOLME_ADLARI}
    acik = [b for b, s in izinli.items() if s is None or set(s) & acik_renkli]
    gunun_set = {m["sinif"] for m in gunun_menusu if m["kategori"] != "icecek"}
    seg = yemek_segmentasyonu(wb, bilgi, acik_renkli=acik)
    tanima = bolmeleri_tani(wb, seg["maskeler"], izinli, knn, grup, yolo, gunun=gunun_set, bilgi=bilgi)
    for b, t in tanima.items():
        if t["model_bos_dedi"]:
            seg["maskeler"][b][:] = 0
    oran = kalan_oranlari(seg["maskeler"], bilgi, yemekler={b: t["sinif"] for b, t in tanima.items() if t["sinif"]})
    return {b: {**t, "kalan_yuzde": oran[b]["kalan_yuzde"]} for b, t in tanima.items()}


with sekme_sim:
    st.write("Günün menüsüyle sentetik tepsiler üretilir, her biri analiz edilir ve günlük analiz çıkarılır. "
             "Sentetik veride gerçek değerler bilindiği için tahmin ile gerçek yan yana gösterilir.")
    a1, a2, a3, a4 = st.columns(4)
    adet = a1.number_input("Tepsi sayısı", 10, 500, 100, step=10)
    sim_servis = a2.number_input("Servis sayısı (genelleme)", 0, 100000, 3000, step=100,
                                 help="0: tepsi sayısı kullanılır")
    tohum = a3.number_input("Rastgelelik tohumu", 0, 9999, 0)
    tam_hat = a4.checkbox("Tam hat (yavaş)", value=False,
                          help="Fotoğraf + tepsi tespiti dahil; kapalıyken perspektif adımı atlanır (~10 kat hızlı).")
    if st.button("Simülasyonu çalıştır", type="primary"):
        rng = np.random.default_rng(int(tohum))
        ilerleme = st.progress(0.0, text="Başlıyor...")
        kayitlar, ornekler, tah_tepsi, ger_tepsi = [], [], [], []
        for i in range(int(adet)):
            foto, duz, _, gercek = tepsi_uret(gunun, rng, sablon_renkli, bilgi)
            if tam_hat:
                tahmin = analiz_et(foto, gunun, knn, grup=grup, menu_kisiti=menu_kisiti, bolme_ipucu=bolme_ipucu,
                                   ay_menusu=None, bilgi=bilgi, sablon=sablon_gri,
                                   acik_renkli_siniflar=acik_renkli, yolo=yolo)["bolmeler"]
            else:
                tahmin = hizli_analiz(duz, gunun)
            tah_tepsi.append({b: {"sinif": t["sinif"], "kalan_yuzde": t["kalan_yuzde"]} for b, t in tahmin.items()})
            ger_tepsi.append({b: {"sinif": g["sinif"], "kalan_yuzde": g["kalan_yuzde"]}
                              for b, g in gercek["bolmeler"].items()})
            for b in tahmin:
                g = gercek["bolmeler"][b]
                kayitlar.append({"gercek_sinif": g["sinif"], "tahmin_sinif": tahmin[b]["sinif"],
                                 "knn_sinif": tahmin[b].get("knn_sinif"),
                                 "gercek_kalan": g["kalan_yuzde"], "tahmin_kalan": tahmin[b]["kalan_yuzde"]})
            if i < 4:
                ornekler.append(foto)
            ilerleme.progress((i + 1) / adet, text=f"{i + 1}/{adet} tepsi")
        st.session_state.update(sim_df=pd.DataFrame(kayitlar), sim_ornek=ornekler,
                                sim_tah=tah_tepsi, sim_ger=ger_tepsi)

    if "sim_df" in st.session_state:
        df = st.session_state["sim_df"]
        st.image([rgb(f) for f in st.session_state["sim_ornek"]], width=220)
        servis = int(sim_servis) or None
        a_tah = gunluk_analiz(st.session_state["sim_tah"], gunun, servis, adlar=adlar)
        a_ger = gunluk_analiz(st.session_state["sim_ger"], gunun, servis, adlar=adlar)
        dolu = df[df.gercek_sinif.notna() & df.tahmin_sinif.notna()]
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Tanıma doğruluğu ({yontem})", f"%{100 * (dolu.gercek_sinif == dolu.tahmin_sinif).mean():.1f}")
        if yolo is not None:
            m2.metric("k-NN doğruluğu (kıyas)", f"%{100 * (dolu.gercek_sinif == dolu.knn_sinif).mean():.1f}")
        m3.metric("Kalan oran hatası (MAE)", f"{(df.tahmin_kalan - df.gercek_kalan).abs().mean():.1f} puan")
        st.subheader("Günlük analiz (tahmin)")
        analiz_goster(a_tah)
        st.subheader("Tahmin ile gerçek")
        gercek_y = {y["sinif"]: y for y in a_ger["yemekler"]}
        st.dataframe(pd.DataFrame([{
            "Yemek": y["ad"],
            "Kalan % (tahmin)": y["ortalama_kalan_yuzde"],
            "Kalan % (gerçek)": gercek_y[y["sinif"]]["ortalama_kalan_yuzde"],
            "Çöpe giden kg (tahmin)": y["cope_giden_kg"],
            "Çöpe giden kg (gerçek)": gercek_y[y["sinif"]]["cope_giden_kg"],
        } for y in a_tah["yemekler"]]), hide_index=True)
        if st.button("Simülasyon tepsilerini bu güne kaydet (Günlük analiz sekmesinde görünür)"):
            for t in st.session_state["sim_tah"]:
                menu_mod.sonuc_kaydet(baglanti, tarih, "simulasyon", t)
            st.success(f"{len(st.session_state['sim_tah'])} tepsi {tarih} tarihine kaydedildi.")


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
        for ad_, (bizim, kutuphane) in gorseller.items():
            b1, b2 = st.columns(2)
            b1.image(rgb(bizim), caption=f"{ad_} — bizim")
            b2.image(rgb(kutuphane), caption=f"{ad_} — kütüphane")
