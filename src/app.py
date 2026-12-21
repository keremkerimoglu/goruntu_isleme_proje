"""Streamlit arayüzü: yemek tanıma, tepsi analizi, gün sonu raporu, doğruluk ve yöntem.

Bölümler (sayfanın üstünden seçilir):
    Tepsi analizi       tabldot tepsisi: bölmeler, yemekler, menü kontrolü, ne kadar kaldığı
    Gün sonu raporu     günün tepsileri: hangi yemek ne kadar sevildi, ne kadar israf edildi
    Yemek tanıma        tabldot şart değil: herhangi bir yemek fotoğrafında YOLO tahmini (108 yemek)
    Yöntem ve doğruluk  ölçülen sonuçlar, test ayrıntıları, yemek kapsamı, algoritma karşılaştırma,
                        gün simülasyonu, tanıma ayarları

Çalıştırma (proje kök klasöründen):
    streamlit run src/app.py
Telefondan erişim için README'deki "Telefondan erişim" bölümüne bakın.
"""
import hashlib
import json
import re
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
from src.kapi import KAPI_MODELI  # noqa: E402
from src.kapi import model_yukle as kapi_yukle  # noqa: E402
from src.kapsam import kapsam_ozeti, yemek_kapsami  # noqa: E402
from src.karsilastirma import karsilastir  # noqa: E402
from src.pipeline import analiz_et, bolmeleri_tani, siniflandirici_hazirla, tepsileri_birlestir  # noqa: E402
from src.preprocess import on_isle  # noqa: E402
from src.segment import duvar_maskesi, kalan_oranlari, maskeleri_ciz, yemek_segmentasyonu  # noqa: E402
from src.simulate import tepsi_uret  # noqa: E402
from src.tray_template import bolmeleri_ciz, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MENU_DURUMU_METNI, MODEL_YOLU, bolme_kirpimi, genel_tahmin, model_yukle  # noqa: E402

SAYFALAR = ["Tepsi analizi", "Gün sonu raporu", "Yemek tanıma", "Yöntem ve doğruluk"]
TEPSI, RAPOR, TANIMA, DOGRULUK = SAYFALAR
VARSAYILAN_AYAR = {"yontem": "YOLO", "menu_kisiti": False, "bolme_ipucu": False, "grup": "renk+doku", "k": 5}
BOLME_ADLARI = {"corba": "Çorba", "tatli_yogurt": "Tatlı / yoğurt",
                "ana_yemek_1": "Ana bölme 1", "ana_yemek_2": "Ana bölme 2"}
KALAN_YONTEMI_METNI = {"seviye": "doluluk seviyesi", "seviye+alan": "seviye + alan oranı",
                       "alan": "alan oranı (doluluk modeli yok)"}
# Renkler: çelik tepsi tonları ve yemekten gelen üç durum rengi. Aynı ölçek hem bölme durumunda
# (bitmiş / az yenmiş / hiç yenmemiş) hem beğenide (sevildi / orta / sevilmedi) kullanılır: yeşil = yendi.
RENK = {"zeytin": "#56702F", "hardal": "#B08A1A", "domates": "#B0412E", "grafit": "#1E2A30",
        "celik": "#6B7A82", "cizgi": "#C9D0D4", "zemin": "#F2F4F5"}
DURUM = {"bitmis": ("Bitmiş", RENK["zeytin"]), "kismen": ("Az yenmiş", RENK["hardal"]),
         "dolu": ("Hiç yenmemiş", RENK["domates"])}
BEGENI_RENK = {"Sevildi": RENK["zeytin"], "Orta": RENK["hardal"], "Sevilmedi": RENK["domates"]}
STIL = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@500;600&display=swap');
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], button, input, textarea, select {
  font-family: 'Barlow', 'Helvetica Neue', Arial, sans-serif;
}
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li { line-height: 1.55; }
h1, h2, h3, h4 {
  font-family: 'Barlow Semi Condensed', 'Barlow', sans-serif !important;
  font-weight: 600 !important; letter-spacing: -0.005em; color: #1E2A30;
}
h1 { font-size: 2.3rem !important; line-height: 1.1 !important; }
h2 { font-size: 1.6rem !important; }
h3 { font-size: 1.2rem !important; }
.block-container { max-width: 1120px; padding-top: 1.6rem; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.marka { font-family: 'Barlow Semi Condensed', sans-serif; font-weight: 600; font-size: 1.25rem; color: #1E2A30;
  margin: 0.2rem 0 0 0; }
div[role="radiogroup"][aria-label="Bölüm"] { gap: 1.4rem; }
.menu-satiri { color: #45555D; margin-top: -0.4rem; }
[data-testid="stSidebar"] h1 { font-size: 1.35rem !important; }
[data-testid="stMetricValue"] { font-family: 'Barlow Semi Condensed', sans-serif; font-variant-numeric: tabular-nums; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: #C9D0D4 !important; border-radius: 6px !important; background: #FFFFFF; }
.etiket { display: inline-block; padding: 1px 8px; border-radius: 3px; font-size: 0.86rem; font-weight: 500;
  border: 1px solid currentColor; }
.giris { font-size: 1.12rem; max-width: 34em; color: #33434B; }
.bolum { border-top: 2px solid #1E2A30; padding-top: 0.7rem; }
.bolum h3 { margin: 0 0 0.3rem 0; }
.bolum p { color: #45555D; min-height: 4.8em; }
.ornek-not { font-size: 0.92rem; color: #45555D; }
.sonuc-tablosu { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
.sonuc-tablosu td { padding: 0.45rem 0.6rem 0.45rem 0; border-bottom: 1px solid #C9D0D4; vertical-align: top; }
.sonuc-tablosu td.sayi { font-family: 'Barlow Semi Condensed', sans-serif; font-size: 1.25rem; font-weight: 600;
  white-space: nowrap; width: 5.5rem; }
.sonuc-tablosu td.aciklama { color: #6B7A82; font-size: 0.9rem; }
.tahmin-ad { font-family: 'Barlow Semi Condensed', sans-serif; font-size: 2rem; font-weight: 600; line-height: 1.1; }
.tahmin-olasilik { color: #6B7A82; }
</style>
"""
CIKTILAR = KOK / "ciktilar"
AKIS = """digraph {
  rankdir=TB; bgcolor="transparent"; nodesep=0.25; ranksep=0.28;
  node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#C9D0D4", fontcolor="#1E2A30",
        fontname="Helvetica", fontsize=11, margin="0.18,0.08"];
  edge [color="#6B7A82", arrowsize=0.6];
  foto [label="Tepsi fotoğrafı"];
  tespit [label="Tepsiyi bul, perspektifi düzelt"];
  on [label="Gauss süzgeci, beyaz dengesi"];
  bolut [label="Bölütme: çelikten renk uzaklığı,\\nOtsu, histerezis, morfoloji"];
  tani [label="Tanıma: YOLO, menüyle karşılaştırma"];
  dol [label="Ne kadar kaldı: doluluk modeli,\\nalan oranı, çorba kenar kontrolü"];
  gun [label="Gün sonu: beğeni ve israf", color="#56702F", penwidth=1.6];
  foto -> tespit -> on -> bolut; bolut -> tani; bolut -> dol; tani -> gun; dol -> gun;
}"""

st.set_page_config(page_title="Tabldot israf analizi", layout="wide")
st.markdown(STIL, unsafe_allow_html=True)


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


@st.cache_resource(show_spinner="Referans öznitelikleri hazırlanıyor (yalnızca ilk açılışta)...")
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


@st.cache_resource(show_spinner="Yemek / yemek değil modeli yükleniyor...")
def kapi_modeli(_degisim_zamani):
    return kapi_yukle()


@st.cache_resource
def sabitler():
    return bolmeleri_yukle(), sablonu_yukle(), sablonu_yukle(renkli=True), duvar_maskesi()


@st.cache_data
def kapsam():
    return yemek_kapsami()


def mtime(yol):
    return yol.stat().st_mtime if yol.exists() else 0


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr


def bayttan_goruntu(veri):
    return cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)


def ad(sinif):
    return adlar.get(sinif, sinif) if sinif else ""


def etiket(seviye):
    """Bölme durumu için renkli, kenarlıklı küçük etiket (HTML)."""
    if seviye not in DURUM:
        return ""
    yazi, renk = DURUM[seviye]
    return f'<span class="etiket" style="color:{renk}">{yazi}</span>'


def begeni_stili(df, sutun="Beğeni"):
    """Beğeni sütununu durum renkleriyle boyar (pandas Styler; jinja2 yoksa boyamadan döner)."""
    try:
        sty = df.style
    except (AttributeError, ImportError):
        return df
    boya = getattr(sty, "map", None) or sty.applymap
    return boya(lambda v: f"color: {BEGENI_RENK.get(v, RENK['grafit'])}; font-weight: 600", subset=[sutun])


def begeni_grafigi(df):
    """Yenen oran, yatay çubuk: renk beğeni, kesikli çizgiler %70 ve %90 eşikleri."""
    try:
        import altair as alt
    except ImportError:
        st.bar_chart(df.set_index("Yemek")["Yenen %"])
        return
    temel = alt.Chart(df).encode(y=alt.Y("Yemek:N", sort="-x", title=None))
    cubuk = temel.mark_bar(height=18).encode(
        x=alt.X("Yenen %:Q", scale=alt.Scale(domain=[0, 100]), title="Yenen oran (%)"),
        color=alt.Color("Beğeni:N", scale=alt.Scale(domain=list(BEGENI_RENK), range=list(BEGENI_RENK.values())),
                        legend=None),
        tooltip=["Yemek", "Yenen %", "Beğeni"])
    yazi = temel.mark_text(align="left", dx=4, color=RENK["grafit"]).encode(
        x="Yenen %:Q", text=alt.Text("Yenen %:Q", format=".0f"))
    esik = alt.Chart(pd.DataFrame({"x": [70, 90]})).mark_rule(strokeDash=[3, 3], color=RENK["celik"]).encode(x="x:Q")
    st.altair_chart((cubuk + yazi + esik).properties(height=34 * len(df) + 40), use_container_width=True)


def cubuk_grafigi(df, sutun, baslik, renk, ust=None):
    """Tek renkli yatay çubuk grafik (altair yoksa Streamlit'in kendi grafiği)."""
    try:
        import altair as alt
    except ImportError:
        st.caption(baslik)
        st.bar_chart(df.set_index("Yemek")[sutun])
        return
    olcek = alt.Scale(domain=[0, ust]) if ust else alt.Undefined
    temel = alt.Chart(df).encode(y=alt.Y("Yemek:N", sort="-x", title=None))
    grafik = temel.mark_bar(height=18, color=renk).encode(x=alt.X(f"{sutun}:Q", title=baslik, scale=olcek),
                                                          tooltip=["Yemek", sutun])
    yazi = temel.mark_text(align="left", dx=4, color=RENK["grafit"]).encode(
        x=f"{sutun}:Q", text=alt.Text(f"{sutun}:Q", format=".1f" if df[sutun].max() < 10 else ".0f"))
    st.altair_chart((grafik + yazi).properties(height=34 * len(df) + 40), use_container_width=True)


def json_oku(yol):
    try:
        return json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def gercek_tepsi_dogrulugu():
    """ciktilar/gercek_tepsi_testi.md: son modelin yemekli bölme doğruluğu ("%80.0 (44/55)") ve model adı."""
    yol = CIKTILAR / "gercek_tepsi_testi.md"
    if not yol.exists():
        return None
    metin = yol.read_text(encoding="utf-8").split("Yemek başına")[0]
    eslesmeler = re.findall(r"^\| (\S+) \| %([\d.]+) \((\d+)/(\d+)\)", metin, flags=re.M)
    return eslesmeler[-1] if eslesmeler else None


def md_goster(yol):
    """Markdown raporunu resim satırları olmadan gösterir (resimler ayrıca st.image ile)."""
    if Path(yol).exists():
        metin = Path(yol).read_text(encoding="utf-8")
        st.markdown("\n".join(s for s in metin.splitlines() if not s.startswith("![")))
    else:
        st.info(f"{Path(yol).relative_to(KOK)} henüz üretilmedi.")


def menu_kontrol_metni(s):
    durum = s.get("menu_durumu")
    if durum == "menude_yok":
        return f"Model {ad(s['yolo_tahmin'])} gördü; menüde yok, menüden en yakını seçildi"
    if durum == "menude_yok_uyari":
        oneri = f" (menüde en olası: {ad(s['menu_onerisi'])})" if s.get("menu_onerisi") else ""
        return f"Menüde yok{oneri}"
    if durum == "dogrulandi" and s.get("yontem") == "yolo":
        return "Menüyle uyuşuyor"
    return MENU_DURUMU_METNI.get(durum, "")


# --------------------------------------------------------------------------
# Kenar çubuğu
# --------------------------------------------------------------------------
baglanti = db()
adlar = menu_mod.sinif_adlari(baglanti)
tarihler = menu_mod.menulu_tarihler(baglanti)
model_var = MODEL_YOLU.exists()
bilgi, sablon_gri, sablon_renkli, duvar = sabitler()

ust1, ust2 = st.columns([1, 2.6])
ust1.markdown('<p class="marka">Tabldot israf analizi</p>', unsafe_allow_html=True)
with ust2:
    sayfa = st.radio("Bölüm", SAYFALAR, key="sayfa", horizontal=True, label_visibility="collapsed")
st.divider()

ayar = {**VARSAYILAN_AYAR, **st.session_state.get("ayar", {})}
yontem = ayar["yontem"] if model_var else "k-NN"
menu_kisiti, bolme_ipucu, grup, k = ayar["menu_kisiti"], ayar["bolme_ipucu"], ayar["grup"], ayar["k"]


def tarih_sec():
    """Sayfanın üstünde tarih seçimi; seçim sayfalar arasında korunur. Günün menüsünü de döndürür."""
    onceki = st.session_state.get("secili_tarih")
    varsayilan = tarihler.index(onceki) if onceki in tarihler else (
        tarihler.index("2026-12-14") if "2026-12-14" in tarihler else 0)
    sol, sag = st.columns([1, 3])
    secilen = sol.selectbox("Gün", tarihler, index=varsayilan)
    st.session_state["secili_tarih"] = secilen
    menu = menu_mod.gunun_menusu(baglanti, secilen)
    sag.markdown('<p style="margin-top:2.1rem" class="menu-satiri">Menü: '
                 + ", ".join(m["ad"] for m in menu) + "</p>", unsafe_allow_html=True)
    return secilen, menu


def modelleri_hazirla():
    """Tepsi analizi, rapor ve yöntem sayfalarının ortak modelleri (önbellekli)."""
    global knn, ref, yolo, acik_renkli
    knn, ref = siniflandirici(grup, k)
    yolo = yolo_modeli(mtime(MODEL_YOLU)) if yontem == "YOLO" else None
    if yontem == "YOLO" and yolo is None:
        st.error("YOLO modeli yüklenemedi (onnxruntime kurulu mu?). k-NN kullanılıyor.")
    acik_renkli = ref.acik_renkliler()


def gun_bilgisi(secilen, menu):
    global tarih, gunun, gunun_siniflari, knn_gercek
    tarih, gunun = secilen, menu
    gunun_siniflari = {m["sinif"] for m in gunun if m["kategori"] != "icecek"}
    knn_gercek = any(kaynak != "prosedurel" for s_, kaynak in ref.kaynak.items() if s_ in gunun_siniflari)


def tepsiyi_analiz_et(goruntu):
    """Seçili gün ve ayarlarla bir tepsi fotoğrafını analiz eder (ValueError: tepsi bulunamadı)."""
    return analiz_et(goruntu, gunun, knn, grup=grup, menu_kisiti=menu_kisiti,
                     bolme_ipucu=bolme_ipucu, ay_menusu=None, bilgi=bilgi, sablon=sablon_gri,
                     acik_renkli_siniflar=acik_renkli, yolo=yolo,
                     doluluk_modeli=doluluk_modeli(mtime(DOLULUK_MODELI)))


def ayarlar_bolumu():
    """Tanıma ayarları (yalnızca Yöntem ve doğruluk sayfasında; seçimler bütün sayfalarda geçerli)."""
    yeni = dict(ayar)
    yontemler = ["YOLO", "k-NN"] if model_var else ["k-NN"]
    a1, a2 = st.columns(2)
    yeni["yontem"] = a1.radio("Tanıma yöntemi", yontemler, horizontal=True,
                              index=yontemler.index(yontem) if yontem in yontemler else 0,
                              help="YOLO ana yöntem; k-NN (kendi kodumuz) karşılaştırma için.")
    yeni["menu_kisiti"] = a1.checkbox("Yalnızca günün menüsündeki yemekler arasından seç", value=menu_kisiti,
                                      help="Kapalıyken menü yalnızca uyarı için kullanılır; menü yanlış olabilir.")
    yeni["bolme_ipucu"] = a1.checkbox("Bölmeye uygun kategori ipucu", value=bolme_ipucu,
                                      disabled=not yeni["menu_kisiti"])
    gruplar = ["renk+doku", "renk", "doku"]
    yeni["grup"] = a2.selectbox("k-NN öznitelikleri", gruplar, index=gruplar.index(grup))
    yeni["k"] = a2.slider("k-NN komşu sayısı", 1, 15, k, step=2)
    if yeni != ayar:
        st.session_state["ayar"] = yeni
        st.rerun()


# --------------------------------------------------------------------------
# Yemek tanıma (tabldot dışı)
# --------------------------------------------------------------------------
def yemek_tanima_sayfasi():
    st.caption("Tabldot şart değil: tek bir yemeğin fotoğrafı yeterli.")
    model = yolo_modeli(mtime(MODEL_YOLU)) if model_var else None
    if model is None:
        st.error("YOLO modeli yok ya da yüklenemedi (models/yemek_yolo_cls.onnx, onnxruntime).")
        return
    sol, sag = st.columns([1, 1])
    with sol:
        yuklenen = st.file_uploader("Yemek fotoğrafı yükle", type=["jpg", "jpeg", "png", "webp"], key="genel_dosya")
    with sag:
        kamera = st.camera_input("veya kamerayla çek", key="genel_kamera") if st.toggle(
            "Kamerayı aç", key="genel_kamera_ac") else None
    kaynak = kamera or yuklenen
    if kaynak is None:
        st.info("Bir yemek fotoğrafı yükleyin. Fotoğrafta birden fazla yemek varsa (örneğin tabldot tepsisi) "
                "Tepsi analizi bölümünü kullanın.")
    else:
        goruntu = bayttan_goruntu(kaynak.getvalue())
        if goruntu is None:
            st.error("Fotoğraf okunamadı.")
            return
        kapi = kapi_modeli(mtime(KAPI_MODELI))
        kapi_yemek, kapi_p = kapi.yemek_mi(goruntu) if kapi is not None else (True, None)
        r = genel_tahmin(model, goruntu, aday_sayisi=5)
        if not kapi_yemek:
            r["yemek_degil"], r["bos"] = True, False
        c1, c2 = st.columns([1, 1.2])
        c1.image(rgb(goruntu), caption="Yüklenen fotoğraf")
        with c2:
            enus, p = r["adaylar"][0]
            if r["bos"]:
                st.markdown('<div class="tahmin-ad">Yemek görünmüyor</div><div class="tahmin-olasilik">'
                            'Boş tabak ya da boş bölme gibi duruyor.</div>', unsafe_allow_html=True)
            elif r["yemek_degil"] and not kapi_yemek:
                st.markdown('<div class="tahmin-ad">Yemek tanınamadı</div><div class="tahmin-olasilik">'
                            f'Bu fotoğraf bir yemek ya da içecek değil (yemek olasılığı %{100 * kapi_p:.0f}). '
                            'Tek bir yemeğin fotoğrafını yükleyin.</div>', unsafe_allow_html=True)
            elif r["yemek_degil"]:
                st.markdown('<div class="tahmin-ad">Yemek tanınamadı</div><div class="tahmin-olasilik">'
                            'Fotoğrafta tanıdığım 108 yemekten hiçbiri yok. Yemek dışı fotoğraflar (logo, eşya, '
                            'kişi) kabul edilmez. Tek bir yemeğin fotoğrafını yükleyin; tabldot tepsisi için '
                            'Tepsi analizi bölümünü kullanın.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="tahmin-ad">{ad(enus)}</div>'
                            f'<div class="tahmin-olasilik">%{100 * p:.0f} olasılık</div>', unsafe_allow_html=True)
                if not r["emin"]:
                    st.warning("Model emin değil. Fotoğrafta birden fazla yemek varsa yalnızca birini kadraja alın; "
                               "tabldot tepsisi için Tepsi analizi bölümünü kullanın.")
                st.dataframe(pd.DataFrame([{"Yemek": ad(s_), "Olasılık": round(100 * p_, 1)}
                                           for s_, p_ in r["adaylar"]]), hide_index=True,
                             column_config={"Olasılık": st.column_config.ProgressColumn(
                                 "Olasılık %", min_value=0, max_value=100, format="%.0f%%")})
        st.caption("Yemek / yemek değil kontrolü: " + (
            f"kapı modeli, yemek olasılığı %{100 * kapi_p:.0f}." if kapi is not None else
            "kapı modeli kurulu değil, yalnızca güven eşiği kullanılıyor (README: Yemek dışı fotoğraflar)."))
        with st.expander("Modelin gördüğü görünümler"):
            sutunlar = st.columns(3)
            for sutun, (ad_, g) in zip(sutunlar, r["gorunumler"].items()):
                sutun.image(rgb(g), caption={"orta": "Ortadan kırpım", "tamami": "Tamamı (kareye doldurulmuş)",
                                             "ayna": "Ayna görüntüsü"}[ad_])
    with st.expander(f"Model hangi yemekleri tanıyor? ({len(kapsam())} yemek)"):
        st.dataframe(pd.DataFrame([{"Yemek": ad(t["sinif"]), "Eğitim görseli": t["egitim_gorseli"],
                                    "Doğrulama F1": t["f1"]} for t in kapsam()]).sort_values(
                                        "Yemek", key=lambda sutun: sutun.map(menu_mod.tr_sira_anahtari)),
                     hide_index=True)


# --------------------------------------------------------------------------
# Tepsi analizi
# --------------------------------------------------------------------------
def ornek_tepsiler():
    """Örnek olarak seçilebilecek tepsi fotoğrafları: önce seçili günün klasörü."""
    yollar = sorted((KOK / "data" / "gercek" / str(tarih)).glob("*.jpg"))
    for klasor in sorted((KOK / "data" / "gercek").glob("*/")):
        if klasor.name != str(tarih):
            yollar += sorted(klasor.glob("*.jpg"))
    yollar += sorted((KOK / "data" / "dolu").glob("*.jpg")) + sorted((KOK / "data" / "ornekler").glob("*.jpg"))
    return yollar


def ilginc_ornek(yollar):
    """Varsayılan örnek: seçili günde en çeşitli tepsi (ciktilar/gun_analizi.json'a göre): en çok farklı
    doluluk seviyesi, eşitlikte en çok yemekli bölme."""
    tepsiler = json_oku(CIKTILAR / "gun_analizi.json").get("tepsiler", {}).get(str(tarih), [])
    puan = {t["foto"]: (len({b["doluluk"] for b in t["bolmeler"].values()}),
                        sum(1 for b in t["bolmeler"].values() if b["sinif"])) for t in tepsiler}
    adaylar = [p for p in yollar if p.name in puan]
    return max(adaylar, key=lambda p: puan[p.name]) if adaylar else yollar[0]


def bolme_kartlari(bolmeler, wb):
    """Her bölme için kırpım, yemek, durum ve kalan miktar (birden fazla fotoğrafta birleşik sonuç)."""
    for sutun, (bolme, s) in zip(st.columns(len(bolmeler)), bolmeler.items()):
        with sutun.container(border=True):
            st.image(rgb(bolme_kirpimi(wb, bilgi, bolme)), caption=BOLME_ADLARI.get(bolme, bolme))
            if s["sinif"]:
                st.markdown(f"**{ad(s['sinif'])}**")
            else:
                st.markdown("**Boş**" if s.get("model_bos_dedi") else "**Yemek tanınamadı**")
                if s.get("elenen_tahmin"):
                    st.caption(f"Model {ad(s['elenen_tahmin'])} sandı ama emin değil ya da bu bir içecek "
                               "bardağı; yemek sayılmadı.")
            if s.get("doluluk"):
                st.markdown(etiket(s["doluluk"]), unsafe_allow_html=True)
            if s.get("doluluk_duzeltildi"):
                st.caption(f"Çorba yüzeyi kenardan {s['corba_kenar_px']:.0f} px içeride, duvar görünüyor. Model "
                           "hiç yenmemiş demişti; az yenmiş sayıldı.")
            if not s.get("kalan_olculemedi"):
                st.progress(min(max(s["kalan_yuzde"] / 100, 0.0), 1.0),
                            text=f"%{s['kalan_yuzde']:.0f} kaldı, %{100 - s['kalan_yuzde']:.0f} yendi")
                alt, ust = s.get("kalan_aralik", (None, None))
                if s.get("foto_sayisi", 1) > 1 and ust - alt >= 1:
                    st.caption(f"{s['foto_sayisi']} fotoğrafta " + ", ".join(f"%{v:.0f}" for v in s["kalan_degerleri"])
                               + "; medyan alındı")
            kontrol = menu_kontrol_metni(s) if s["sinif"] else ""
            if kontrol:
                st.caption(kontrol)


def egim_orani(koseler):
    """Bulunan dörtgende karşılıklı kenarların oranı (1: tam üstten; büyüdükçe eğik çekim)."""
    k = np.float32(koseler)
    kenar = [float(np.linalg.norm(k[i] - k[(i + 1) % 4])) for i in range(4)]
    return max(max(kenar[0], kenar[2]) / max(min(kenar[0], kenar[2]), 1),
               max(kenar[1], kenar[3]) / max(min(kenar[1], kenar[3]), 1))


def tepsi_sayfasi():
    modelleri_hazirla()
    gun_bilgisi(*tarih_sec())
    dosyalar = st.file_uploader("Tepsi fotoğrafı", type=["jpg", "jpeg", "png", "webp"], key="tepsi_dosya",
                                accept_multiple_files=True,
                                help="Üstten, tepsinin tamamı kadrajda. Aynı tepsinin birkaç fotoğrafı birlikte "
                                     "seçilirse her bölmede medyan alınır.") or []
    girdiler = [(d.getvalue(), d.name) for d in dosyalar]               # [(veri, ad)]
    if not girdiler:
        yollar = ornek_tepsiler()
        sol, sag = st.columns([3, 1])
        if yollar:
            secim = sol.selectbox("Fotoğrafınız yoksa örnek bir tepsi deneyin", [None] + yollar,
                                  format_func=lambda p: "Örnek seçin" if p is None else p.relative_to(KOK).as_posix())
            if secim is not None:
                girdiler = [(Path(secim).read_bytes(), Path(secim).name)]
        if sag.toggle("Kamerayı kullan", key="tepsi_kamera_ac"):
            foto = st.camera_input("Tepsiyi çek", key="tepsi_kamera")
            if foto is not None:
                girdiler = [(foto.getvalue(), "kamera")]
    if not girdiler:
        return

    ayar_anahtari = f"|{tarih}|{yontem}|{grup}|{k}|{menu_kisiti}|{bolme_ipucu}"
    onbellek = st.session_state.setdefault("tepsi_onbellek", {})
    sonuclar = []
    for veri, kaynak_adi in girdiler:
        anahtar_ = hashlib.md5(veri).hexdigest() + ayar_anahtari
        if anahtar_ not in onbellek:
            t0 = time.time()
            try:
                with st.spinner(f"{kaynak_adi}: tepsi bulunuyor ve analiz ediliyor..."):
                    r = tepsiyi_analiz_et(bayttan_goruntu(veri))
            except ValueError as e:
                st.error(f"{kaynak_adi}: tepsi bulunamadı ({e}). Tepsinin tamamı kadrajda olacak şekilde, "
                         "üstten çekin.")
                continue
            onbellek[anahtar_] = {"r": r, "goruntu": bayttan_goruntu(veri), "sure": time.time() - t0}
        sonuclar.append((kaynak_adi, anahtar_, onbellek[anahtar_]))
    if not sonuclar:
        return
    anahtar = "+".join(sorted(a for _, a, _ in sonuclar))
    ilk = sonuclar[0][2]
    r, goruntu = ilk["r"], ilk["goruntu"]
    st.session_state.update(son_duz=r["ara"]["duzeltilmis"], son_uzaklik=r["ara"]["uzaklik"])
    bolmeler = tepsileri_birlestir([x["r"]["bolmeler"] for _, _, x in sonuclar])

    sutunlar = st.columns(min(len(sonuclar), 3) + 1)
    orj = goruntu.copy()
    koseler = np.int32(r["tespit"]["koseler_orijinal"])
    cv2.polylines(orj, [koseler], True, (0, 255, 0), max(3, orj.shape[1] // 300))
    for sutun, (kaynak_adi, _, x) in zip(sutunlar, sonuclar[:3]):
        o = x["goruntu"].copy()
        cv2.polylines(o, [np.int32(x["r"]["tespit"]["koseler_orijinal"])], True, (0, 255, 0),
                      max(3, o.shape[1] // 300))
        sutun.image(rgb(o), caption=f"{kaynak_adi}, eğim {egim_orani(x['r']['tespit']['koseler_orijinal']):.2f}")
    sutunlar[-1].image(rgb(maskeleri_ciz(r["ara"]["duzeltilmis"], r["ara"]["maskeler"])),
                       caption="Düzeltilmiş tepsi ve bulunan yemek alanları (ilk fotoğraf)")
    st.caption(f"Analiz {sum(x['sure'] for _, _, x in sonuclar):.1f} saniye sürdü, tanıma yöntemi {yontem}. "
               "Eğim, bulunan tepsinin karşılıklı kenarlarının oranıdır; 1,00 tam üstten çekim demektir.")
    if max(egim_orani(x["r"]["tespit"]["koseler_orijinal"]) for _, _, x in sonuclar) > 1.35:
        st.caption("Fotoğraf belirgin eğik. Perspektif düzeltme tepsi düzlemini doğru düzeltir ama yüksek "
                   "yemekler (püre, şnitzel) eğik bakınca yandan da görünür ve alanları büyük ölçülür. Mümkünse "
                   "tam üstten çekin ya da aynı tepsinin birkaç fotoğrafını birlikte verin.")

    st.subheader("Bölmeler" + (f" ({len(sonuclar)} fotoğrafın birleşimi)" if len(sonuclar) > 1 else ""))
    bolme_kartlari(bolmeler, r["ara"]["on_beyaz_dengesi"])
    st.caption("Az yenmiş bölmelerde yüzde (alanı ölçülebilen yemeklerde) açıya ve ışığa göre ±10-15 puan "
               "oynayabilir; seviye (hiç yenmemiş / az yenmiş / bitmiş) çok daha kararlıdır. Gün sonu "
               "raporunda bu oynamalar tepsiler arasında ortalanır.")

    kayitli = st.session_state.setdefault("kaydedilenler", set())
    if anahtar in kayitli:
        st.success(f"Bu tepsi {tarih} gününe kaydedildi.")
    elif st.button(f"Sonucu {tarih} gününe kaydet (gün sonu raporuna tek tepsi olarak eklenir)", type="primary"):
        no = menu_mod.sonuc_kaydet(baglanti, tarih, " + ".join(a for a, _, _ in sonuclar), bolmeler)
        kayitli.add(anahtar)
        st.success(f"Tepsi #{no} kaydedildi. {tarih} için kayıtlı tepsi: "
                   f"{len(menu_mod.gunun_tepsileri(baglanti, tarih))}")

    with st.expander("Ayrıntılı tablo"):
        satirlar = []
        for bolme, s in bolmeler.items():
            olculemedi = s.get("kalan_olculemedi")
            satir = {"Bölme": BOLME_ADLARI.get(bolme, bolme),
                     "Yemek": ad(s["sinif"]) if s["sinif"] else "",
                     "Durum": s.get("doluluk_adi") or "",
                     "Kalan %": None if olculemedi else s["kalan_yuzde"],
                     "Fotoğraf başına kalan %": ", ".join(f"{v:.0f}" for v in s.get("kalan_degerleri", [])),
                     "Kalan nasıl ölçüldü": KALAN_YONTEMI_METNI.get(s.get("kalan_yontemi"), "")
                     + (" (çorba kenar kontrolüyle düzeltildi)" if s.get("doluluk_duzeltildi") else ""),
                     "Çorba kenarı (px)": s.get("corba_kenar_px"),
                     "Menü kontrolü": menu_kontrol_metni(s),
                     "Güven": s["guven"],
                     "YOLO ilk 3": ", ".join(f"{ad(c)} %{100 * p:.0f}" for c, p in (s.get("ilk5") or [])[:3])}
            if yolo is not None and knn_gercek:
                satir["k-NN (kıyas)"] = ad(s["knn_sinif"])
            satirlar.append(satir)
        st.dataframe(pd.DataFrame(satirlar), hide_index=True)
        st.caption("Çorba kenarı: model çorbaya \"hiç yenmemiş\" derse çorba yüzeyinin bölme kenarından uzaklığı "
                   "ölçülür; 52 pikselden fazlaysa (eğimli duvar görünüyor, seviye düşmüş) \"az yenmiş\" sayılır.")
        st.caption("Durum: doluluk modeli bölmenin tamamına bakar. Kalan: bitmiş %0, hiç yenmemiş %100; az "
                   "yenmişte yemeğin alanı o yemeğin tam porsiyon alanıyla oranlanır (alanı ölçülebilen "
                   "yemekler) ya da tipik değer (%49) kullanılır (pilav, yoğurt, açık renkli çorba).")

    with st.expander("Ara adımlar (görüntü işleme hattı)"):
        ara = r["ara"]
        c1, c2, c3 = st.columns(3)
        c1.image(rgb(orj), caption="1. Orijinal + bulunan tepsi")
        c2.image(rgb(ara["duzeltilmis"]), caption="2. Perspektif düzeltme (1200×800)")
        c3.image(rgb(ara["on_beyaz_dengesi"]), caption="3. Gauss + gray-world beyaz dengesi")
        c4, c5, c6 = st.columns(3)
        c4.image(rgb(bolmeleri_ciz(ara["duzeltilmis"], bilgi)), caption="4. Bölme maskeleri")
        c5.image(cv2.applyColorMap(ara["uzaklik"], cv2.COLORMAP_INFERNO)[:, :, ::-1],
                 caption="5. Çelikten renk uzaklığı (Lab)")
        c6.image(rgb(maskeleri_ciz(ara["duzeltilmis"], ara["maskeler"])),
                 caption="6. Yemek maskeleri (Otsu + histerezis + açma/kapama)")
        st.json({"bolmeler": r["bolmeler"], "tespit": {k_: v for k_, v in r["tespit"].items() if k_ != "koseler"}},
                expanded=False)


# --------------------------------------------------------------------------
# Gün sonu raporu
# --------------------------------------------------------------------------
def analiz_goster(a, baslik_eki=""):
    """gunluk_analiz çıktısını metrikler, beğeni, özet, tablo ve grafikle gösterir."""
    if not a["yemekler"]:
        st.info(a["ozet"])
        return
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Analiz edilen tepsi", a["n_tepsi"])
    m2.metric("Servis (kişi)", a["servis_sayisi"])
    m3.metric("Çöpe giden", f"{a['toplam']['cope_giden_kg']:.0f} kg")
    m4.metric("İsraf oranı", f"%{a['toplam']['israf_orani_yuzde']:.0f}")
    st.info(a["ozet"])

    st.subheader(f"Hangi yemek ne kadar sevildi?{baslik_eki}")
    begeni = pd.DataFrame([{
        "Yemek": y["ad"] + ("" if y["menude"] else " (menüde yok)"),
        "Yenen %": y["yenen_yuzde"],
        "Beğeni": y["begeni"],
        "Hiç dokunulmamış tepsi %": y["dokunulmamis_orani"],
        "Görüldüğü tepsi": y["gorulen_tepsi"],
    } for y in a["begeni_siralamasi"]])
    b1, b2 = st.columns([1.3, 1], gap="large")
    b1.dataframe(begeni_stili(begeni), hide_index=True,
                 column_config={"Yenen %": st.column_config.ProgressColumn(min_value=0, max_value=100,
                                                                          format="%.0f%%")})
    with b2:
        begeni_grafigi(begeni)
    st.caption("Beğeni: yenen ≥ %90 sevildi, %70–90 orta, < %70 sevilmedi (Brezilya okul yemeği programı "
               "PNAE'nin artık yöntemiyle kabul testindeki eşikler). Menüdeki yemek bir tepside görülmediyse "
               "o tepside bitirilmiş sayılır. Menüde olmayan yemekler yalnızca görüldükleri tepsilerden "
               "hesaplanır; menüde yazan yemek hiç görülmezse yerine sık tanınan menü dışı yemek sayılır.")
    if a.get("nadir_tanimalar"):
        st.caption("Tek tük tanımalar (sıralamaya alınmadı): " + ", ".join(
            f"{v['ad']} ({v['gorulen_tepsi']} tepsi)" for v in a["nadir_tanimalar"]))

    st.subheader(f"İsraf{baslik_eki}")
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
    g1, g2 = st.columns(2, gap="large")
    with g1:
        cubuk_grafigi(df, "Çöpe giden kg", "Çöpe giden miktar (kg)", RENK["domates"])
    with g2:
        cubuk_grafigi(df, "Porsiyon başına kalan %", "Porsiyon başına kalan (%)", RENK["celik"], ust=100)
    st.dataframe(df, hide_index=True)
    return begeni, df


def gunun_klasoru(tarih):
    """data/gercek/<tarih> klasöründeki tepsi fotoğrafları (toplu analiz için)."""
    klasor = KOK / "data" / "gercek" / str(tarih)
    return sorted(p for p in klasor.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if klasor.is_dir() else []


def rapor_sayfasi():
    modelleri_hazirla()
    gun_bilgisi(*tarih_sec())
    tepsiler = menu_mod.gunun_tepsileri(baglanti, tarih)
    kayitli_servis = menu_mod.servis_sayisi_oku(baglanti, tarih)
    if not tepsiler:
        st.write("Bu gün için kayıtlı tepsi yok. Tepsi analizinde sonuçları kaydedin ya da aşağıdaki toplu "
                 "analizi çalıştırın.")

    fotolar = gunun_klasoru(tarih)
    if fotolar:
        with st.expander(f"Toplu analiz: data/gercek/{tarih} klasöründeki {len(fotolar)} fotoğraf",
                         expanded=not tepsiler):
            st.write("Klasördeki bütün tepsi fotoğrafları sırayla analiz edilir ve bu güne kaydedilir "
                     "(fotoğraf başına birkaç saniye). Önceki kayıtlar silinmez: tekrar çalıştırmadan önce "
                     "aşağıdan bu günün kayıtlarını silin.")
            if st.button(f"{len(fotolar)} fotoğrafı analiz et ve kaydet", type="primary"):
                ilerleme = st.progress(0.0)
                hatalar = []
                for i, yol in enumerate(fotolar):
                    ilerleme.progress(i / len(fotolar), text=f"{yol.name} ({i + 1}/{len(fotolar)})")
                    goruntu = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
                    try:
                        r = tepsiyi_analiz_et(goruntu)
                    except (ValueError, cv2.error) as e:
                        hatalar.append(f"{yol.name}: {e}")
                        continue
                    menu_mod.sonuc_kaydet(baglanti, tarih, yol.name, r["bolmeler"])
                ilerleme.progress(1.0, text="Bitti")
                if hatalar:
                    st.warning("Analiz edilemeyen fotoğraflar:\n" + "\n".join(hatalar))
                st.rerun()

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

    a = gunluk_analiz(tepsiler, gunun, servis, adlar=adlar)
    tablolar = analiz_goster(a)
    if tablolar:
        begeni, israf = tablolar
        d1, d2 = st.columns(2)
        d1.download_button("Beğeni tablosunu indir (CSV)", begeni.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"begeni_{tarih}.csv", mime="text/csv")
        try:
            metin = f"# Gün sonu raporu {tarih}\n\n{a['ozet']}\n\n{begeni.to_markdown(index=False)}\n\n" \
                    f"{israf.to_markdown(index=False)}\n"
        except ImportError:                      # pandas.to_markdown "tabulate" ister
            metin = f"# Gün sonu raporu {tarih}\n\n{a['ozet']}\n"
        d2.download_button("Raporu indir (Markdown)", metin.encode("utf-8"), file_name=f"gun_raporu_{tarih}.md",
                           mime="text/markdown")
    st.caption("Porsiyon gramajları: data/menu/gramajlar.json (varsayılan değerler; yemekhaneden alınıp "
               "güncellenmeli).")
    with st.expander("Bu günün kayıtlarını sil"):
        if st.checkbox(f"{tarih} için kaydedilmiş {len(tepsiler)} tepsinin tamamını silmek istiyorum"):
            if st.button("Kayıtları sil"):
                menu_mod.gunun_sonuclarini_sil(baglanti, tarih)
                st.session_state["kaydedilenler"] = set()
                st.rerun()


# --------------------------------------------------------------------------
# Doğruluk ve yöntem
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


def tanima_dogrulugu():
    rapor = json_oku(CIKTILAR / "egitim_raporu" / "rapor.json")
    genel = rapor.get("genel", {})
    if genel:
        st.write(f"**Doğrulama seti** ({genel['ornek_sayisi']} görsel, eğitimde kullanılmadı):")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Doğruluk (top-1)", f"%{100 * genel['dogruluk']:.1f}")
        m2.metric("İlk 5 içinde", f"%{100 * genel['top5_dogruluk']:.1f}")
        m3.metric("Makro kesinlik / duyarlılık", f"{genel['makro_kesinlik']:.2f} / {genel['makro_duyarlilik']:.2f}")
        m4.metric("Makro F1", f"{genel['makro_f1']:.3f}")
        turler = rapor.get("gorsel_turune_gore", {})
        if turler:
            st.dataframe(pd.DataFrame([{"Görsel türü": {"internet": "İnternet fotoğrafı",
                                                        "sentetik": "Sentetik tepsi kırpımı"}.get(t, t),
                                        "Görsel": v["ornek_sayisi"], "Doğruluk %": round(100 * v["dogruluk"], 1),
                                        "Makro F1": round(v["makro_f1"], 3),
                                        "İlk 5 %": round(100 * v["top5_dogruluk"], 1)} for t, v in turler.items()]),
                         hide_index=True)
    st.write("**Gerçek tepsiler** (yemekhanede çektiğimiz test tepsileri; menüye bakılmadan, bütün yemekler "
             "arasından):")
    md_goster(CIKTILAR / "gercek_tepsi_testi.md")
    sinif = CIKTILAR / "egitim_raporu" / "sinif_metrikleri.csv"
    if sinif.exists():
        with st.expander("Yemek başına kesinlik / duyarlılık / F1 (doğrulama seti)"):
            df = pd.read_csv(sinif)
            df.insert(0, "Yemek", df["sinif"].map(ad))
            st.dataframe(df.drop(columns="sinif"), hide_index=True)
    km = CIKTILAR / "egitim_raporu" / "confusion_matrix_normalized.png"
    if km.exists():
        with st.expander("Karışıklık matrisi (normalize)"):
            st.image(str(km))


def kalan_dogrulugu():
    st.write("Bölmede ne kadar yemek kaldığı: elle etiketlenen seviyelerle (hiç yenmemiş / az yenmiş / bitmiş) "
             "karşılaştırma. Tartı olmadığı için yüzde değil seviye doğruluğu ölçülür.")
    md_goster(CIKTILAR / "kalan_testi.md")
    png = CIKTILAR / "kalan_testi.png"
    if png.exists():
        st.image(str(png))
    with st.expander("Neden iki aşamalı (piyasa ve literatür)"):
        st.markdown("""
- **Piyasa:** Winnow, Leanpath, Orbisk, KITRO gibi sistemler miktarı çöp kutusunun altındaki **teraziden** alır;
  kamera yalnızca atılan yemeğin ne olduğunu tanır.
- **Terazisiz araştırmalar:** (1) *görsel tahmin*: gözlemci tabağı birkaç seviyeden birine koyar (hepsi kaldı /
  yarısı / hiç); (2) *alan oranı*: yemeğin alanı aynı yemeğin tam porsiyon alanıyla oranlanır (Piccoli vd. 2026:
  kütle = alan × yemeğe özgü katsayı).
- **Bizde:** doluluk modeli görsel tahmini otomatik yapar (her yemekte çalışır); alanı ölçülebilen yemeklerde
  "az yenmiş" bölmenin yüzdesi alan oranıyla inceltilir. Pilav, yoğurt, açık renkli çorba çeliğe çok yakın
  olduğu için yalnızca seviyeyle ölçülür.
- **Çorba kenar kontrolü:** tepeden çekilen fotoğrafta 3 cm'lik çorba ile dibe yayılmış ince çorba aynı renkte
  görünür, model ikisini karıştırabilir. Bölme duvarları eğimli olduğu için çorba azaldıkça yüzey kenardan içeri
  çekilir ve çelik duvar şerit hâlinde görünür; model "hiç yenmemiş" dediği çorbada bu şerit genişse (yüzey
  kenardan 52 pikselden fazla içerideyse) bölme "az yenmiş" sayılır.
""")


def kapsam_sayfasi():
    tablo = kapsam()
    o = kapsam_ozeti(tablo)
    st.write("Sistemin hangi parçası hangi yemekte çalışıyor, hangisi gerçek veriyle ölçüldü:")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tanınan yemek", o["sinif"])
    m2.metric("Gerçek tepsi kırpımıyla eğitilen", o["gercek_kirpimli"])
    m3.metric("Doluluğu etiketlerle ölçülen", o["doluluk_etiketli"])
    m4.metric("Tam porsiyon alanı ölçülen", o["alan_olculen"])
    st.markdown(f"""
- **Tanıma** {o['sinif']} yemeğin hepsinde çalışır (Yemek tanıma ve Tepsi analizi). Gerçek tepsilerdeki doğruluğu
  yalnızca tepsilerde gördüğümüz yemeklerde ölçülebildi.
- **Ne kadar kaldı:** doluluk modeli bölmenin görüntüsüne baktığı için **her yemekte** çalışır; ama etiketli veri
  yalnızca {o['doluluk_etiketli']} yemekte var, başka yemeklerdeki doğruluğu ölçülmedi.
- **Alan inceltmesi** yalnızca tam porsiyon alanı ölçülen {o['alan_olculen']} yemekte; diğerlerinde "az yenmiş"
  bölmenin kalanı tipik değerdir (%49). Yeni yemeklerin dolu tepsileri çekilip etiketlendikçe
  (`python tools/tam_porsiyon.py`) liste büyür.
- **Gün sonu raporu** menüdeki her yemek için hesaplanır.
""")
    st.dataframe(pd.DataFrame([{
        "Yemek": ad(t["sinif"]), "Eğitim görseli": t["egitim_gorseli"], "Gerçek tepsi kırpımı": t["gercek_kirpim"],
        "Doğrulama F1": t["f1"], "Doluluk etiketli bölme": t["doluluk_etiketi"], "Tam porsiyon alanı": t["alan"],
    } for t in tablo]).sort_values(["Doluluk etiketli bölme", "Yemek"], ascending=[False, True],
                                   key=lambda sutun: sutun.map(menu_mod.tr_sira_anahtari)
                                   if sutun.name == "Yemek" else sutun), hide_index=True)


def algoritma_karsilastirma():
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
            b1.image(rgb(bizim), caption=f"{ad_}: bizim kodumuz")
            b2.image(rgb(kutuphane), caption=f"{ad_}: kütüphane")


def simulasyon():
    st.write(f"Seçili günün ({tarih}) menüsüyle sentetik tepsiler üretilir, her biri analiz edilir ve günlük "
             "analiz çıkarılır. Sentetik veride gerçek değerler bilindiği için tahmin ile gerçek yan yana "
             "gösterilir.")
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
        analiz_goster(a_tah, " (sentetik)")
        st.subheader("Tahmin ile gerçek")
        gercek_y = {y["sinif"]: y for y in a_ger["yemekler"]}
        st.dataframe(pd.DataFrame([{
            "Yemek": y["ad"],
            "Kalan % (tahmin)": y["ortalama_kalan_yuzde"],
            "Kalan % (gerçek)": gercek_y.get(y["sinif"], {}).get("ortalama_kalan_yuzde"),
            "Çöpe giden kg (tahmin)": y["cope_giden_kg"],
            "Çöpe giden kg (gerçek)": gercek_y.get(y["sinif"], {}).get("cope_giden_kg"),
        } for y in a_tah["yemekler"]]), hide_index=True)
        if st.button("Simülasyon tepsilerini bu güne kaydet (gün sonu raporunda görünür)"):
            for t in st.session_state["sim_tah"]:
                menu_mod.sonuc_kaydet(baglanti, tarih, "simulasyon", t)
            st.success(f"{len(st.session_state['sim_tah'])} tepsi {tarih} tarihine kaydedildi.")


def genel_sonuclar():
    s1, s2 = st.columns([1, 1.1], gap="large")
    with s1:
        st.subheader("Ölçülen sonuçlar")
        model_bilgi = json_oku(MODEL_YOLU.with_suffix(".json"))
        rapor = json_oku(CIKTILAR / "egitim_raporu" / "rapor.json").get("genel", {})
        gercek = gercek_tepsi_dogrulugu()
        kalan = json_oku(CIKTILAR / "kalan_testi.json").get("ozet", {})
        kalan = kalan.get("hibrit_kenar") or kalan.get("hibrit") or {}
        satirlar = []
        n = len([c for c in model_bilgi.get("siniflar", []) if c != "bos_bolme"])
        if n:
            satirlar.append((str(n), "yemek tanınıyor", "Türk mutfağından, yemekhane menüsündekiler dahil"))
        if rapor:
            satirlar.append((f"%{100 * rapor['dogruluk']:.0f}", "doğru tanıma, doğrulama setinde",
                             f"ilk 5 tahmin içinde %{100 * rapor['top5_dogruluk']:.0f}; "
                             f"{rapor['ornek_sayisi']} görsel"))
        if gercek:
            satirlar.append((f"%{float(gercek[1]):.0f}", "doğru tanıma, yemekhane tepsilerinde",
                             f"{gercek[2]}/{gercek[3]} yemekli bölme, menüye bakmadan"))
        if kalan:
            satirlar.append((f"%{100 * kalan['dogruluk']:.0f}", "doğru doluluk seviyesi",
                             f"hiç yenmemiş / az yenmiş / bitmiş; makro F1 {kalan['makro_f1']:.2f}"))
        st.markdown('<table class="sonuc-tablosu">' + "".join(
            f'<tr><td class="sayi">{a}</td><td>{b}<br><span class="aciklama">{c}</span></td></tr>'
            for a, b, c in satirlar) + "</table>", unsafe_allow_html=True)
    with s2:
        st.subheader("İşlem sırası")
        st.graphviz_chart(AKIS)


def dogruluk_sayfasi():
    modelleri_hazirla()
    gun_bilgisi(*tarih_sec())
    genel_sonuclar()
    s1, s2, s3, s4, s5, s6 = st.tabs(["Yemek tanıma", "Ne kadar kaldı", "Yemek kapsamı", "Algoritma karşılaştırma",
                                      "Gün simülasyonu", "Ayarlar"])
    with s1:
        tanima_dogrulugu()
    with s2:
        kalan_dogrulugu()
    with s3:
        kapsam_sayfasi()
    with s4:
        algoritma_karsilastirma()
    with s5:
        simulasyon()
    with s6:
        ayarlar_bolumu()


# --------------------------------------------------------------------------
{TANIMA: yemek_tanima_sayfasi, TEPSI: tepsi_sayfasi, RAPOR: rapor_sayfasi,
 DOGRULUK: dogruluk_sayfasi}[sayfa]()
