"""Streamlit arayüzü: tepsi analizi, gün sonu raporu, yemek tanıma, yöntem ve doğruluk.

Sayfalar (masaüstünde üstteki, telefonda alttaki menüden seçilir; her birinin kendi adresi var):
    Tepsi          tabldot tepsisi: bölmeler, yemekler, ne kadar kaldığı; analiz adımları tepsi sahnesinde oynar
    Gün sonu       günün tepsileri: hangi yemek ne kadar sevildi, ne kadar israf edildi
    Yemek tanıma   tabldot şart değil: herhangi bir yemek fotoğrafında YOLO tahmini (108 yemek)
    Yöntem         ölçülen sonuçlar, işlem hattı, test ayrıntıları, yemek kapsamı, algoritma karşılaştırma,
                   gün simülasyonu, tanıma ayarları

Görünüm src/arayuz/ altındadır (stil, tepsi sahnesi, galeri); bu dosya sayfaların akışını ve verisini tutar.

Çalıştırma (proje kök klasöründen):
    streamlit run src/app.py
Telefondan erişim için README'deki "Telefondan erişim" bölümüne bakın.
"""
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:          # streamlit betiği src/ içinden çalıştırır
    sys.path.insert(0, str(KOK))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

EN_DUSUK_STREAMLIT = (1, 55)          # st.components.v2 ve açık sekmeyi bildiren st.tabs
if tuple(int(x) for x in st.__version__.split(".")[:2]) < EN_DUSUK_STREAMLIT:
    st.error(f"Site Streamlit {'.'.join(map(str, EN_DUSUK_STREAMLIT))} ya da üstünü istiyor; bu bilgisayarda "
             f"{st.__version__} kurulu. Terminalde `pip install -U streamlit` çalıştırıp siteyi yeniden açın.")
    st.stop()

from src import menu as menu_mod  # noqa: E402
from src.analiz import gunluk_analiz  # noqa: E402
from src.arayuz import bilesenler, parcalar  # noqa: E402
from src.arayuz.sahne_verisi import BOLME_ADLARI, jpeg_veri, sahne_verisi  # noqa: E402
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
from src.servis import _KNNYok  # noqa: E402
from src.simulate import tepsi_uret  # noqa: E402
from src.tray_template import bolmeleri_ciz, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import MENU_DURUMU_METNI, MODEL_YOLU, bolme_kirpimi, genel_tahmin, model_yukle  # noqa: E402

VARSAYILAN_AYAR = {"yontem": "YOLO", "menu_kisiti": False, "bolme_ipucu": False, "grup": "renk+doku", "k": 5,
                   "knn_kiyas": False}
VARSAYILAN_GUN = "2026-12-14"
KALAN_YONTEMI_METNI = {"seviye": "doluluk seviyesi", "seviye+alan": "seviye + alan oranı",
                       "alan": "alan oranı (doluluk modeli yok)"}
FOTO_TURLERI = ["jpg", "jpeg", "png", "webp"]
EGIK_SINIRI = 1.35                    # karşılıklı kenar oranı bunu geçerse fotoğraf belirgin eğiktir
# Şablona uyum bunun altındaysa fotoğrafta büyük olasılıkla tabldot tepsisi yok. Ölçüm: 57 tepsinin hepsi 0,37 ve
# üstünde, tepsi olmayan 60 görselin 53'ü altında. Sonuç yine gösterilir, yalnızca uyarılır.
TEPSI_UYUM_SINIRI = 0.36
ONBELLEK_BOYU = 6                     # oturumda saklanan analiz sayısı (her biri fotoğrafıyla birlikte onlarca MB olabilir)
CIKTILAR, VERI, STATIK = KOK / "ciktilar", KOK / "data", KOK / "src" / "static"
# Karşılama ekranındaki örnekler: (data/ altındaki yol, galeride görünen ad)
ORNEK_TEPSILER = [
    ("dolu/2026-12-14_dolu_006.jpg", "Dolu ve ters duran"),
    ("gercek/2026-12-14/2026-12-14_017.jpg", "Yarısı kalmış"),
    ("gercek/2026-12-10/2026-12-10_009.jpg", "Biraz yenmiş"),
    ("gercek/2026-12-08/2026-12-08_006.jpg", "Kuru fasulye günü"),
    ("gercek/2026-12-14/2026-12-14_007.jpg", "Son lokmalar"),
    ("gercek/2026-12-14/2026-12-14_015.jpg", "Yemek az, çöp çok"),
]

st.set_page_config(page_title="Tabldot israf analizi", page_icon=str(STATIK / "tepsi.svg"), layout="wide")
bilesenler.stil_yukle()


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


@st.cache_resource(show_spinner="k-NN için referans görselleri okunuyor (yalnızca ilk seferde)...")
def siniflandirici(grup, k):
    siniflar = menu_mod.tum_siniflar(db())
    return siniflandirici_hazirla(siniflar, grup=grup, k=k)


@st.cache_resource(show_spinner=False, max_entries=1)
def yolo_modeli(degisim_zamani):
    """Model dosyası değişince (yeniden eğitim) önbellek yenilenir (alt çizgiyle başlayan parametreyi Streamlit saymaz)."""
    return model_yukle()


@st.cache_resource(show_spinner=False, max_entries=1)
def doluluk_modeli(degisim_zamani):
    return doluluk_modeli_yukle()


@st.cache_resource(show_spinner=False, max_entries=1)
def kapi_modeli(degisim_zamani):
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


def virgullu(sayi, basamak):
    """Türkçe ondalık yazım: 3.46 -> "3,5"; sayı yoksa boş metin."""
    return "" if sayi is None else f"{sayi:.{basamak}f}".replace(".", ",")


def json_oku(yol):
    try:
        return json.loads(Path(yol).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def son_modelin_testi(dosya):
    """ciktilar/<dosya> tablosunda son modelin satırı: [(yüzde, doğru, toplam), ...]; "%87.3 (48/55)" -> (87.3, 48, 55)."""
    yol = CIKTILAR / dosya
    if not yol.exists():
        return None
    metin = yol.read_text(encoding="utf-8").split("Yemek başına")[0]
    satirlar = re.findall(r"^\| \S+ \| %.*$", metin, flags=re.M)
    if not satirlar:
        return None
    return [(float(y), int(d), int(t)) for y, d, t in re.findall(r"%([\d.]+) \((\d+)/(\d+)\)", satirlar[-1])]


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
# Ortak durum: menü veritabanı, seçili gün, tanıma ayarları, modeller
# --------------------------------------------------------------------------
baglanti = db()
adlar = menu_mod.sinif_adlari(baglanti)
tarihler = menu_mod.menulu_tarihler(baglanti)
model_var = MODEL_YOLU.exists()
bilgi, sablon_gri, sablon_renkli, duvar = sabitler()

ayar = {**VARSAYILAN_AYAR, **st.session_state.get("ayar", {})}
yontem = ayar["yontem"] if model_var else "k-NN"
menu_kisiti, bolme_ipucu, grup, k = ayar["menu_kisiti"], ayar["bolme_ipucu"], ayar["grup"], ayar["k"]
if st.session_state.get("secili_tarih") not in tarihler:
    st.session_state["secili_tarih"] = VARSAYILAN_GUN if VARSAYILAN_GUN in tarihler else tarihler[0]
tarih = st.session_state["secili_tarih"]
gunun = menu_mod.gunun_menusu(baglanti, tarih)


class Modeller(NamedTuple):
    yolo: object
    knn: object
    acik_renkli: set
    knn_gercek: bool          # k-NN gerçek referans görselleriyle mi hazırlandı (yoksa kıyas gösterilmez)


def modelleri_hazirla(knn_iste=False):
    """Tepsi analizinin modelleri (önbellekli).

    k-NN yalnızca gerektiğinde hazırlanır: ana yöntem k-NN ise, menü kısıtı ya da k-NN kıyası açıksa. Referans
    görsellerinin öznitelikleri uzun sürer ve YOLO ile menüsüz analizin sonucunu değiştirmez.
    """
    yolo = yolo_modeli(mtime(MODEL_YOLU)) if yontem == "YOLO" else None
    if yontem == "YOLO" and yolo is None:
        st.error("YOLO modeli yüklenemedi (onnxruntime kurulu mu?). Yerine k-NN kullanılıyor.")
    if not (knn_iste or yolo is None or menu_kisiti or ayar["knn_kiyas"]):
        return Modeller(yolo, _KNNYok(), set(), False)
    knn, ref = siniflandirici(grup, k)
    siniflar = {m["sinif"] for m in gunun if m["kategori"] != "icecek"}
    return Modeller(yolo, knn, ref.acik_renkliler(),
                    any(kaynak != "prosedurel" for s_, kaynak in ref.kaynak.items() if s_ in siniflar))


def tepsiyi_analiz_et(goruntu, m):
    """Seçili gün ve ayarlarla bir tepsi fotoğrafını analiz eder (ValueError: tepsi bulunamadı)."""
    return analiz_et(goruntu, gunun, m.knn, grup=grup, menu_kisiti=menu_kisiti, bolme_ipucu=bolme_ipucu,
                     ay_menusu=None, bilgi=bilgi, sablon=sablon_gri, acik_renkli_siniflar=m.acik_renkli,
                     yolo=m.yolo, doluluk_modeli=doluluk_modeli(mtime(DOLULUK_MODELI)))


def gun_sec(etiket="Gün", gizli=False):
    """Gün seçimi; bütün sayfalarda ortaktır."""
    def degisti():
        st.session_state["secili_tarih"] = st.session_state["gun_kutusu"]

    st.session_state["gun_kutusu"] = tarih          # seçim "secili_tarih"te saklanır, sayfa değişince kaybolmaz
    st.selectbox(etiket, tarihler, format_func=parcalar.tarih_yaz, key="gun_kutusu", on_change=degisti,
                 label_visibility="collapsed" if gizli else "visible")


def menu_yazisi():
    return ", ".join(m["ad"] for m in gunun)


# --------------------------------------------------------------------------
# Tepsi
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def kucuk_resim(yol, degisim_zamani, boy=360):
    """Galeri için küçük resim (fotoğraf dörtte bir çözünürlükte okunur, hızlıdır)."""
    g = cv2.imdecode(np.fromfile(yol, np.uint8), cv2.IMREAD_REDUCED_COLOR_4)
    return jpeg_veri(g, boy, 78)


def tepsi_ornekleri():
    return [{"id": yol, "ad": ad_, "resim": kucuk_resim(str(VERI / yol), mtime(VERI / yol))}
            for yol, ad_ in ORNEK_TEPSILER if (VERI / yol).exists()]


def butun_tepsiler():
    """Projedeki bütün tepsi fotoğrafları (data/ altındaki yol): yemek sonrası, dolu ve tek örnek."""
    yollar = sorted((VERI / "gercek").glob("*/*.jpg")) + sorted((VERI / "dolu").glob("*.jpg"))
    return [y.relative_to(VERI).as_posix() for y in yollar + sorted((VERI / "ornekler").glob("*.jpg"))]


def tepsi_adi(yol):
    """"gercek/2026-12-14/2026-12-14_017.jpg" -> "14 Aralık, 17. tepsi"; dolu tepsilerde "yemekten önce" eklenir."""
    m = re.match(r"(\d{4}-\d\d-\d\d)_(dolu_)?(\d+)$", Path(yol).stem)
    if not m:
        return Path(yol).stem
    return f"{parcalar.tarih_yaz(m[1], gun=False)}, {int(m[3])}. tepsi" + (" (yemekten önce)" if m[2] else "")


def fotograf_ver(fotolar):
    """Analiz edilecek fotoğrafları [(ad, bayt), ...] oturuma koyar ve sonuç ekranına geçer."""
    st.session_state.update(fotolar=fotolar, yukleme_no=st.session_state.get("yukleme_no", 0) + 1)
    st.session_state.pop("gosterilen_foto", None)
    st.rerun()


def ornek_ver(yol):
    """Projedeki bir tepsiyi açar; gün, fotoğrafın çekildiği güne geçer (dosya adında yazar)."""
    if Path(yol).name[:10] in tarihler:
        st.session_state["secili_tarih"] = Path(yol).name[:10]
    fotograf_ver([(Path(yol).name, (VERI / yol).read_bytes())])


def yukleme_alani(etiket, ad_, coklu):
    """Dosya seçme alanı ve isteğe bağlı kamera; seçilen fotoğrafları [(ad, bayt), ...] döndürür."""
    no = st.session_state.get("yukleme_no", 0)      # her sonuçtan sonra alan boşalsın
    secilen = st.file_uploader(etiket, type=FOTO_TURLERI, accept_multiple_files=coklu, key=f"{ad_}_dosya_{no}",
                               label_visibility="collapsed")
    dosyalar = [d for d in (secilen if coklu else [secilen]) if d is not None]
    with st.container(key=f"kamera-{ad_}"):         # telefonda gizli: dosya düğmesi zaten kamerayı da açıyor
        if st.toggle("Bilgisayarın kamerasıyla çek", key=f"{ad_}_kamera_ac"):
            foto = st.camera_input("Fotoğraf çek", key=f"{ad_}_kamera_{no}", label_visibility="collapsed")
            dosyalar += [foto] if foto is not None else []
    return [(getattr(d, "name", None) or "kamera.jpg", d.getvalue()) for d in dosyalar]


def karsilama():
    """Bölmeleri iş gören boş tepsi: fotoğraf yükleme, gün, örnekler, çekim ipuçları."""
    st.html('<h1>Tepside ne kaldı?</h1><p class="giris">Yemekten sonra tepsinin fotoğrafını çekin. Site hangi '
            "bölmede hangi yemek olduğunu bulur ve ne kadarının kaldığını söyler.</p>")
    hata = st.session_state.pop("tepsi_hatasi", None)
    if hata:
        st.error(hata)
    with st.container(key="tepsi"):
        kasik, govde = st.columns([1, 8.6])
        with kasik.container(key="goz-kasik"):
            st.html(parcalar.CATAL_KASIK)
        with govde:
            ust_sol, ust_sag = st.columns([1.75, 1])
            with ust_sol.container(key="goz-yukle"):
                st.html("<h2>Tepsinin fotoğrafını yükleyin</h2><p>Aynı tepsinin birkaç fotoğrafını birlikte "
                        "seçerseniz sonuçların ortancası alınır.</p>")
                fotolar = yukleme_alani("Tepsi fotoğrafı", "tepsi", coklu=True)
            with ust_sag.container(key="goz-gun"):
                st.html("<h3>Hangi günün tepsisi?</h3>")
                gun_sec(gizli=True)
                st.html('<ul class="menu-listesi">' + "".join(f"<li>{parcalar.e(m['ad'])}</li>" for m in gunun)
                        + "</ul>")
            alt_sol, alt_sag = st.columns([1.55, 1])
            with alt_sol.container(key="goz-ornek"):
                st.html("<h3>Fotoğrafınız yoksa örneklerden birini seçin</h3>")
                ornek = bilesenler.galeri(tepsi_ornekleri(), key="tepsi_galerisi")
                with st.container(horizontal=True):
                    rastgele = st.button("Rastgele bir tepsi")
                    with st.popover("Bütün tepsiler"):
                        secilen = st.selectbox("Tepsi", butun_tepsiler(), index=None, format_func=tepsi_adi,
                                               placeholder="Tepsi seçin", key="tepsi_listesi")
            with alt_sag.container(key="goz-ipucu"):
                st.html("<h3>İyi bir fotoğraf için</h3>" + parcalar.IPUCU_CIZIMI
                        + '<ul class="ipuclari"><li>Tepsinin dört köşesi de görünsün.</li><li>Telefonu tepsinin '
                        "tam üstünde tutun.</li><li>Tepsi ters ya da yan durabilir, site kendisi çevirir.</li></ul>")
    if fotolar:
        fotograf_ver(fotolar)
    if ornek or secilen:
        ornek_ver(ornek or secilen)
    if rastgele:
        ornek_ver(random.choice(butun_tepsiler()))
    if model_var:                                   # sayfa göründükten sonra: ilk analiz model yüklemeyi beklemesin
        yolo_modeli(mtime(MODEL_YOLU))
        doluluk_modeli(mtime(DOLULUK_MODELI))


def egim_orani(koseler):
    """Bulunan dörtgende karşılıklı kenarların oranı (1: tam üstten; büyüdükçe eğik çekim)."""
    n = np.float32(koseler)
    kenar = [float(np.linalg.norm(n[i] - n[(i + 1) % 4])) for i in range(4)]
    return max(max(kenar[0], kenar[2]) / max(min(kenar[0], kenar[2]), 1),
               max(kenar[1], kenar[3]) / max(min(kenar[1], kenar[3]), 1))


def fotolari_analiz_et(fotolar):
    """Yüklenen fotoğrafları analiz eder (önbellekli); beklerken fotoğrafın üstünde tarama ışığı gezer.

    Dönüş: ([(ad, anahtar, {"r", "goruntu", "sure"}), ...], [hata metni, ...])
    """
    ayar_izi = f"|{tarih}|{yontem}|{grup}|{k}|{menu_kisiti}|{bolme_ipucu}|{ayar['knn_kiyas']}"
    onbellek = st.session_state.setdefault("tepsi_onbellek", {})
    yer, sonuclar, hatalar = st.empty(), [], []
    ekrandakiler = {hashlib.md5(veri).hexdigest() + ayar_izi for _, veri in fotolar}
    for i, (ad_, veri) in enumerate(fotolar):
        anahtar = hashlib.md5(veri).hexdigest() + ayar_izi
        if anahtar not in onbellek:
            goruntu = bayttan_goruntu(veri)
            if goruntu is None:
                hatalar.append(f"{ad_} açılamadı. JPG, PNG ya da WEBP biçiminde bir fotoğraf seçin.")
                continue
            kacinci = f" ({i + 1}/{len(fotolar)})" if len(fotolar) > 1 else ""
            yer.html(parcalar.tarama(jpeg_veri(goruntu, 900, 74), f"Tepsi inceleniyor{kacinci}",
                                     "Köşeler aranıyor, bölmeler ayrılıyor, yemekler tanınıyor."))
            t0 = time.time()
            try:
                r = tepsiyi_analiz_et(goruntu, modelleri_hazirla())
            except ValueError:
                hatalar.append(f"{ad_} içinde tepsi bulunamadı. Tepsinin dört köşesi de görünecek şekilde, üstten "
                               "yeniden çekin.")
                continue
            onbellek[anahtar] = {"r": r, "goruntu": goruntu, "sure": time.time() - t0}
            for eski in [a for a in onbellek if a not in ekrandakiler][:max(len(onbellek) - ONBELLEK_BOYU, 0)]:
                del onbellek[eski]
        sonuclar.append((ad_, anahtar, onbellek[anahtar]))
    yer.empty()
    return sonuclar, hatalar


def tepsi_sonucu(fotolar):
    sonuclar, hatalar = fotolari_analiz_et(fotolar)
    if not sonuclar:
        st.session_state.update(fotolar=[], tepsi_hatasi=" ".join(hatalar))
        st.rerun()
    for h in hatalar:
        st.warning(h)
    if max(y["r"]["tespit"]["tespit"].get("benzerlik_ince_ayar", 1) for _, _, y in sonuclar) < TEPSI_UYUM_SINIRI:
        st.warning("Bu fotoğrafta tabldot tepsisi seçilemedi, aşağıdaki sonuç büyük olasılıkla yanlış. Tek bir yemeğin "
                   "fotoğrafıysa Yemek tanıma sayfasını kullanın.")
    anahtar = "+".join(sorted(a for _, a, _ in sonuclar))
    bolmeler = tepsileri_birlestir([x["r"]["bolmeler"] for _, _, x in sonuclar])
    no = min(st.session_state.get("gosterilen_foto") or 0, len(sonuclar) - 1)
    ad_, foto_anahtari, x = sonuclar[no]
    r = x["r"]
    st.session_state.update(son_duz=r["ara"]["duzeltilmis"], son_uzaklik=r["ara"]["uzaklik"])

    sahne_anahtari = f"{anahtar}#{foto_anahtari}"
    if "sahne" not in x or x["sahne"]["anahtar"] != sahne_anahtari:
        x["sahne"] = sahne_verisi(sahne_anahtari, x["goruntu"], r, bolmeler, bilgi, ad, menu_kontrol_metni)
    izlenen = st.session_state.setdefault("izlenen_sahneler", set())
    x["sahne"]["oynatma"] = "sonuc" if sahne_anahtari in izlenen else "hizli" if izlenen else "yavas"
    izlenen.add(sahne_anahtari)

    kayitli = st.session_state.setdefault("kaydedilenler", set())
    kayit_anahtari = (tarih, anahtar)
    kayit = {"sayi": len(menu_mod.gunun_tepsileri(baglanti, tarih))} if kayit_anahtari in kayitli else None
    basilan = bilesenler.sahne(x["sahne"], parcalar.tarih_yaz(tarih, gun=False), kayit)
    if basilan == "kaydet" and kayit is None:
        menu_mod.sonuc_kaydet(baglanti, tarih, " + ".join(a for a, _, _ in sonuclar), bolmeler)
        kayitli.add(kayit_anahtari)
        st.rerun()
    if basilan == "rapor":
        st.switch_page(SAYFALAR["rapor"])
    if basilan == "yeni":
        st.session_state["fotolar"] = []
        st.rerun()

    if len(sonuclar) > 1:
        st.segmented_control("Sahnedeki fotoğraf", range(len(sonuclar)), key="gosterilen_foto", default=no,
                             format_func=lambda i: f"{i + 1}. fotoğraf", required=True)
    if len(sonuclar) == 1 and egim_orani(r["tespit"]["koseler_orijinal"]) > EGIK_SINIRI:
        st.info("Fotoğraf belirgin eğik. Püre ve şnitzel gibi yüksek yemekler eğik bakınca yandan da görünür ve "
                "olduğundan büyük ölçülür. Tam üstten çekin ya da aynı tepsinin birkaç fotoğrafını birlikte yükleyin.")
    with st.container(key="gun-satiri", horizontal=True, vertical_alignment="center"):
        gun_sec("Tepsinin günü", gizli=True)
        st.html(f'<p class="soluk">Menü: {parcalar.e(menu_yazisi())}</p>')
    ayrintili_tablo(bolmeler, len(sonuclar))
    ara_adimlar(r, x["goruntu"], x["sure"])


def ayrintili_tablo(bolmeler, foto_sayisi):
    with st.expander("Ölçümün ayrıntıları"):
        m = modelleri_hazirla()
        satirlar = []
        for bolme, s in bolmeler.items():
            satir = {"Bölme": BOLME_ADLARI.get(bolme, bolme),
                     "Yemek": ad(s["sinif"]) if s["sinif"] else "",
                     "Durum": s.get("doluluk_adi") or "",
                     "Kalan %": "" if s.get("kalan_olculemedi") else virgullu(s["kalan_yuzde"], 0),
                     "Kalan nasıl ölçüldü": KALAN_YONTEMI_METNI.get(s.get("kalan_yontemi"), "")
                     + (" (çorba kenar kontrolüyle düzeltildi)" if s.get("doluluk_duzeltildi") else ""),
                     "Çorba kenarı (px)": virgullu(s.get("corba_kenar_px"), 0),
                     "Menü kontrolü": menu_kontrol_metni(s) if s["sinif"] else "",
                     "Güven": virgullu(s["guven"], 2) if s["sinif"] else "",
                     "YOLO ilk 3": ", ".join(f"{ad(c)} %{100 * p:.0f}" for c, p in (s.get("ilk5") or [])[:3])}
            if foto_sayisi > 1:
                satir["Fotoğraf başına kalan %"] = ", ".join(f"{v:.0f}" for v in s.get("kalan_degerleri", []))
            if m.yolo is not None and m.knn_gercek:
                satir["k-NN (kıyas)"] = ad(s["knn_sinif"])
            satirlar.append(satir)
        st.dataframe(pd.DataFrame(satirlar), hide_index=True)
        st.markdown("""
- **Durum:** doluluk modeli bölmenin tamamına bakıp hiç yenmemiş, az yenmiş ya da bitmiş der.
- **Kalan:** bitmiş %0, hiç yenmemiş %100. Az yenmişte yemeğin alanı, o yemeğin tam porsiyon alanıyla oranlanır;
  alanı ölçülemeyen yemeklerde (pilav, yoğurt, açık renkli çorba) tipik değer olan %49 yazılır. Yüzde açıya ve ışığa
  göre 10-15 puan oynayabilir, seviye çok daha kararlıdır.
- **Çorba kenarı:** model çorbaya hiç yenmemiş derse çorba yüzeyinin bölme kenarından uzaklığı ölçülür. 52 pikselden
  fazlaysa eğimli duvar görünüyor, yani seviye düşmüştür; bölme az yenmiş sayılır.""")


def ara_adimlar(r, goruntu, sure):
    with st.expander("Görüntü işlemenin ara adımları"):
        ara, koseler = r["ara"], r["tespit"]["koseler_orijinal"]
        cizili = goruntu.copy()
        cv2.polylines(cizili, [np.int32(koseler)], True, (196, 73, 33), max(4, cizili.shape[1] // 200))
        resimler = [(cizili, "1. Fotoğraf ve bulunan tepsi"),
                    (ara["duzeltilmis"], "2. Perspektif düzeltme (1200×800)"),
                    (ara["on_beyaz_dengesi"], "3. Gauss süzgeci ve gray-world beyaz dengesi"),
                    (bolmeleri_ciz(ara["duzeltilmis"], bilgi), "4. Bölme şablonu"),
                    (cv2.applyColorMap(ara["uzaklik"], cv2.COLORMAP_INFERNO), "5. Çelikten renk uzaklığı (Lab)"),
                    (maskeleri_ciz(ara["duzeltilmis"], ara["maskeler"]), "6. Yemek maskeleri (Otsu, histerezis, morfoloji)")]
        for bas in (0, 3):
            for sutun, (g, yazi) in zip(st.columns(3), resimler[bas:bas + 3]):
                sutun.image(rgb(g), caption=yazi)
        st.write("Modele giden bölme görüntüleri:")
        for sutun, bolme in zip(st.columns(len(r["bolmeler"])), r["bolmeler"]):
            sutun.image(rgb(bolme_kirpimi(ara["on_beyaz_dengesi"], bilgi, bolme)), caption=BOLME_ADLARI.get(bolme, bolme))
        st.caption(f"Analiz {virgullu(sure, 1)} saniye sürdü. Tepsinin karşılıklı kenarlarının oranı "
                   f"{virgullu(egim_orani(koseler), 2)}; tam üstten çekimde 1,00 olur.")
        st.json({"bolmeler": r["bolmeler"], "tespit": {k_: v for k_, v in r["tespit"].items() if k_ != "koseler"}},
                expanded=False)


def tepsi_sayfasi():
    fotolar = st.session_state.get("fotolar")
    if fotolar:
        tepsi_sonucu(fotolar)
    else:
        karsilama()


# --------------------------------------------------------------------------
# Gün sonu raporu
# --------------------------------------------------------------------------
def gunun_klasoru():
    """data/gercek/<gün> klasöründeki tepsi fotoğrafları (toplu analiz için)."""
    klasor = VERI / "gercek" / str(tarih)
    return sorted(p for p in klasor.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if klasor.is_dir() else []


def toplu_analiz(fotolar, yer):
    """Fotoğrafları sırayla analiz edip güne kaydeder; duvardaki boş tepsiler canlı olarak dolar."""
    m, ilerleme, hatalar = modelleri_hazirla(), st.progress(0.0, text="Başlıyor"), []
    for i, yol in enumerate(fotolar):
        ilerleme.progress(i / len(fotolar), text=f"{i + 1}. tepsi inceleniyor (toplam {len(fotolar)})")
        try:
            r = tepsiyi_analiz_et(bayttan_goruntu(yol.read_bytes()), m)
        except (ValueError, cv2.error) as hata:
            hatalar.append(f"{yol.name}: {hata}")
            continue
        menu_mod.sonuc_kaydet(baglanti, tarih, yol.name, r["bolmeler"])
        kayitli = menu_mod.gunun_tepsileri(baglanti, tarih)
        yer.html(parcalar.tepsi_duvari(kayitli, ad, toplam=len(kayitli) + len(fotolar) - i - 1, canli=True))
    if hatalar:
        st.session_state["toplu_hatalar"] = hatalar
    st.rerun()


def servis_sayisi_sec():
    """Elle girilen servis (kişi) sayısı; girilmezse analiz edilen tepsi sayısı kullanılır (None)."""
    kayitli = menu_mod.servis_sayisi_oku(baglanti, tarih)
    yazi = f"{kayitli:,} kişiye yemek verildi".replace(",", ".") if kayitli else "Kaç kişiye yemek verildi?"
    with st.popover(yazi):
        st.write("Girerseniz tepsilerin ortalaması bu kadar kişiye genellenir.")
        elle = st.checkbox("Kişi sayısını gir", value=kayitli is not None, key=f"servis_elle_{tarih}")
        sayi = int(st.number_input("O gün yemek verilen kişi", min_value=1, step=100, value=int(kayitli or 3000),
                                   disabled=not elle, key=f"servis_{tarih}"))
    yeni = sayi if elle else None
    if yeni != kayitli:
        menu_mod.servis_sayisi_yaz(baglanti, tarih, yeni)
        st.rerun()
    return yeni


def analiz_goster(a):
    """gunluk_analiz çıktısı: yemek başına beğeni ve israf çubukları, tablolar. Dönüş: (beğeni, israf) tabloları."""
    sol, sag = st.columns(2, gap="large")
    sol.html("<h2>Hangi yemek ne kadar yendi?</h2>" + parcalar.begeni_cubuklari(a["begeni_siralamasi"]))
    sag.html("<h2>En çok ne çöpe gitti?</h2>" + parcalar.israf_cubuklari(a["yemekler"]))
    begeni = pd.DataFrame([{
        "Yemek": y["ad"] + ("" if y["menude"] else " (menüde yok)"), "Yenen %": y["yenen_yuzde"], "Beğeni": y["begeni"],
        "Hiç dokunulmamış tepsi %": y["dokunulmamis_orani"], "Görüldüğü tepsi": y["gorulen_tepsi"],
    } for y in a["begeni_siralamasi"]])
    israf = pd.DataFrame([{
        "Yemek": y["ad"], "Porsiyon başına kalan %": y["ortalama_kalan_yuzde"], "± (%95)": y["guven_araligi_yuzde"],
        "Çöpe giden porsiyon": round(y["cope_giden_porsiyon"]), "Çöpe giden kg": y["cope_giden_kg"],
        "Servis kg": y["servis_kg"], "Gramaj (g)": y["gramaj_g"], "Tamamen yenen tepsi %": y["bos_tepsi_orani"],
    } for y in a["yemekler"]])
    with st.expander("Tablolar ve hesabın ayrıntıları"):
        st.write(a["ozet"])
        st.dataframe(begeni, hide_index=True, column_config={
            "Yenen %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
        st.dataframe(israf, hide_index=True)
        st.markdown("""
- **Beğeni:** yenen oran %90 ve üstüyse sevildi, %70-90 arası orta, %70'in altı sevilmedi. Çubuklardaki iki çizgi bu
  eşiklerdir (Brezilya okul yemeği programı PNAE'nin artık yöntemiyle kabul testi).
- **Menü:** menüdeki yemek bir tepside görülmediyse o tepside bitirilmiş sayılır. Menüde olmayan yemekler yalnızca
  görüldükleri tepsilerden hesaplanır; menüdeki yemek hiç görülmezse yerine sık tanınan menü dışı yemek sayılır.
- **Tepsi sayısı:** her fotoğraf bir tepsi sayılır. Aynı tepsinin birkaç fotoğrafını Tepsi sayfasında birlikte
  yüklerseniz tek kayıt olur; klasörden toplu analizde ayrı ayrı sayılırlar.
- **Kilogram:** porsiyon gramajları `data/menu/gramajlar.json` dosyasındaki varsayılan değerlerdir; yemekhaneden
  alınıp güncellenince kilogramlar da doğrulaşır.""")
        if a.get("nadir_tanimalar"):
            st.caption("Tek tük tanınan, sıralamaya alınmayan yemekler: " + ", ".join(
                f"{v['ad']} ({v['gorulen_tepsi']} tepsi)" for v in a["nadir_tanimalar"]))
    return begeni, israf


def bos_rapor(fotolar):
    """Günün kayıtlı tepsisi yokken: klasörde fotoğraf varsa hepsini analiz etme daveti, yoksa ne yapılacağı."""
    gun = parcalar.tarih_yaz(tarih, gun=False)
    if not fotolar:
        st.html(f"<h2>{gun} için henüz tepsi eklenmedi</h2><p class='giris'>Tepsi sayfasında bir fotoğrafı analiz edip "
                "bu güne ekleyin. Her eklediğiniz tepsi raporda birikir.</p>")
        if st.button("Tepsi sayfasına git", type="primary"):
            st.switch_page(SAYFALAR["tepsi"])
        return
    st.html(f"<h2>{gun} günü çekilen {len(fotolar)} tepsi fotoğrafı var</h2><p class='giris'>Hepsini analiz edince günün "
            "raporu çıkar: hangi yemek sevildi, hangisi çöpe gitti. Tepsi başına birkaç saniye sürer.</p>")
    basildi = st.button(f"{len(fotolar)} tepsiyi analiz et", type="primary")
    yer = st.empty()
    yer.html(parcalar.tepsi_duvari([], ad, toplam=len(fotolar)))
    if basildi:
        toplu_analiz(fotolar, yer)


def rapor_sayfasi():
    sol, sag = st.columns([2.4, 1], vertical_alignment="bottom")
    sol.html("<h1>Gün sonu raporu</h1>")
    with sag:
        gun_sec()
    for h in st.session_state.pop("toplu_hatalar", []):
        st.warning(f"Analiz edilemedi: {h}")
    tepsiler = menu_mod.gunun_tepsileri(baglanti, tarih)
    fotolar = gunun_klasoru()
    if not tepsiler:
        bos_rapor(fotolar)
        return

    a = gunluk_analiz(tepsiler, gunun, menu_mod.servis_sayisi_oku(baglanti, tarih), adlar=adlar)
    if a["yemekler"]:
        st.html(parcalar.rapor_ozeti(a))
    servis_sayisi_sec()
    st.html(f"<h2>Günün {len(tepsiler)} tepsisi</h2>" + parcalar.DUVAR_ACIKLAMASI)
    yer = st.empty()
    yer.html(parcalar.tepsi_duvari(tepsiler, ad))
    kalanlar = [f for f in fotolar if f.name not in menu_mod.gunun_kaynaklari(baglanti, tarih)]
    if kalanlar and st.button(f"Klasördeki {len(kalanlar)} tepsiyi de analiz et"):
        toplu_analiz(kalanlar, yer)
    if not a["yemekler"]:
        st.info("Bu tepsilerde tanınan yemek yok. Üstünde yemek kalan tepsiler ekledikçe rapor oluşur.")
    else:
        rapor_indir(a, *analiz_goster(a))
    with st.expander("Bu günün kayıtlarını sil"):
        st.write(f"{parcalar.tarih_yaz(tarih)} gününe eklenen {len(tepsiler)} tepsi rapordan silinir. Fotoğraflar silinmez.")
        if st.checkbox("Geri alınamayacağını biliyorum", key=f"sil_onay_{tarih}") and st.button("Kayıtları sil"):
            menu_mod.gunun_sonuclarini_sil(baglanti, tarih)
            st.session_state["kaydedilenler"] = set()
            st.rerun()


def rapor_indir(a, begeni, israf):
    try:
        tablolar = f"\n{begeni.to_markdown(index=False)}\n\n{israf.to_markdown(index=False)}\n"
    except ImportError:                      # pandas.to_markdown "tabulate" ister
        tablolar = ""
    with st.container(horizontal=True):
        st.download_button("Raporu indir (Markdown)", f"# Gün sonu raporu {tarih}\n\n{a['ozet']}\n{tablolar}",
                           file_name=f"gun_raporu_{tarih}.md", mime="text/markdown")
        st.download_button("Beğeni tablosunu indir (CSV)", begeni.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"begeni_{tarih}.csv", mime="text/csv")


# --------------------------------------------------------------------------
# Yemek tanıma (tabldot dışı)
# --------------------------------------------------------------------------
def yemek_ornekleri():
    """src/static/ornek/ içindeki yemek kırpımları; dosya adı sınıf adıdır (tools/site_gorselleri.py üretir)."""
    return [{"id": y.name, "ad": ad(y.stem), "resim": jpeg_veri(bayttan_goruntu(y.read_bytes()), 300, 80)}
            for y in sorted((STATIK / "ornek").glob("*.jpg"))]


def yemek_sayfasi():
    yemek_sayisi = len(kapsam())
    st.html(f'<h1>Bu hangi yemek?</h1><p class="giris">Tepsi şart değil, tek bir yemeğin fotoğrafı yeter. Model Türk '
            f"mutfağından {yemek_sayisi} yemek tanıyor.</p>")
    model = yolo_modeli(mtime(MODEL_YOLU)) if model_var else None
    if model is None:
        st.error("YOLO modeli yüklenemedi. `models/yemek_yolo_cls.onnx` dosyası yerinde mi, onnxruntime kurulu mu bakın.")
        return
    foto = st.session_state.get("yemek_foto")
    sol, sag = st.columns([1, 1.12], gap="large", vertical_alignment="center" if foto else "top")
    if foto is None:
        with sol.container(key="tabak-yukle"):
            st.html("<h3>Yemeğin fotoğrafını yükleyin</h3>")
            yuklenen = yukleme_alani("Yemek fotoğrafı", "yemek", coklu=False)
        with sag:
            st.html("<h3>Fotoğrafınız yoksa bizim tepsilerden birini deneyin</h3>")
            ornek = bilesenler.galeri(yemek_ornekleri(), key="yemek_galerisi")
        if yuklenen or ornek:
            st.session_state["yemek_foto"] = yuklenen[0] if yuklenen else (ornek, (STATIK / "ornek" / ornek).read_bytes())
            st.session_state["yukleme_no"] = st.session_state.get("yukleme_no", 0) + 1
            st.rerun()
    else:
        yemek_sonucu(model, foto, sol, sag)
    with st.expander(f"Hangi yemekleri tanıyor? ({yemek_sayisi} yemek)"):
        st.dataframe(pd.DataFrame([{"Yemek": ad(t["sinif"]), "Eğitim görseli": t["egitim_gorseli"],
                                    "Doğrulama F1": t["f1"]} for t in kapsam()]).sort_values(
                                        "Yemek", key=lambda sutun: sutun.map(menu_mod.tr_sira_anahtari)),
                     hide_index=True)


def yemek_sonucu(model, foto, sol, sag):
    goruntu = bayttan_goruntu(foto[1])
    if goruntu is None:
        st.error("Bu dosya açılamadı. JPG, PNG ya da WEBP biçiminde bir fotoğraf seçin.")
        st.session_state["yemek_foto"] = None
        return
    resim = jpeg_veri(goruntu, 800, 82)
    tabak = sol.empty()
    anahtar = hashlib.md5(foto[1]).hexdigest()
    if st.session_state.get("yemek_tahmini", {}).get("anahtar") != anahtar:
        tabak.html(parcalar.tabak(resim, tariyor=True))
        kapi = kapi_modeli(mtime(KAPI_MODELI))
        kapi_yemek, kapi_p = kapi.yemek_mi(goruntu) if kapi is not None else (True, None)
        st.session_state["yemek_tahmini"] = {"anahtar": anahtar, "r": genel_tahmin(model, goruntu, aday_sayisi=5),
                                             "kapi_yemek": kapi_yemek, "kapi_p": kapi_p}
    t = st.session_state["yemek_tahmini"]
    r, kapi_p = t["r"], t["kapi_p"]
    tabak.html(parcalar.tabak(resim))
    with sag:
        baslik, aciklama = None, None
        if not t["kapi_yemek"]:
            baslik = "Bu bir yemek değil"
            aciklama = (f"Fotoğrafta yemek ya da içecek olma olasılığı %{100 * kapi_p:.0f}. Tek bir yemeğin fotoğrafını "
                        "yükleyin.")
        elif r["bos"]:
            baslik, aciklama = "Yemek görünmüyor", "Boş bir tabak ya da boş bir bölme gibi duruyor."
        elif r["yemek_degil"]:
            baslik = "Tanınamadı"
            aciklama = "Bildiği yemeklerin hiçbirine benzemiyor. Yemeği yakından ve tek başına çekip yeniden deneyin."
        if baslik:
            st.html(f'<p class="tahmin-adi">{baslik}</p><p class="giris">{aciklama}</p>')
        else:
            sinif, p = r["adaylar"][0]
            st.html(f'<p class="tahmin-adi">{parcalar.e(ad(sinif))}</p>' + parcalar.tahmin_cubuklari(r["adaylar"], ad))
            if not r["emin"]:
                st.warning("Model emin değil. Fotoğrafta birden çok yemek varsa yalnızca birini kadraja alın; tabldot "
                           "tepsisi için Tepsi sayfasını kullanın.")
        if st.button("Başka fotoğraf dene", type="primary"):
            st.session_state["yemek_foto"] = None
            st.rerun()
    with st.expander("Model bu fotoğrafı nasıl gördü?"):
        for sutun, (ad_, g) in zip(st.columns(3), r["gorunumler"].items()):
            sutun.image(rgb(g), caption={"orta": "Ortadan kırpım", "tamami": "Tamamı (kareye doldurulmuş)",
                                         "ayna": "Ayna görüntüsü"}[ad_])
        st.caption("Tahmin bu üç görünümün ortalamasıdır. Yemek mi, değil mi kontrolü: " + (
            f"ayrı bir model yemek olma olasılığını %{100 * kapi_p:.0f} buldu." if kapi_p is not None else
            "kapı modeli kurulu değil, yalnızca güven eşiği kullanılıyor (README: Yemek dışı fotoğraflar)."))


# --------------------------------------------------------------------------
# Yöntem ve doğruluk
# --------------------------------------------------------------------------
def hizli_analiz(duz, gunun_menusu, m):
    """Sentetik tepsiyi perspektif adımı olmadan analiz eder (yalnızca segmentasyon + tanıma)."""
    _, adimlar = on_isle(duz, maske=duvar)
    wb = adimlar["beyaz_dengesi"]
    izinli = {b: izinli_siniflar(b, gunun_menusu if menu_kisiti else None, bolme_ipucu) for b in BOLME_ADLARI}
    acik = [b for b, s in izinli.items() if s is None or set(s) & m.acik_renkli]
    gunun_set = {y["sinif"] for y in gunun_menusu if y["kategori"] != "icecek"}
    seg = yemek_segmentasyonu(wb, bilgi, acik_renkli=acik)
    tanima = bolmeleri_tani(wb, seg["maskeler"], izinli, m.knn, grup, m.yolo, gunun=gunun_set, bilgi=bilgi)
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
    for dosya, baslik in (("internet_testi.md", "İnternet fotoğraflarıyla test"), ("ekmek_testi.md", "Ekmek testi")):
        if (CIKTILAR / dosya).exists():
            with st.expander(baslik):
                md_goster(CIKTILAR / dosya)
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
    st.write("Seçilen günün menüsüyle sentetik tepsiler üretilir, her biri analiz edilir ve günlük analiz çıkarılır. "
             "Sentetik veride gerçek değerler bilindiği için tahmin ile gerçek yan yana gösterilir.")
    gun_sec()
    a1, a2, a3, a4 = st.columns(4)
    adet = a1.number_input("Tepsi sayısı", 10, 500, 100, step=10)
    sim_servis = a2.number_input("Servis sayısı (genelleme)", 0, 100000, 3000, step=100,
                                 help="0: tepsi sayısı kullanılır")
    tohum = a3.number_input("Rastgelelik tohumu", 0, 9999, 0)
    tam_hat = a4.checkbox("Tam hat (yavaş)", value=False,
                          help="Fotoğraf + tepsi tespiti dahil; kapalıyken perspektif adımı atlanır (~10 kat hızlı).")
    if st.button("Simülasyonu çalıştır", type="primary"):
        m = modelleri_hazirla(knn_iste=True)
        rng = np.random.default_rng(int(tohum))
        ilerleme = st.progress(0.0, text="Başlıyor...")
        kayitlar, ornekler, tah_tepsi, ger_tepsi = [], [], [], []
        for i in range(int(adet)):
            foto, duz, _, gercek = tepsi_uret(gunun, rng, sablon_renkli, bilgi)
            if tam_hat:
                tahmin = analiz_et(foto, gunun, m.knn, grup=grup, menu_kisiti=menu_kisiti, bolme_ipucu=bolme_ipucu,
                                   ay_menusu=None, bilgi=bilgi, sablon=sablon_gri,
                                   acik_renkli_siniflar=m.acik_renkli, yolo=m.yolo)["bolmeler"]
            else:
                tahmin = hizli_analiz(duz, gunun, m)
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
        if yontem == "YOLO":
            m2.metric("k-NN doğruluğu (kıyas)", f"%{100 * (dolu.gercek_sinif == dolu.knn_sinif).mean():.1f}")
        m3.metric("Kalan oran hatası (MAE)", f"{(df.tahmin_kalan - df.gercek_kalan).abs().mean():.1f} puan")
        st.subheader("Günlük analiz (sentetik tepsiler, tahmin)")
        if a_tah["yemekler"]:
            st.html(parcalar.rapor_ozeti(a_tah))
            analiz_goster(a_tah)
        st.subheader("Tahmin ile gerçek")
        gercek_y = {y["sinif"]: y for y in a_ger["yemekler"]}
        st.dataframe(pd.DataFrame([{
            "Yemek": y["ad"],
            "Kalan % (tahmin)": y["ortalama_kalan_yuzde"],
            "Kalan % (gerçek)": gercek_y.get(y["sinif"], {}).get("ortalama_kalan_yuzde"),
            "Çöpe giden kg (tahmin)": y["cope_giden_kg"],
            "Çöpe giden kg (gerçek)": gercek_y.get(y["sinif"], {}).get("cope_giden_kg"),
        } for y in a_tah["yemekler"]]), hide_index=True)
        if st.button("Simülasyon tepsilerini bu günün raporuna ekle"):
            for t in st.session_state["sim_tah"]:
                menu_mod.sonuc_kaydet(baglanti, tarih, "simulasyon", t)
            st.success(f"{len(st.session_state['sim_tah'])} tepsi {parcalar.tarih_yaz(tarih, gun=False)} raporuna eklendi.")


def ayarlar_bolumu():
    """Tanıma ayarları (seçimler bütün sayfalarda geçerli)."""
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
    yeni["knn_kiyas"] = a1.checkbox("Tepsilerde k-NN tahminini de göster", value=ayar["knn_kiyas"],
                                    help="Ölçümün ayrıntılarına k-NN sütunu ekler. İlk seferde bütün referans "
                                         "görselleri okunur, uzun sürebilir.")
    gruplar = ["renk+doku", "renk", "doku"]
    yeni["grup"] = a2.selectbox("k-NN öznitelikleri", gruplar, index=gruplar.index(grup))
    yeni["k"] = a2.slider("k-NN komşu sayısı", 1, 15, k, step=2)
    if yeni != ayar:
        st.session_state["ayar"] = yeni
        st.rerun()


def genel_sonuclar():
    """Ölçülen dört sonuç (test çıktılarından okunur)."""
    model_bilgi = json_oku(MODEL_YOLU.with_suffix(".json"))
    gercek, internet = son_modelin_testi("gercek_tepsi_testi.md"), son_modelin_testi("internet_testi.md")
    kalan = json_oku(CIKTILAR / "kalan_testi.json").get("ozet", {})
    kalan = kalan.get("hibrit_kenar") or kalan.get("hibrit") or {}
    satirlar = []
    n = len([c for c in model_bilgi.get("siniflar", []) if c != "bos_bolme"])
    if n:
        satirlar.append((parcalar.sayan(n), "yemek tanıyor", "Türk mutfağından, yemekhane menüsündekiler dahil"))
    if gercek:
        yuzde, dogru, toplam = gercek[0]
        satirlar.append((parcalar.sayan(yuzde, "%"), "doğru tanıma, yemekhane tepsilerinde",
                         f"yemek bulunan {toplam} bölmenin {dogru} tanesinde, menüye bakmadan"))
    if internet:
        yuzde, dogru, toplam = internet[0]
        satirlar.append((parcalar.sayan(yuzde, "%"), "doğru tanıma, internet fotoğraflarında",
                         f"eğitimde kullanılmayan {toplam} fotoğraf; doğru yemek %{internet[1][0]:.0f} oranında ilk 5 "
                         "tahminin içinde"))
    if kalan:
        satirlar.append((parcalar.sayan(100 * kalan["dogruluk"], "%"), "doğru doluluk seviyesi",
                         f"hiç yenmemiş, az yenmiş ya da bitmiş; makro F1 {virgullu(kalan['makro_f1'], 2)}"))
    st.html('<ul class="sonuclar">' + "".join(
        f'<li><span class="buyuk">{a}</span><span><strong>{b}</strong><span class="soluk">{c}</span></span></li>'
        for a, b, c in satirlar) + "</ul>")


# İşlem hattı: (src/static/hat/ içindeki resim, başlık, açıklama); resimler tools/site_gorselleri.py ile üretilir
HAT = [
    ("1_kose", "Tepsiyi bul", "Kenarlar ve çelik rengi dört köşeyi verir. Dört yön ve ayna görüntüsü denenir, şablona en "
     "iyi uyan seçilir."),
    ("2_duz", "Perspektifi düzelt", "Homografi tepsiyi tam üstten bakışa çevirir. Gauss süzgeci gürültüyü, gray-world "
     "beyaz dengesi ışığın rengini giderir."),
    ("3_isi", "Çelikten ayır", "Her pikselin Lab renk uzayında çeliğe uzaklığı ölçülür. Açık yerler yemek."),
    ("4_maske", "Yemek alanını çıkar", "Otsu eşiği ve histerezis yemeği seçer, morfoloji delikleri ve benekleri temizler."),
    ("5_kirpim", "Yemeği tanı", "Her bölme YOLO sınıflandırıcısına gider. Transfer öğrenmeyle eğitildi, kendi "
     "tepsilerimizden kırpımlarla ince ayar yapıldı."),
    ("6_sonuc", "Ne kadar kaldı?", "Doluluk modeli seviyeyi söyler, alan oranı yüzdeyi inceltir, çorbada kenar kontrolü "
     "yapılır. Gün sonunda hepsi toplanır."),
]


def yontem_sayfasi():
    st.html("<h1>Nasıl çalışıyor, ne kadar doğru?</h1>")
    genel_sonuclar()
    adimlar = [(jpeg_veri(bayttan_goruntu((STATIK / "hat" / f"{dosya}.jpg").read_bytes()), 640, 84), baslik, metin)
               for dosya, baslik, metin in HAT if (STATIK / "hat" / f"{dosya}.jpg").exists()]
    st.html("<h2>Bir fotoğraf altı adımda sonuca dönüşür</h2>")
    st.html('<ol class="hat">' + "".join(f'<li><img src="{resim}" alt=""><h3>{b}</h3><p>{m}</p></li>'
                                         for resim, b, m in adimlar) + "</ol>")
    st.html("<h2>Testler, karşılaştırmalar, ayarlar</h2>")
    icerik = {"Yemek tanıma": tanima_dogrulugu, "Ne kadar kaldı": kalan_dogrulugu, "Yemek kapsamı": kapsam_sayfasi,
              "Algoritma karşılaştırma": algoritma_karsilastirma, "Gün simülasyonu": simulasyon,
              "Ayarlar": ayarlar_bolumu}
    for sekme, goster in zip(st.tabs(list(icerik), on_change="rerun", key="yontem_sekmesi"), icerik.values()):
        if sekme.open:                              # kapalı sekmenin işi yapılmaz (simülasyon k-NN ister, yavaştır)
            with sekme:
                goster()


# --------------------------------------------------------------------------
# Sayfalar ve menü
# --------------------------------------------------------------------------
SAYFALAR = {
    "tepsi": st.Page(tepsi_sayfasi, title="Tepsi", icon=":material/grid_view:", url_path="tepsi", default=True),
    "rapor": st.Page(rapor_sayfasi, title="Gün sonu", icon=":material/bar_chart:", url_path="gun-sonu"),
    "yemek": st.Page(yemek_sayfasi, title="Yemek tanıma", icon=":material/restaurant:", url_path="yemek"),
    "yontem": st.Page(yontem_sayfasi, title="Yöntem", icon=":material/science:", url_path="yontem"),
}
secili_sayfa = st.navigation(list(SAYFALAR.values()), position="hidden")
with st.container(key="menu", horizontal=True):
    st.html(f'<div class="marka">{parcalar.LOGO}<span>Tabldot israf analizi</span></div>')
    for ad_, sayfa in SAYFALAR.items():
        with st.container(key="menu-acik" if sayfa == secili_sayfa else f"menu-{ad_}", width="content"):
            st.page_link(sayfa)
secili_sayfa.run()
