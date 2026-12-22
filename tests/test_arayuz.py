"""Sitenin Streamlit'ten bağımsız parçaları: sahne verisi, küçük tepsiler, çubuklar, stil dosyası kuralları."""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from src.arayuz import parcalar
from src.arayuz.sahne_verisi import bolme_verisi, isi_haritasi, maske_yolu, sahne_verisi, tepsi_basligi

KLASOR = Path(parcalar.__file__).resolve().parent
KUTU = [245, 30, 800, 305]


def ad(sinif):
    return {"mercimek_corbasi": "Mercimek Çorbası", "ekmek": "Ekmek"}.get(sinif, sinif)


def bolme(sinif="mercimek_corbasi", doluluk="kismen", kalan=49.0, **ek):
    return {"sinif": sinif, "doluluk": doluluk, "doluluk_adi": {"dolu": "Hiç yenmemiş", "kismen": "Az yenmiş",
            "bitmis": "Bitmiş"}.get(doluluk), "kalan_yuzde": kalan, "ilk5": [(sinif, 0.9), ("ekmek", 0.05)], **ek}


class Denge(HTMLParser):
    """Açılan her etiket kapanıyor mu?"""
    def __init__(self, metin):
        super().__init__()
        self.yigin, self.hata = [], []
        self.feed(metin)
        assert not self.yigin and not self.hata, (self.yigin, self.hata)

    def handle_starttag(self, etiket, _):
        if etiket != "img":
            self.yigin.append(etiket)

    def handle_endtag(self, etiket):
        if not self.yigin or self.yigin.pop() != etiket:
            self.hata.append(etiket)


def test_maske_yolu_kareyi_ve_deligini_cizer_benegi_atar():
    maske = np.zeros((800, 1200), np.uint8)
    maske[100:300, 200:500] = 255
    maske[150:200, 300:400] = 0            # delik
    maske[600:605, 600:605] = 255          # benek: en küçük alandan küçük
    yol = maske_yolu(maske)
    assert yol.count("M") == 2 and yol.count("Z") == 2
    noktalar = np.array([[float(v) for v in p.split()] for p in re.findall(r"[\d.]+ [\d.]+", yol)])
    assert noktalar[:, 0].min() == 200 and noktalar[:, 0].max() == 499 and noktalar[:, 1].max() == 299
    assert maske_yolu(np.zeros((800, 1200), np.uint8)) == ""


def test_isi_haritasi_uzaklik_arttikca_parlar_ve_bos_tepside_parlamaz():
    boyali = isi_haritasi(np.array([[0, 80, 160, 255], [0, 0, 0, 255]], np.uint8))
    parlaklik = [int(boyali[0, i].sum()) for i in range(4)]
    assert parlaklik == sorted(parlaklik) and parlaklik[0] < 120 < 600 < parlaklik[3]
    gurultu = isi_haritasi(np.full((10, 10), 12, np.uint8))       # boş çelik: en yüksek değer bile düşük
    assert gurultu.max() < 130


def test_bolme_verisi_durumlari():
    d = bolme_verisi("corba", bolme(), KUTU, ad, menu_metni="Menüde yok")
    assert (d["yemek"], d["durum"], d["kalan"]) == ("Mercimek Çorbası", "kismen", 49) and d["kutu"] == [245, 30, 555, 275]
    assert d["notlar"] == ["Menüde yok"] and d["adaylar"] == [["Mercimek Çorbası", 0.9], ["Ekmek", 0.05]]
    assert bolme_verisi("corba", {"sinif": None, "model_bos_dedi": True}, KUTU, ad)["durum"] == "bos"
    t = bolme_verisi("corba", {"sinif": None, "model_bos_dedi": False, "elenen_tahmin": "ekmek"}, KUTU, ad)
    assert t["durum"] == "taninamadi" and "Ekmek" in t["notlar"][0] and t["yemek"] is None
    assert bolme_verisi("corba", bolme(doluluk=None, kalan=0.0, kalan_olculemedi=True), KUTU, ad)["kalan"] is None


def test_tepsi_basligi():
    def b(yemek, durum):
        return {"yemek": yemek, "durum": durum}
    bos, pilav, corba = b(None, "bos"), b("Pilav", "bitmis"), b("Çorba", "dolu")
    assert tepsi_basligi([bos, bos]) == "Tepside yemek yok"
    assert tepsi_basligi([bos, pilav]) == "Tepsi bitmiş"
    assert tepsi_basligi([corba, bos]) == "Çorba kalmış"
    assert tepsi_basligi([corba, pilav]) == "Yalnızca Çorba kalmış"
    assert tepsi_basligi([corba, corba, bos]) == "Tepsiye hiç dokunulmamış"
    assert tepsi_basligi([corba, corba, b(None, "taninamadi")]) == "2 bölmeye hiç dokunulmamış"
    assert tepsi_basligi([corba, corba, pilav]) == "2 bölmede yemek kalmış"


def test_sahne_verisi_json_olur_ve_koseler_orana_cevrilir():
    foto = np.full((1600, 1200, 3), 120, np.uint8)
    maske = np.zeros((800, 1200), np.uint8)
    maske[60:250, 300:700] = 1
    r = {"ara": {"duzeltilmis": np.full((800, 1200, 3), 90, np.uint8), "uzaklik": np.full((800, 1200), 40, np.uint8),
                 "maskeler": {"corba": maske}},
         "tespit": {"koseler_orijinal": [[120, 160], [1080, 160], [1080, 1440], [120, 1440]]}}
    bilgi = {"bolmeler": {"kasik_ekmek": {"kutu": [40, 30, 205, 770], "yaricap": 60},
                          "corba": {"kutu": KUTU, "yaricap": 60}}}
    v = json.loads(json.dumps(sahne_verisi("a1", foto, r, {"corba": bolme(kalan=np.float32(48.6))}, bilgi, ad)))
    assert v["koseler"] == [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]] and v["oran"] == 0.75
    assert v["sabit_kutular"] == [[40, 30, 165, 740]] and v["bolmeler"][0]["yol"].startswith("M")
    assert v["bolmeler"][0]["kalan"] == 49
    assert all(v[k].startswith("data:image/jpeg;base64,") for k in ("foto", "duz", "isi"))


def test_mini_tepsi_ve_duvar():
    t = {"corba": {"sinif": "mercimek_corbasi", "kalan_yuzde": 49.0}, "ana_yemek_1": {"sinif": "ekmek", "kalan_yuzde": 0.0},
         "ana_yemek_2": {"sinif": "ekmek", "kalan_yuzde": 100.0}, "tatli_yogurt": {"sinif": None, "kalan_yuzde": 0.0}}
    m = parcalar.mini_tepsi(t, ad, 3)
    Denge(m)
    assert m.count("<i") == 5 and '<i class="kismen" style="--k:49">' in m and '<i class="dolu" style="--k:100">' in m
    assert "3. tepsi: Mercimek Çorbası az yenmiş, Ekmek bitmiş, Ekmek hiç yenmemiş" in m
    duvar = parcalar.tepsi_duvari([t, t], ad, toplam=5, canli=True)
    Denge(duvar)
    assert duvar.count('class="mini hayalet"') == 3 and duvar.count('class="mini yeni"') == 1


def test_yemek_adi_html_olarak_calismaz():
    kotu = '<img src=x onerror="alert(1)">'
    satir = {"ad": kotu, "begeni": "Orta", "yenen_yuzde": 75.0, "gorulen_tepsi": 2, "menude": False}
    for parca in (parcalar.begeni_cubuklari([satir]),
                  parcalar.israf_cubuklari([{"ad": kotu, "cope_giden_kg": 3.44, "ortalama_kalan_yuzde": 25.0}]),
                  parcalar.tahmin_cubuklari([("x", 0.7)], lambda s: kotu),
                  parcalar.mini_tepsi({"corba": {"sinif": "x", "kalan_yuzde": 10}}, lambda s: kotu, 1)):
        Denge(parca)
        assert "<img" not in parca and "&lt;img" in parca


def test_rapor_ozeti_ek_ve_binlik_ayraci():
    a = {"toplam": {"israf_orani_yuzde": 26.8, "cope_giden_kg": 412.3}, "servis_sayisi": 3000, "n_tepsi": 25}
    h = parcalar.rapor_ozeti(a)
    Denge(h)
    assert "%27&#x27;si" in h and "412 kg" in h and "3.000 kişiye" in h
    a.update(toplam={"israf_orani_yuzde": 30.0, "cope_giden_kg": 3.44}, servis_sayisi=25)
    assert "3,4 kg" in parcalar.rapor_ozeti(a) and "25 tepsinin toplamı" in parcalar.rapor_ozeti(a)


def test_hic_gorulmeyen_yemek_sevildi_denmez():
    satir = {"ad": "Ispanak", "begeni": "Sevildi", "yenen_yuzde": 100.0, "gorulen_tepsi": 0, "menude": True}
    h = parcalar.begeni_cubuklari([satir, {**satir, "gorulen_tepsi": 4}])
    assert "Hiçbir tepside kalmamış, bitirilmiş sayıldı" in h and h.count("Sevildi") == 1 and "4 tepside görüldü" in h


def test_tarih_ve_seviye():
    assert parcalar.tarih_yaz("2026-12-14") == "14 Aralık Pazartesi"
    assert parcalar.tarih_yaz("2026-12-09", gun=False) == "9 Aralık"
    assert [parcalar.seviye(v) for v in (0, 0.4, 49, 99.6, 100)] == ["bitmis", "bitmis", "kismen", "dolu", "dolu"]


def test_stil_html_temizleyicisinden_gecer():
    """st.html, içinde "<harf" geçen bir <style> etiketini bütünüyle siler: site stilsiz kalır."""
    assert not re.search(r"<[/\w!]", (KLASOR / "stil.css").read_text(encoding="utf-8"))
