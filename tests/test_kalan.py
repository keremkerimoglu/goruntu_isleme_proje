"""Kalan miktar (src.kalan), histerezis eşikleme, tam porsiyon ölçümü ve beğeni analizi."""
import numpy as np
import pytest

from src.analiz import begeni, bulunma, gunluk_analiz
from src.kalan import kalan_tahmini, yuzdeden_seviye
from src.menu import okunur_ad
from src.segment import histerezis
from tools.kalan_degerlendir import siniflandirma_metrikleri
from tools.tam_porsiyon import hesapla

TP = {"varsayilan_oran": 0.85, "bolmeler": {"ana_yemek_1": 0.5}, "yemekler": {"snitzel": 0.5},
      "olculemeyen": ["pirinc_pilavi"], "kismen_yuzde": 49.0}


def test_histerezis_guclu_parcaya_bagli_zayiflari_tutar():
    zayif = np.zeros((20, 20), bool)
    zayif[2:8, 2:8] = True          # güçlü bir piksel içeriyor: tutulur
    zayif[12:18, 12:18] = True      # güçlü piksel yok: atılır
    guclu = np.zeros_like(zayif)
    guclu[4, 4] = True
    m = histerezis(zayif, guclu)
    assert m[2:8, 2:8].all() and not m[12:18, 12:18].any()


def test_histerezis_skimage_ile_ayni():
    """skimage.filters.apply_hysteresis_threshold 4-komşuluk kullanır."""
    filters = pytest.importorskip("skimage.filters")
    rng = np.random.default_rng(0)
    d = rng.random((60, 60))
    beklenen = filters.apply_hysteresis_threshold(d, 0.6, 0.9)
    assert np.array_equal(histerezis(d > 0.6, d > 0.9, komsuluk=4), beklenen)


def test_kalan_seviyeleri():
    assert kalan_tahmini("bitmis", 0.4, "snitzel", "ana_yemek_1", TP)["kalan_yuzde"] == 0
    assert kalan_tahmini("dolu", 0.0, "pirinc_pilavi", "ana_yemek_1", TP)["kalan_yuzde"] == 100


def test_kismen_olculebilen_yemekte_alan_orani_kirpilir():
    k = kalan_tahmini("kismen", 0.2, "snitzel", "ana_yemek_1", TP)      # 0.2 / 0.5 = %40
    assert k["kalan_yuzde"] == 40 and k["kalan_yontemi"] == "seviye+alan"
    assert kalan_tahmini("kismen", 0.49, "snitzel", "ana_yemek_1", TP)["kalan_yuzde"] == 90   # üst sınır
    assert kalan_tahmini("kismen", 0.01, "snitzel", "ana_yemek_1", TP)["kalan_yuzde"] == 10   # alt sınır


def test_kismen_olculemeyen_yemekte_tipik_deger():
    k = kalan_tahmini("kismen", 0.3, "pirinc_pilavi", "ana_yemek_1", TP)
    assert k["kalan_yuzde"] == 49 and k["kalan_yontemi"] == "seviye" and k["alan_yuzde"] is None
    assert kalan_tahmini("kismen", 0.3, "bilinmeyen", "corba", TP)["kalan_yuzde"] == 49


def test_doluluk_modeli_yoksa_alan():
    k = kalan_tahmini(None, 0.25, "snitzel", "ana_yemek_1", TP)
    assert k["kalan_yuzde"] == 50 and k["kalan_yontemi"] == "alan"
    assert kalan_tahmini(None, 0.25, "makarna", "ana_yemek_1", TP)["kalan_yuzde"] == 50  # bölme oranı 0.5


def test_yuzdeden_seviye():
    assert [yuzdeden_seviye(v) for v in (0, 14.9, 15, 84.9, 85, 100)] == \
        ["bitmis", "bitmis", "kismen", "kismen", "dolu", "dolu"]


def test_tam_porsiyon_hesapla():
    olcumler = [{"foto": "a", "bolme": "ana_yemek_1", "yemek": "snitzel", "seviye": "dolu", "oran": v}
                for v in (0.4, 0.5, 0.6)]
    olcumler += [{"foto": "b", "bolme": "corba", "yemek": "pirinc_pilavi", "seviye": "dolu", "oran": 0.02},
                 {"foto": "c", "bolme": "ana_yemek_1", "yemek": "snitzel", "seviye": "kismen", "oran": 0.2}]
    tp = hesapla(olcumler, min_oran=0.3)
    assert tp["yemekler"] == {"snitzel": 0.5}
    assert tp["olculemeyen"] == ["pirinc_pilavi"]
    assert tp["kismen_yuzde"] == 40.0 and tp["bolmeler"] == {"ana_yemek_1": 0.5}


def test_siniflandirma_metrikleri_sklearn_ile_ayni():
    metrics = pytest.importorskip("sklearn.metrics")
    g = ["dolu", "kismen", "bitmis", "bitmis", "dolu", "kismen", "bitmis"]
    t = ["dolu", "bitmis", "bitmis", "kismen", "kismen", "kismen", "bitmis"]
    m = siniflandirma_metrikleri(g, t)
    assert m["dogruluk"] == pytest.approx(metrics.accuracy_score(g, t))
    assert m["makro_f1"] == pytest.approx(metrics.f1_score(g, t, average="macro"))


def test_begeni_esikleri():
    assert [begeni(v) for v in (100, 90, 89.9, 70, 69.9, 0)] == \
        ["Sevildi", "Sevildi", "Orta", "Orta", "Sevilmedi", "Sevilmedi"]


MENU = [{"sinif": "brokoli_corbasi", "kategori": "corba", "ad": "Brokoli Çorbası"},
        {"sinif": "snitzel", "kategori": "ana", "ad": "Şnitzel"},
        {"sinif": "ayran", "kategori": "icecek", "ad": "Ayran"}]


def test_gunluk_analiz_begeni_ve_menude_olmayan():
    tepsiler = [{"corba": {"sinif": "brokoli_corbasi", "kalan_yuzde": 100.0},
                 "ana_yemek_1": {"sinif": "patates_puresi", "kalan_yuzde": 49.0}},
                {"corba": {"sinif": "brokoli_corbasi", "kalan_yuzde": 0.0},
                 "ana_yemek_1": {"sinif": "patates_puresi", "kalan_yuzde": 0.0},
                 "tatli_yogurt": {"sinif": "cay", "kalan_yuzde": 49.0}},
                {"corba": {"sinif": "brokoli_corbasi", "kalan_yuzde": 49.0},
                 "ana_yemek_2": {"sinif": "snitzel", "kalan_yuzde": 30.0}}]
    a = gunluk_analiz(tepsiler, MENU)
    y = {v["sinif"]: v for v in a["yemekler"]}
    assert y["brokoli_corbasi"]["yenen_yuzde"] == pytest.approx(100 - 149 / 3, abs=0.1)
    assert y["brokoli_corbasi"]["dokunulmamis_orani"] == pytest.approx(33.3, abs=0.1)
    assert y["snitzel"]["yenen_yuzde"] == 90 and y["snitzel"]["begeni"] == "Sevildi"
    disari = a["menude_olmayanlar"]                     # 2 tepside görüldü: listelenir
    assert [d["sinif"] for d in disari] == ["patates_puresi"]
    assert disari[0]["gorulen_tepsi"] == 2 and disari[0]["yenen_yuzde"] == 75.5
    assert disari[0]["ad"] == "Patates Püresi"
    assert [d["sinif"] for d in a["nadir_tanimalar"]] == ["cay"]      # tek tepside: yalnızca not
    assert [v["sinif"] for v in a["begeni_siralamasi"]] == ["snitzel", "brokoli_corbasi", "patates_puresi"]
    assert "En çok sevilen Şnitzel" in a["ozet"] and not a["menu_duzeltmeleri"]


def test_menude_yazan_ama_gorulmeyen_yemegin_yerine_sik_gorulen_sayilir():
    menu = [{"sinif": "mercimek_corbasi", "kategori": "corba", "ad": "Mercimek Çorbası"},
            {"sinif": "ispanak", "kategori": "ana", "ad": "Ispanak"}]
    tepsiler = [{"corba": {"sinif": "mercimek_corbasi", "kalan_yuzde": 0.0},
                 "ana_yemek_1": {"sinif": "zeytinyagli_fasulye", "kalan_yuzde": 100.0}} for _ in range(3)]
    tepsiler.append({"corba": {"sinif": "mercimek_corbasi", "kalan_yuzde": 0.0}})
    a = gunluk_analiz(tepsiler, menu)
    assert a["menu_duzeltmeleri"][0]["menude"] == "ispanak"
    y = {v["sinif"]: v for v in a["yemekler"]}
    assert "ispanak" not in y and y["zeytinyagli_fasulye"]["yenen_yuzde"] == 25    # görülmeyen tepside bitti
    assert y["zeytinyagli_fasulye"]["ad"] == "Zeytinyağlı Fasulye (menüde: Ispanak)"
    assert not a["menude_olmayanlar"] and "onun yerine sayıldı" in a["ozet"]


def test_bulunma_eki_ve_okunur_ad():
    assert [f"{n}{bulunma(n)}" for n in (0, 30, 50, 100)] == ["0'ında", "30'unda", "50'sinde", "100'ünde"]
    assert okunur_ad("zeytinyagli_fasulye") == "Zeytinyağlı Fasulye"
    assert okunur_ad("pirinc_pilavi") == "Pirinç Pilavı"


def _sentetik_corba(icerik):
    """Gri çelik bölme, içinde kenardan `icerik` piksel içeride sarımsı çorba."""
    import cv2
    rng = np.random.default_rng(0)
    g = np.clip(rng.normal(150, 4, (400, 600, 3)), 0, 255).astype(np.uint8)
    bolme = np.zeros((400, 600), np.uint8)
    bolme[50:350, 50:550] = 255
    duvar = np.zeros_like(bolme)
    duvar[:30] = 255
    g[50 + icerik:350 - icerik, 50 + icerik:550 - icerik] = (120, 190, 205)        # BGR, sarımsı
    return cv2.GaussianBlur(g, (3, 3), 0), bolme, duvar


def test_corba_kenar_olcumu_yuzeyin_kenardan_uzakligini_bulur():
    from src.kalan import corba_kenar_olcumu
    for icerik in (20, 70):
        wb, bolme, duvar = _sentetik_corba(icerik)
        o = corba_kenar_olcumu(wb, bolme, duvar)
        assert abs(o["kenar_px"] - icerik) <= 4 and o["renk_farki"] > 10


def test_corba_seviyesi_duzeltmesi():
    from src.kalan import corba_seviyesini_duzelt
    assert corba_seviyesini_duzelt("dolu", "brokoli_corbasi", {"kenar_px": 60}) == ("kismen", True)
    assert corba_seviyesini_duzelt("dolu", "brokoli_corbasi", {"kenar_px": 30}) == ("dolu", False)
    assert corba_seviyesini_duzelt("dolu", "pirinc_pilavi", {"kenar_px": 60}) == ("dolu", False)
    assert corba_seviyesini_duzelt("bitmis", "brokoli_corbasi", {"kenar_px": 60}) == ("bitmis", False)
    assert corba_seviyesini_duzelt("dolu", "brokoli_corbasi", {"kenar_px": None}) == ("dolu", False)


def test_ayni_tepsinin_fotograflari_birlestirilir():
    from src.pipeline import tepsileri_birlestir
    def b(sinif, seviye, kalan):
        return {"corba": {"sinif": sinif, "doluluk": seviye, "kalan_yuzde": kalan, "guven": 0.9}}
    r = tepsileri_birlestir([b("patates_puresi", "kismen", 64.0), b("patates_puresi", "kismen", 57.0),
                             b("cay", "kismen", 75.0)])["corba"]
    assert r["kalan_yuzde"] == 64 and r["sinif"] == "patates_puresi" and r["foto_sayisi"] == 3
    assert r["kalan_aralik"] == (57.0, 75.0)
    r = tepsileri_birlestir([b("brokoli_corbasi", "bitmis", 0.0), b("brokoli_corbasi", "dolu", 100.0),
                             b("brokoli_corbasi", "kismen", 49.0)])["corba"]
    assert r["kalan_yuzde"] == 49 and r["doluluk"] == "kismen"          # seviye medyan fotoğraftan
    tek = tepsileri_birlestir([b("eriste", "dolu", 100.0)])["corba"]
    assert tek["foto_sayisi"] == 1 and tek["kalan_aralik"] == (100.0, 100.0)


def test_yemek_disi_eleme():
    from src.pipeline import yemek_disi_eleme
    t = {"a": {"sinif": "turk_kahvesi", "guven": 0.9, "yontem": "yolo"},
         "b": {"sinif": "yogurt", "guven": 0.47, "yontem": "yolo"},
         "c": {"sinif": "eriste", "guven": 0.8, "yontem": "yolo"},
         "d": {"sinif": "pilav", "guven": 0.3, "yontem": "knn"}}
    yemek_disi_eleme(t)
    assert t["a"]["sinif"] is None and t["a"]["elenen_tahmin"] == "turk_kahvesi"
    assert t["b"]["sinif"] is None and t["c"]["sinif"] == "eriste" and t["d"]["sinif"] == "pilav"
