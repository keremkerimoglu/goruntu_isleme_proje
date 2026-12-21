"""Hangi yemekte sistemin hangi parçası çalışıyor ve hangisi gerçek veriyle ölçüldü.

Her yemek için:
  * tanıma: YOLO bu sınıfı biliyor mu, kaç eğitim görseli, kaçı bizim tepsilerimizden (gerçek kırpım),
    doğrulama setindeki F1
  * doluluk: kaç bölmede elle doluluk etiketi var (data/gercek/etiketler.csv). Doluluk modeli bölmenin
    görüntüsüne baktığı için her yemekte çalışır; doğruluğu yalnızca etiketli yemeklerde ölçüldü.
  * alan: tam porsiyon alanı ölçüldü mü (data/tepsi/tam_porsiyon.json). Ölçülmeyen yemekte "az yenmiş"
    bölmenin kalanı tipik değerle (%49) verilir.
"""
import csv
import json

from src.segment import TAM_PORSIYON_YOLU
from src.tray_template import KOK
from src.yolo import BOS_SINIF, MODEL_YOLU

RAPOR = KOK / "ciktilar" / "egitim_raporu" / "rapor.json"
SINIF_METRIKLERI = KOK / "ciktilar" / "egitim_raporu" / "sinif_metrikleri.csv"
ETIKETLER = KOK / "data" / "gercek" / "etiketler.csv"


def _json(yol):
    return json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {}


def yemek_kapsami():
    """[{sinif, egitim_gorseli, gercek_kirpim, f1, doluluk_etiketi, alan}] (boş bölme sınıfı hariç)."""
    siniflar = _json(MODEL_YOLU.with_suffix(".json")).get("siniflar", [])
    veri = _json(RAPOR).get("egitim", {}).get("veri_ozeti", {})
    f1 = {}
    if SINIF_METRIKLERI.exists():
        with open(SINIF_METRIKLERI, encoding="utf-8", newline="") as f:
            f1 = {r["sinif"]: float(r["f1"]) for r in csv.DictReader(f)}
    doluluk = {}
    if ETIKETLER.exists():
        with open(ETIKETLER, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("doluluk"):
                    for s in r["sinif"].split("+"):
                        doluluk[s] = doluluk.get(s, 0) + 1
    tp = _json(TAM_PORSIYON_YOLU)
    tablo = []
    for s in siniflar:
        if s == BOS_SINIF:
            continue
        v = veri.get(s, {})
        if s in tp.get("yemekler", {}):
            alan = f"ölçüldü ({tp['yemekler'][s]:.2f})"
        elif s in tp.get("olculemeyen", []):
            alan = "ölçülemiyor (çeliğe yakın renk)"
        else:
            alan = "—"
        tablo.append({"sinif": s, "egitim_gorseli": v.get("train"), "gercek_kirpim": v.get("gercek", 0),
                      "f1": f1.get(s), "doluluk_etiketi": doluluk.get(s, 0), "alan": alan})
    return tablo


def kapsam_ozeti(tablo):
    return {"sinif": len(tablo),
            "gercek_kirpimli": sum(1 for t in tablo if t["gercek_kirpim"]),
            "doluluk_etiketli": sum(1 for t in tablo if t["doluluk_etiketi"]),
            "alan_olculen": sum(1 for t in tablo if t["alan"].startswith("ölçüldü"))}
