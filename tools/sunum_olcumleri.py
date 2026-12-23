"""Sunumdaki karşılaştırma ölçümleri: bütün eski modeller, k-NN ve denenip kullanılmayan yöntemler aynı test verisinde.

    python tools/sunum_olcumleri.py modeller     v1-v8: 99 tepsi bölmesi + 846 internet fotoğrafı
    python tools/sunum_olcumleri.py knn          k-NN (renk / doku / ikisi, menü kısıtı); aynı özniteliklerle SVM ve rastgele orman, HOG + SVM
    python tools/sunum_olcumleri.py menu         tahmin günün menüsüyle kısıtlanırsa ne olur (YOLO)
    python tools/sunum_olcumleri.py bolutleme    120 sentetik tepside tespit ve adım adım bölütleme IoU'su
    python tools/sunum_olcumleri.py sift         SIFT / ORB + RANSAC ile tepsi hizalama (56 gerçek fotoğraf)
    python tools/sunum_olcumleri.py clahe        tanımaya CLAHE uygulanmış görüntü verilirse ne olur
    python tools/sunum_olcumleri.py hepsi

Sonuçlar ciktilar/sunum_olcumleri.md ve .json dosyasına yazılır; yalnızca çalıştırılan bölüm yenilenir. Hiçbir modeli
eğitmez, başka çıktıya dokunmaz. Ara sonuçlar data/onbellek/sunum/ altında tutulur: uzun bölümler (knn, bolutleme; bilgisayara
göre 10-20 dakika) yarıda kesilirse aynı komut kaldığı yerden sürer. Baştan ölçmek için bu klasörü silin.

Gerekenler: data/referans, data/internet_test ve eski modeller (ciktilar/eski/*/model/) yalnızca eğitim yapılan bilgisayardadır,
repoda yok. menu, sift ve clahe bölümleri onlarsız da çalışır.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as M  # noqa: E402
from src import segment as S  # noqa: E402
from src.classify import KNN  # noqa: E402
from src.evaluate import iou, kose_hatasi  # noqa: E402
from src.features import oznitelik_vektoru  # noqa: E402
from src.preprocess import clahe, on_isle, yeniden_boyutlandir  # noqa: E402
from src.simulate import tepsi_uret  # noqa: E402
from src.tray_detect import otomatik_duzelt  # noqa: E402
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import (  # noqa: E402
    BOS_SINIF,
    YoloSiniflandirici,
    bolme_kirpimi,
    bolme_tahmini,
    on_isle_yolo,
    yemek_kirpimi,
)
from tools.gercek_karsilastir import (  # noqa: E402
    BOS_ETIKETLER,
    YEMEK_DISI,
    dogru_mu,
    etiketleri_oku,
    kabul_edilenler,
    tepsi_hazirla,
    varsayilan_modeller,
)

ONBELLEK = KOK / "data" / "onbellek" / "sunum"
JSON, TABLO = KOK / "ciktilar" / "sunum_olcumleri.json", KOK / "ciktilar" / "sunum_olcumleri.md"
REFERANS, INTERNET = KOK / "data" / "referans", KOK / "data" / "internet_test"
UZANTI = {".jpg", ".jpeg", ".png", ".webp"}
ACIK_RENKLI = {"yogurt", "yayla_corbasi", "pirinc_pilavi", "haydari", "kremali_mantar_corbasi", "puding", "sutlac",
               "brokoli_corbasi"}
ADIMLAR = ("Gri seviye + Otsu", "Lab'da çelikten uzaklık, tek Otsu", "Bölme başına Otsu", "+ histerezis",
           "+ açma, kapama, küçük parça", "+ beyaz yemek ipuçları (uygulama)")
BASLANGIC, SUREC = time.time(), max(1, min(6, (os.cpu_count() or 2) - 1))      # aynı anda çalışan süreç sayısı


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), bayrak)


def yuzde(a, n):
    return f"%{100 * a / n:.1f} ({a}/{n})".replace(".", ",")


def sayi(x, basamak):
    return f"{x:.{basamak}f}".replace(".", ",")


def sakla(ad, hesap):
    """Uzun süren tek bir hesabın sonucunu önbellekte tutar; yarıda kesilen bölüm bitenleri yeniden hesaplamaz."""
    dosya = ONBELLEK / "sonuc.json"
    kayit = json.loads(dosya.read_text(encoding="utf-8")) if dosya.exists() else {}
    if ad not in kayit:
        kayit[ad] = hesap()
        dosya.parent.mkdir(parents=True, exist_ok=True)
        dosya.write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
        print(ad, kayit[ad], flush=True)
    return kayit[ad]


# --------------------------------------------------------------------------
# Ortak: test tepsileri bir kez düzeltilip saklanır
# --------------------------------------------------------------------------
def test_bolmeleri():
    """[(foto, bölme, etiket, beyaz dengeli tepsi, yemek maskesi)]; belirsiz bölmeler atlanır."""
    bilgi, sablon, klasor = bolmeleri_yukle(), sablonu_yukle(), ONBELLEK / "tepsi"
    klasor.mkdir(parents=True, exist_ok=True)
    for foto, bolmeler in etiketleri_oku({"test"}).items():
        dosya = klasor / (Path(foto).stem + ".npz")
        if not dosya.exists():
            _, wb, maskeler = tepsi_hazirla(KOK / foto, bilgi, sablon)
            np.savez_compressed(dosya, wb=wb, **maskeler)
        with np.load(dosya) as d:
            wb = d["wb"]
            for bolme, etiket in bolmeler.items():
                if etiket in BOS_ETIKETLER or etiket not in YEMEK_DISI:
                    yield foto, bolme, etiket, wb, d[bolme]


def menu_db():
    db = M.baglan(ONBELLEK / "menu.db")                        # uygulamanın veritabanına dokunmaz
    M.csv_yukle(db, KOK / "data" / "menu" / "aralik_2026.csv")
    return db


def gunun_yemekleri(db, foto):
    return {s["sinif"] for s in M.gunun_menusu(db, Path(foto).name[:10]) if s["kategori"] != "icecek"}


def medyan_ms(is_, girdiler):
    sureler = []
    for g in girdiler:
        t = time.perf_counter()
        is_(g)
        sureler.append(1000 * (time.perf_counter() - t))
    return float(np.median(sureler))


def tepsi_dogrulugu(model, bilgi, donustur=None):
    """Modelin uygulamadaki karar kuralıyla (bolme_tahmini) test tepsilerindeki doğruları."""
    s = Counter()
    for _, bolme, etiket, wb, maske in test_bolmeleri():
        wb = donustur(wb) if donustur else wb
        k = bolme_tahmini(model, wb, maske, bolme_kirpimi(wb, bilgi, bolme))
        tahmin = None if k["bos"] else max(k["olasiliklar"], key=k["olasiliklar"].get)
        bos = etiket in BOS_ETIKETLER
        dogru = dogru_mu(tahmin, None if bos else etiket)
        ad = "bos" if bos else "yemek"
        s[ad] += dogru
        s[ad + "_n"] += 1
        if not bos and (maske > 0).sum() >= 200:
            s["maskeli"] += dogru
            s["maskeli_n"] += 1
    return dict(s)


# --------------------------------------------------------------------------
# 1) Bütün modeller aynı testlerde
# --------------------------------------------------------------------------
def model_olcumu(yol, girdiler, dosyalar):
    m = YoloSiniflandirici(yol)
    siniflar, ilk1, ilk5 = np.array(m.siniflar), 0, 0
    for x, f in zip(girdiler, dosyalar):
        p = np.asarray(m.oturum.run(None, {m.girdi_adi: x})[0]).ravel()
        sirali = [s for s in siniflar[np.argsort(-p)[:6]] if s != BOS_SINIF][:5]
        ilk1, ilk5 = ilk1 + (sirali[0] == f.parent.name), ilk5 + (f.parent.name in sirali)
    return {**tepsi_dogrulugu(m, bolmeleri_yukle()), "internet": ilk1, "internet5": ilk5, "internet_n": len(dosyalar)}


def modeller():
    dosyalar = sorted(INTERNET.glob("*/*.*"))
    girdiler = [on_isle_yolo(oku(f)) for f in dosyalar]
    yollar = varsayilan_modeller()                             # {"v1": ..., "v7": ..., "son": uygulamadaki model}
    son = yollar.pop("son")
    yollar[f"v{len(yollar) + 1}"] = son
    return {ad: sakla(ad, lambda yol=yol: model_olcumu(yol, girdiler, dosyalar)) for ad, yol in yollar.items()}


def menu():
    """Uygulamadaki model, yemekli test bölmeleri: serbest tahmin ve yalnızca o günün menüsünden seçilen tahmin."""
    model, bilgi, db, s = YoloSiniflandirici(), bolmeleri_yukle(), menu_db(), Counter()
    for foto, bolme, etiket, wb, maske in test_bolmeleri():
        if etiket in BOS_ETIKETLER:
            continue
        dogru, gunun = kabul_edilenler(etiket), gunun_yemekleri(db, foto)
        p = bolme_tahmini(model, wb, maske, bolme_kirpimi(wb, bilgi, bolme))["olasiliklar"] or {}
        pm = {a: v for a, v in p.items() if a in gunun}
        s["n"] += 1
        s["serbest"] += bool(p) and max(p, key=p.get) in dogru
        s["menuyle"] += bool(pm) and max(pm, key=pm.get) in dogru
        s["menude"] += bool(dogru & gunun)
    return dict(s)


# --------------------------------------------------------------------------
# 2) k-NN ve elle tasarlanmış öznitelikler
# --------------------------------------------------------------------------
YY, XX = np.mgrid[0:96, 0:96] // 16


def hog(bgr):
    """Dalal-Triggs HOG: 96x96 orta kırpım, 16 piksellik hücre, 2x2 blok, 9 yön, L2-Hys -> 900 boyut."""
    h, w = bgr.shape[:2]
    s = 96 / min(h, w)
    g = cv2.resize(bgr, (max(96, round(w * s)), max(96, round(h * s))), interpolation=cv2.INTER_AREA)
    y, x = (g.shape[0] - 96) // 2, (g.shape[1] - 96) // 2
    g = g[y:y + 96, x:x + 96].astype(np.float32) / 255
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    b = np.hypot(gx, gy)
    k = b.argmax(2)[..., None]                       # her pikselde en güçlü renk kanalı
    b, gx, gy = (np.take_along_axis(a, k, 2)[..., 0] for a in (b, gx, gy))
    a = np.degrees(np.arctan2(gy, gx)) % 180 / 20 - 0.5
    i = np.floor(a).astype(int)
    hist = np.zeros((6, 6, 9), np.float32)
    np.add.at(hist, (YY, XX, i % 9), b * (1 - (a - i)))
    np.add.at(hist, (YY, XX, (i + 1) % 9), b * (a - i))
    bloklar = []
    for y in range(5):
        for x in range(5):
            v = hist[y:y + 2, x:x + 2].ravel()
            v = np.minimum(v / np.sqrt((v * v).sum() + 1e-4), 0.2)
            bloklar.append(v / np.sqrt((v * v).sum() + 1e-4))
    return np.concatenate(bloklar)


def _oznitelik_isi(isi):
    klasor, dosya, son = isi
    if dosya.exists():
        return 0
    if time.time() > son:
        return -1
    X, Hg = [], []
    for yol in sorted(p for p in klasor.iterdir() if p.suffix.lower() in UZANTI):
        g = oku(yol)
        if g is not None:
            X.append(oznitelik_vektoru(yeniden_boyutlandir(g, 400), None, "renk+doku"))
            Hg.append(hog(oku(yol, cv2.IMREAD_REDUCED_COLOR_2)))
    np.savez_compressed(dosya, X=np.array(X, np.float32), hog=np.array(Hg, np.float32))
    return len(X)


def _oku_oznitelik(on_ek):
    X, Hg, y = [], [], []
    for f in sorted((ONBELLEK / "knn").glob(on_ek + "_*.npz")):
        with np.load(f) as d:
            X.append(d["X"])
            Hg.append(d["hog"])
        y += [f.stem[len(on_ek) + 1:]] * len(X[-1])
    return np.vstack(X), np.vstack(Hg), np.array(y)


def knn_tahmin(model, X, izinli=None):
    """KNN.predict ile aynı kural (k komşu, çoğunluk, eşitlikte alfabetik ilk), toplu hesapla."""
    secim = np.ones(len(model.y), bool) if izinli is None else np.isin(model.y, list(izinli))
    E, y, X = model.X[secim].astype(np.float32), model.y[secim], model._olcekle(X).astype(np.float32)
    kare, cikti = (E ** 2).sum(1), []
    for q in X:
        d = kare - 2 * E @ q
        en = np.argpartition(d, min(4 * model.k, len(d) - 1))[:4 * model.k]
        siniflar, oy = np.unique(y[en[np.argsort(d[en], kind="stable")][:model.k]], return_counts=True)
        cikti.append(siniflar[np.argmax(oy)])
    return np.array(cikti)


def knn(sure=1e9):
    # scikit-learn açılışı uzattığı için yalnızca burada yüklenir
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import SGDClassifier
    from sklearn.svm import SVC

    (ONBELLEK / "knn").mkdir(parents=True, exist_ok=True)
    isler = [(d, ONBELLEK / "knn" / f"int_{d.name}.npz", BASLANGIC + sure) for d in sorted(INTERNET.iterdir()) if d.is_dir()]
    isler += [(d, ONBELLEK / "knn" / f"ref_{d.name}.npz", BASLANGIC + sure) for d in sorted(REFERANS.iterdir())
              if d.is_dir() and d.name != BOS_SINIF]
    with ProcessPoolExecutor(SUREC) as havuz:
        biten = list(havuz.map(_oznitelik_isi, isler))
    if -1 in biten:
        sys.exit(f"Süre doldu: {biten.count(-1)} yemeğin öznitelikleri kaldı. Aynı komutla sürdürün.")
    X, Hg, y = _oku_oznitelik("ref")
    Xi, Hi, yi = _oku_oznitelik("int")
    bolmeler = [(f, e, wb, m) for f, _, e, wb, m in test_bolmeleri() if e not in BOS_ETIKETLER and (m > 0).sum() >= 200]
    tepsi = [(f, e, oznitelik_vektoru(wb, m, "renk+doku")) for f, e, wb, m in bolmeler]
    sonuc = {"referans": len(y), "internet_n": len(yi), "tepsi_n": len(tepsi)}
    for ad, dilim in (("yalnızca renk", slice(0, 40)), ("yalnızca doku", slice(40, 50)), ("renk + doku", slice(0, 50))):
        m = KNN(k=5).fit(X[:, dilim], y)
        t = knn_tahmin(m, np.array([v[dilim] for _, _, v in tepsi]))
        sonuc[f"k-NN, {ad}"] = {"internet": int((knn_tahmin(m, Xi[:, dilim]) == yi).sum()),
                                "tepsi": sum(p in kabul_edilenler(e) for p, (_, e, _) in zip(t, tepsi))}
        print(ad, sonuc[f"k-NN, {ad}"], flush=True)
    db = menu_db()
    sonuc["k-NN, renk + doku, günün menüsüyle"] = {"tepsi": sum(
        knn_tahmin(m, v[None], gunun_yemekleri(db, f) or None)[0] in kabul_edilenler(e) for f, e, v in tepsi)}
    yolo = YoloSiniflandirici()
    sonuc["sure_ms"] = [medyan_ms(lambda b: oznitelik_vektoru(b[2], b[3], "renk+doku"), bolmeler),
                        medyan_ms(lambda t: m.predict([t[2]]), tepsi),
                        medyan_ms(yolo.olasiliklar, [k for b in bolmeler if (k := yemek_kirpimi(b[2], b[3])) is not None])]

    def olcekle(A, B):
        ort, std = A.mean(0), np.maximum(A.std(0), 1e-9)
        return (A - ort) / std, (B - ort) / std

    Z, Zi = olcekle(X, Xi)
    r = np.random.default_rng(0)
    az = np.concatenate([r.permutation(np.where(y == s)[0])[:150] for s in np.unique(y)])      # SVM için sınıf başına 150 örnek
    isler = {"SVM (RBF), aynı 50 öznitelik": lambda: SVC(C=10, cache_size=800).fit(Z[az], y[az]).predict(Zi),
             "Rastgele orman, aynı 50 öznitelik": lambda: RandomForestClassifier(
                 100, n_jobs=-1, random_state=0, max_leaf_nodes=2500).fit(Z, y).predict(Zi)}
    for ad, tahmin in isler.items():
        sonuc[ad] = {"internet": sakla(ad, lambda tahmin=tahmin: int((tahmin() == yi).sum()))}

    def hog_svm():
        A, B = olcekle(Hg, Hi)
        m = SGDClassifier(alpha=1e-3, max_iter=12, tol=None, n_jobs=-1, random_state=0, average=True)
        return int((m.fit(A, y).predict(B) == yi).sum())

    sonuc["HOG + doğrusal SVM"] = {"internet": sakla("HOG + doğrusal SVM", hog_svm)}
    return sonuc


# --------------------------------------------------------------------------
# 3) Sentetik tepside tespit ve adım adım bölütleme
# --------------------------------------------------------------------------
def bolutme_adimlari(duz, bilgi):
    """Aynı düzeltilmiş tepsi için, adımlar sırayla eklenerek {adım: {bölme: maske}}."""
    duvar, bolmeler = S.duvar_maskesi(bilgi), bolme_maskeleri(bilgi, sadece_analiz=True)
    ic = {b: cv2.erode(m, np.ones((25, 25), np.uint8)) for b, m in bolmeler.items()}
    _, adim = on_isle(duz, sigma=1.0, beyaz_dengesi=True, kontrast=False, maske=duvar)
    wb, gri, cikti = adim["beyaz_dengesi"], cv2.cvtColor(duz, cv2.COLOR_BGR2GRAY), []
    cikti.append({b: ((gri < S.otsu_esigi(gri[m > 0])) * 255).astype(np.uint8) & m for b, m in ic.items()})
    d8 = np.clip(S.celik_uzakligi(wb, duvar)[0] * 8, 0, 255).astype(np.uint8)
    hepsi = np.maximum.reduce(list(ic.values()))
    cikti.append({b: ((d8 > S.otsu_esigi(d8[hepsi > 0])) * 255).astype(np.uint8) & m for b, m in ic.items()})
    taban = min(max(float(np.percentile(d8[duvar > 0], 99)), 32), 48)
    guclu, gecen = np.zeros_like(duvar), np.zeros_like(duvar)
    for m in ic.values():
        g = (d8 > max(S.otsu_esigi(d8[m > 0]), taban)) & (m > 0)
        guclu |= g.astype(np.uint8) * 255
        gecen |= S.histerezis((d8 > taban) & (m > 0), g).astype(np.uint8) * 255
    cikti += [{b: guclu & m for b, m in ic.items()}, {b: gecen & m for b, m in ic.items()}]
    temiz, toplu = {}, S.kapama(S.acma(gecen, S.disk(3)), S.disk(6))
    for b, m in ic.items():
        n, etiket, ist, _ = cv2.connectedComponentsWithStats(toplu & m, connectivity=8)
        buyuk = [i for i in range(1, n) if ist[i, cv2.CC_STAT_AREA] >= 0.004 * (m > 0).sum()]
        temiz[b] = np.isin(etiket, buyuk).astype(np.uint8) * 255
    cikti += [temiz, S.yemek_segmentasyonu(wb, bilgi, acik_renkli=list(bolmeler))["maskeler"]]
    return dict(zip(ADIMLAR, cikti))


def _sentetik_isi(isi):
    i, menuler, dosya, son = isi
    if dosya.exists():
        return 0
    if time.time() > son:
        return -1
    bilgi, r = bolmeleri_yukle(), np.random.default_rng(1000 + i)
    menu = menuler[int(r.integers(len(menuler)))]
    foto, _, maske, kayit = tepsi_uret(menu, r, sablonu_yukle(renkli=True), bilgi, None, ayrim="test")
    kucuk, gercek = yeniden_boyutlandir(foto, 1600), np.float32(kayit["koseler"])
    _, _, tespit = otomatik_duzelt(kucuk, sablonu_yukle(), bilgi)
    hata, yon = kose_hatasi(np.float32(tespit["koseler"]) * foto.shape[1] / kucuk.shape[1], gercek)
    H = cv2.getPerspectiveTransform(gercek, np.float32([[0, 0], [1200, 0], [1200, 800], [0, 800]]))
    bolmeler, olcum = bolme_maskeleri(bilgi, sadece_analiz=True), {}
    for adim, maskeler in bolutme_adimlari(cv2.warpPerspective(foto, H, (1200, 800)), bilgi).items():
        olcum[adim] = {b: [iou(maskeler[b], maske & m), int((maskeler[b] > 0).sum()), int(((maske & m) > 0).sum()),
                           int((m > 0).sum())] for b, m in bolmeler.items()}      # iki maske de boşsa IoU None
    dosya.write_text(json.dumps({"kose": float(hata), "yon": bool(yon), "kosegen": float(np.linalg.norm(gercek[0] - gercek[2])),
                                 "sinif": {b: k["sinif"] for b, k in kayit["bolmeler"].items()}, "olcum": olcum}), encoding="utf-8")
    return 1


def bolutleme(adet=120, sure=1e9):
    """Dokular internet testinden (data/internet_test) gelir: bu fotoğraflar hiçbir eğitimde kullanılmadı."""
    klasor = ONBELLEK / "sentetik"
    klasor.mkdir(parents=True, exist_ok=True)
    db = menu_db()
    menuler = [M.gunun_menusu(db, t) for t in M.menulu_tarihler(db)]
    isler = [(i, menuler, klasor / f"{i:03d}.json", BASLANGIC + sure) for i in range(adet)]
    with ProcessPoolExecutor(SUREC, initializer=_doku_kaynagi, initargs=(str(INTERNET),)) as havuz:
        biten = list(havuz.map(_sentetik_isi, isler))
    if -1 in biten:
        sys.exit(f"Süre doldu: {biten.count(-1)} tepsi kaldı. Aynı komutla sürdürün.")
    K = [json.loads(i[2].read_text(encoding="utf-8")) for i in isler]
    sonuc = {"tepsi": len(K), "tespit": sum(k["yon"] and k["kose"] < 0.02 * k["kosegen"] for k in K),
             "kose_medyan": float(np.median([k["kose"] for k in K])), "adim": {}}
    for adim in ADIMLAR:
        hepsi, acik, bos, kesisim, bulunan, gercek = [], [], [], 0, 0, 0
        for k in K:
            for b, (u, t, g, alan) in k["olcum"][adim].items():
                if g > 200:
                    hepsi.append(u)
                    kesisim, bulunan, gercek = kesisim + u * (t + g) / (1 + u), bulunan + t, gercek + g
                    if k["sinif"][b] in ACIK_RENKLI:
                        acik.append(u)
                else:
                    bos.append(100 * t / alan)
        sonuc["adim"][adim] = {"iou": float(np.mean(hepsi)), "iou_acik": float(np.mean(acik)), "n": len(hepsi), "n_acik": len(acik),
                               "kesinlik": kesisim / bulunan, "duyarlilik": kesisim / gercek, "bos_yanlis": float(np.mean(bos))}
        print(adim, sonuc["adim"][adim], flush=True)
    return sonuc


def _doku_kaynagi(klasor):
    """Sentetik üreticinin doku kaynağını data/referans/<yemek>/test yerine internet testi klasörüne çevirir."""
    from src import simulate
    simulate.referans_gorselleri = lambda sinif, klasor_=None, ayrim="test": sorted(
        p for p in (Path(klasor) / sinif).glob("*") if p.suffix.lower() in UZANTI)


# --------------------------------------------------------------------------
# 4) Denenip kullanılmayanlar
# --------------------------------------------------------------------------
def sift():
    """Boş tepsi şablonuyla anahtar nokta eşleştirme; doğru: köşe hatası köşegenin %3'ünden küçük (hattın köşelerine göre)."""
    bilgi, sablon = bolmeleri_yukle(), sablonu_yukle()
    h, w = sablon.shape
    kose0 = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    fotolar = sorted((KOK / "data" / "gercek").glob("*/*.jpg")) + sorted((KOK / "data" / "dolu").glob("*.jpg"))
    fotolar += sorted((KOK / "data" / "ornekler").glob("*.jpg"))
    dosya = ONBELLEK / "koseler.json"
    koseler = json.loads(dosya.read_text(encoding="utf-8")) if dosya.exists() else {}
    for f in fotolar:
        if f.name not in koseler:
            koseler[f.name] = np.asarray(otomatik_duzelt(yeniden_boyutlandir(oku(f), 1600), sablon, bilgi)[2]["koseler"]).tolist()
            dosya.parent.mkdir(parents=True, exist_ok=True)
            dosya.write_text(json.dumps(koseler), encoding="utf-8")
    sonuc = {"foto": len(fotolar)}

    def hizala(bulucu, norm, gri, ks, ds):
        k, d = bulucu.detectAndCompute(gri, None)
        iyi = [a for a, b in cv2.BFMatcher(norm).knnMatch(ds, d, k=2) if a.distance < 0.75 * b.distance]
        if len(iyi) < 4:
            return None
        H, _ = cv2.findHomography(np.float32([ks[a.queryIdx].pt for a in iyi]), np.float32([k[a.trainIdx].pt for a in iyi]),
                                  cv2.RANSAC, 5.0)
        return None if H is None else cv2.perspectiveTransform(kose0[None], H)[0]

    def dogru(p, g):
        return p is not None and np.linalg.norm(p - g, axis=1).mean() < 0.03 * np.linalg.norm(g[0] - g[2])

    for ad, bulucu, norm in (("SIFT", cv2.SIFT_create(4000), cv2.NORM_L2), ("ORB", cv2.ORB_create(4000), cv2.NORM_HAMMING)):
        cv2.setRNGSeed(0)
        ks, ds = bulucu.detectAndCompute(sablon, None)
        gercek = sum(dogru(hizala(bulucu, norm, cv2.cvtColor(yeniden_boyutlandir(oku(f), 1600), cv2.COLOR_BGR2GRAY), ks, ds),
                           np.float32(koseler[f.name])) for f in fotolar)
        r, saglama = np.random.default_rng(0), 0            # sağlama: şablonun kendisi döndürülünce bulunuyor mu
        for _ in range(20):
            a, s = r.uniform(0, 2 * np.pi), r.uniform(0.6, 0.9)
            D = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
            p = ((kose0 - [w / 2, h / 2]) @ D.T + 800 + r.normal(0, 25, (4, 2))).astype(np.float32)
            g = cv2.warpPerspective(sablon, cv2.getPerspectiveTransform(kose0, p), (1600, 1600), borderValue=120)
            saglama += dogru(hizala(bulucu, norm, np.clip(g + r.normal(0, 4, g.shape), 0, 255).astype(np.uint8), ks, ds), p)
        sonuc[ad] = {"dogru": int(gercek), "saglama": int(saglama)}
        print(ad, sonuc[ad], flush=True)
    return sonuc


def clahe_etkisi():
    model, bilgi = YoloSiniflandirici(), bolmeleri_yukle()
    return {"beyaz dengeli (uygulama)": tepsi_dogrulugu(model, bilgi), "CLAHE uygulanmış": tepsi_dogrulugu(model, bilgi, clahe)}


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------
def rapor(R):
    md = ["# Sunumdaki karşılaştırma ölçümleri", "",
          ("`python tools/sunum_olcumleri.py hepsi` ile üretilir. Test verisi hiçbir eğitimde kullanılmadı: 26 tepsi fotoğrafından "
           "99 bölme (55 yemekli, 44 boş) ve 846 internet fotoğrafı."), ""]
    if "modeller" in R:
        md += ["## Bütün modeller, aynı testlerde (son hatla)", "",
               "| Model | Tepsi, yemekli bölme | Tepsi, boş bölme | İnternet, ilk tahmin | İnternet, ilk 5 |", "|---|---|---|---|---|"]
        md += [f"| {a} | {yuzde(r['yemek'], r['yemek_n'])} | {r['bos']}/{r['bos_n']} | {yuzde(r['internet'], r['internet_n'])} "
               f"| {yuzde(r['internet5'], r['internet_n'])} |" for a, r in R["modeller"].items()] + [""]
    if "knn" in R:
        k = R["knn"]
        md += ["## k-NN ve elle tasarlanmış öznitelikler", "",
               f"Referans: {k['referans']} fotoğraf, 108 yemek. Tepsi: maskesi olan {k['tepsi_n']} yemekli bölme.", "",
               "| Yöntem | İnternet testi | Tepsi |", "|---|---|---|"]
        md += [f"| {a} | {yuzde(r['internet'], k['internet_n']) if 'internet' in r else '–'} "
               f"| {str(r['tepsi']) + '/' + str(k['tepsi_n']) if 'tepsi' in r else '–'} |" for a, r in k.items() if isinstance(r, dict)]
        oz, ara, yolo = (sayi(x, 0) for x in k["sure_ms"])
        md += ["", f"Bölme başına süre (medyan, işlemcide): öznitelik çıkarma {oz} ms + k-NN araması {ara} ms; YOLO {yolo} ms.", ""]
    if "menu" in R:
        m = R["menu"]
        md += ["## Tahmini günün menüsüyle kısıtlamak (YOLO, uygulamadaki model)", "",
               (f"Serbest {yuzde(m['serbest'], m['n'])}, günün menüsüyle {yuzde(m['menuyle'], m['n'])}. Doğru yemek {m['n']} bölmenin "
                f"{m['menude']} tanesinde o günün menüsünde yazıyor."), ""]
    if "bolutleme" in R:
        b = R["bolutleme"]
        md += ["## Sentetik tepside tespit ve bölütleme", "",
               f"Tepsi tespiti: {b['tespit']}/{b['tepsi']} doğru, medyan köşe hatası {sayi(b['kose_medyan'], 1)} piksel.", "",
               "| Eklenen adım | IoU | Açık renkli yemeklerde IoU | Kesinlik | Duyarlılık | Boş bölmede yanlış alan |", "|---|---|---|---|---|---|"]
        md += [f"| {a} | " + " | ".join(sayi(r[k], 3) for k in ("iou", "iou_acik", "kesinlik", "duyarlilik"))
               + f" | %{sayi(r['bos_yanlis'], 1)} |" for a, r in b["adim"].items()] + [""]
    if "sift" in R:
        s = R["sift"]
        md += ["## Anahtar nokta ile tepsi hizalama", "", "Sağlama: şablonun kendisi döndürülüp gürültü eklenince bulunuyor mu.", "",
               "| Yöntem | Gerçek fotoğraf | Sağlama |", "|---|---|---|"]
        md += [f"| {a} + RANSAC | {s[a]['dogru']}/{s['foto']} | {s[a]['saglama']}/20 |" for a in ("SIFT", "ORB")] + [""]
    if "clahe" in R:
        md += ["## Tanımaya CLAHE'li görüntü verilirse", "", "| Görüntü | Yemekli bölme | Boş bölme |", "|---|---|---|"]
        md += [f"| {a} | {yuzde(r['yemek'], r['yemek_n'])} | {r['bos']}/{r['bos_n']} |" for a, r in R["clahe"].items()] + [""]
    TABLO.write_text("\n".join(md), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("bolum", choices=["modeller", "knn", "menu", "bolutleme", "sift", "clahe", "hepsi"])
    p.add_argument("--sure", type=float, default=1e9, help="uzun bölümlerde bu kadar saniye sonra dur (sonra kaldığı yerden sürer)")
    a = p.parse_args()
    isler = {"modeller": modeller, "knn": lambda: knn(a.sure), "menu": menu, "bolutleme": lambda: bolutleme(sure=a.sure),
             "sift": sift, "clahe": clahe_etkisi}
    R = json.loads(JSON.read_text(encoding="utf-8")) if JSON.exists() else {}
    for ad in isler if a.bolum == "hepsi" else [a.bolum]:
        R[ad] = isler[ad]()
        JSON.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
        rapor(R)
        print(f"{ad}: {TABLO.relative_to(KOK)} güncellendi ({time.time() - BASLANGIC:.0f} sn)")


if __name__ == "__main__":
    main()
