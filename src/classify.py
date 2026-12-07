"""k-NN sınıflandırıcı (hattın 6. adımı), NumPy ile.

Temel fikir: tanıma problemi yüzlerce yemek arasında değil, yalnızca o
günün menüsündeki 3-4 yemek arasında yapılır ("menü kısıtı"). Ayrıca her
bölmeye yalnızca o bölmeye konabilecek kategoriler atanabilir ("bölme ipucu"):
çorba bölmesine çorba, tatlı/yoğurt bölmesine ek (tatlı, yoğurt, turşu...),
ana bölmelere ana veya yan yemek.

k-NN:
  1. Eğitim öznitelikleri z-skora çevrilir: z = (x - ortalama) / std.
     (Histogram kutuları ile Lab istatistikleri farklı ölçeklerde olduğundan
     ölçeklenmezse bazı boyutlar uzaklığı tek başına belirler.)
  2. Test örneğinin izinli sınıflardaki tüm eğitim örneklerine Öklid
     uzaklığı hesaplanır, en yakın k tanesi seçilir.
  3. Çoğunluk oyu: en çok oyu alan sınıf tahmindir. Eşitlikte alfabetik
     olarak ilk sınıf seçilir (scikit-learn ile aynı kural).
"""
import numpy as np

# Bölme -> o bölmeye konabilecek menü kategorileri
BOLME_KATEGORILERI = {
    "corba": {"corba"},
    "tatli_yogurt": {"ek"},
    "ana_yemek_1": {"ana", "yan"},
    "ana_yemek_2": {"ana", "yan"},
}


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.ortalama = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-9] = 1.0      # sabit boyutlar sıfıra bölünmesin
        self.X = (X - self.ortalama) / self.std
        self.y = np.asarray(y)
        self.siniflar = np.unique(self.y)    # alfabetik sıralı
        return self

    def _olcekle(self, X):
        return (np.atleast_2d(np.asarray(X, dtype=np.float64)) - self.ortalama) / self.std

    def komsular(self, x, izinli=None):
        """Tek örnek için (uzaklıklar, etiketler) — en yakından uzağa, en fazla k tane."""
        secim = np.ones(len(self.y), bool) if izinli is None else np.isin(self.y, list(izinli))
        if not secim.any():
            return np.array([]), np.array([])
        Xs, ys = self.X[secim], self.y[secim]
        # Öklid uzaklığı: sqrt(sum((a - b)^2))
        d = np.sqrt(((Xs - self._olcekle(x)) ** 2).sum(axis=1))
        sira = np.argsort(d, kind="stable")[:self.k]
        return d[sira], ys[sira]

    def oylar(self, x, izinli=None):
        """{sınıf: oy oranı} — en yakın k komşudaki payı."""
        _, etiketler = self.komsular(x, izinli)
        if len(etiketler) == 0:
            return {}
        siniflar, sayilar = np.unique(etiketler, return_counts=True)
        return {str(s): c / len(etiketler) for s, c in zip(siniflar, sayilar)}

    def predict(self, X, izinli=None):
        """Her satır için tahmin. izinli: izin verilen sınıf kümesi (veya None)."""
        tahminler = []
        for x in np.atleast_2d(np.asarray(X, dtype=np.float64)):
            o = self.oylar(x, izinli)
            if not o:
                tahminler.append(None)
                continue
            en_cok = max(o.values())
            tahminler.append(sorted(s for s, v in o.items() if v == en_cok)[0])
        return np.array(tahminler, dtype=object)


def izinli_siniflar(bolme, menu=None, bolme_ipucu=True):
    """Bir bölme için aday sınıflar.

    menu: [{"sinif": ..., "kategori": ...}, ...] — günün menüsü (menü kısıtı)
          ya da tüm ayın yemekleri (kısıt yok). None: hiçbir kısıt yok.
    bolme_ipucu: True ise yalnızca bölmenin kategorisine uyan yemekler.
    İçecekler (ayran) hiçbir bölmeye atanmaz.
    """
    if menu is None:
        return None
    kategoriler = BOLME_KATEGORILERI.get(bolme)
    return {y["sinif"] for y in menu if y["kategori"] != "icecek"
            and (not bolme_ipucu or kategoriler is None or y["kategori"] in kategoriler)}


def ana_bolmeleri_ayir(tahminler, oylar, izinli=None):
    """İki ana bölme aynı yemeği aldıysa, oyu düşük olanı başka bir adaya geçirir.

    Menüde ana ve yan yemek ayrı bölmelere konduğu için ikisinin aynı yemek
    olması beklenmez. Yeni aday önce oy listesinden, yoksa izinli sınıflardan
    seçilir. tahminler, oylar ve izinli bölme adıyla anahtarlanır; tahminler
    yerinde güncellenir ve döndürülür.
    """
    a, b = "ana_yemek_1", "ana_yemek_2"
    if a in tahminler and b in tahminler and tahminler[a] and tahminler[a] == tahminler[b]:
        ortak = tahminler[a]
        zayif = a if oylar[a].get(ortak, 0) < oylar[b].get(ortak, 0) else b
        alternatif = [s for s, _ in sorted(oylar[zayif].items(), key=lambda t: -t[1]) if s != ortak]
        if not alternatif and izinli and izinli.get(zayif):
            alternatif = sorted(set(izinli[zayif]) - {ortak})
        if alternatif:
            tahminler[zayif] = alternatif[0]
    return tahminler


def eksik_ana_yemegi_tamamla(tahminler, izinli):
    """Ana bölmelerden biri boş (tanınamadı), diğeri tanındıysa boş olana kalan
    ana/yan yemeği yazar: menüde iki ana bölme yemeği var ve biri belliyse diğeri de bellidir.
    Yalnızca tek aday kalıyorsa atama yapılır. tahminler yerinde güncellenir.
    """
    a, b = "ana_yemek_1", "ana_yemek_2"
    for bos, dolu in ((a, b), (b, a)):
        if bos in tahminler and dolu in tahminler and tahminler[bos] is None and tahminler[dolu]:
            kalan = set(izinli.get(bos) or []) - {tahminler[dolu]}
            if len(kalan) == 1:
                tahminler[bos] = kalan.pop()
    return tahminler
