"""Tepsi tespiti: aynalı tepsi modeli (kaşık bölmesi sağda) ve tepsi için fazla uzun dörtgenler."""
import cv2
import numpy as np

from src.preprocess import yeniden_boyutlandir
from src.tray_detect import kenar_orani, makul_mu, otomatik_duzelt
from src.tray_template import KOK


def test_aynali_tepsi_sablon_duzenine_doner():
    g = yeniden_boyutlandir(cv2.imread(str(KOK / "data" / "ornekler" / "artik_001.jpg")), 1600)
    duz, _, s = otomatik_duzelt(g)
    ayna_duz, _, s_ayna = otomatik_duzelt(cv2.flip(g, 1))       # ayna görüntüsü: kaşık bölmesi sağda
    assert not s["tespit"]["aynali"] and s_ayna["tespit"]["aynali"]
    # aynalı fotoğraftan düzeltilen tepsi, normal fotoğraftan düzeltilenle aynı düzende olmalı
    a, b = (cv2.cvtColor(cv2.resize(x, (300, 200)), cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (duz, ayna_duz))
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.8


def test_uzun_dortgen_elenir():
    kare = np.float32([[0, 0], [600, 0], [600, 400], [0, 400]])        # oran 1,5: tepsi
    serit = np.float32([[0, 0], [900, 0], [900, 300], [0, 300]])       # oran 3: yalnızca üst sıra bölmeler
    assert abs(kenar_orani(kare) - 1.5) < 1e-6
    assert makul_mu(kare, (500, 1000)) and not makul_mu(serit, (500, 1000))
