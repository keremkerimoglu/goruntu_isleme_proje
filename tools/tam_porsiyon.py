"""Dolu tepsi fotoğraflarından tam porsiyonun kapladığı alanı ölçer.

Bir bölme her zaman tamamen dolmaz; kalan oranın paydası "tam porsiyonun
kapladığı piksel sayısı"dır. Bu araç dolu tepsi fotoğraflarını analiz edip
her bölme için ortalama doluluk oranını (yemek pikseli / bölme pikseli)
data/tepsi/tam_porsiyon.json dosyasına yazar.

Kullanım:
    python tools/tam_porsiyon.py data/dolu/*.jpg
Dosya yoksa sistem varsayılan olarak %85 kullanır.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import on_isle, yeniden_boyutlandir  # noqa: E402
from src.segment import TAM_PORSIYON_YOLU, duvar_maskesi, yemek_segmentasyonu  # noqa: E402
from src.tray_detect import otomatik_duzelt  # noqa: E402
from src.tray_template import bolme_maskeleri, bolmeleri_yukle  # noqa: E402


def main():
    yollar = [Path(p) for p in sys.argv[1:]]
    if not yollar:
        print(__doc__)
        sys.exit(1)
    bilgi = bolmeleri_yukle()
    bolmeler = bolme_maskeleri(bilgi, sadece_analiz=True)
    duvar = duvar_maskesi(bilgi)
    oranlar = {b: [] for b in bolmeler}
    for yol in yollar:
        goruntu = yeniden_boyutlandir(cv2.imread(str(yol)), 1600)
        duz, _, _ = otomatik_duzelt(goruntu)
        _, adimlar = on_isle(duz, maske=duvar)
        seg = yemek_segmentasyonu(adimlar["beyaz_dengesi"], bilgi, acik_renkli=list(bolmeler))
        satir = []
        for b, m in seg["maskeler"].items():
            oran = (m > 0).sum() / (bolmeler[b] > 0).sum()
            oranlar[b].append(oran)
            satir.append(f"{b}={oran:.2f}")
        print(yol.name, " ".join(satir))

    sonuc = {
        "aciklama": "Tam porsiyonun bölme alanına oranı; tools/tam_porsiyon.py ile "
                    f"{len(yollar)} dolu tepsi fotoğrafından ölçüldü.",
        "varsayilan_oran": 0.85,
        "bolmeler": {b: round(float(np.median(v)), 3) for b, v in oranlar.items() if v},
        "yemekler": {},
    }
    TAM_PORSIYON_YOLU.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Yazıldı:", TAM_PORSIYON_YOLU, sonuc["bolmeler"])


if __name__ == "__main__":
    main()
