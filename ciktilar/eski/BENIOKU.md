# Önceki eğitimler

Buradaki çıktılar silinmez. `tools/yolo_egit.py` her yeni eğitime başlarken bir önceki eğitimin model, rapor ve grafiklerini buraya `v<N>_<tarih>_<model>` adıyla kopyalar. Sunumda denemeleri karşılaştırmak için kullanılır.

| Klasör | Eğitim | Sonuç |
|---|---|---|
| `v0_2026-12-07_deneme_4yemek` | İlk deneme: 4 yemek (TurkishFoods-25), 5 tur | Doğrulama top-1 %94,6 (56 görselin 53'ü). Bu denemeden yalnızca son doğrulama çıktıları kaldı. |
| `v1_2026-12-08_2216_yolo11n-cls` | 108 yemek, 4.931 görsel, 40 tur, yolo11n-cls, 24 dk | Doğrulama top-1 %59,0, top-5 %84,1, makro F1 %57,3 |

Sonraki eğitimlerin (v2, v3, ...) özeti kendi klasörlerindeki `rapor/rapor.md` dosyasındadır.

İnce ayar eğitimlerinde (`tools/yolo_egit.py --ince-ayar`) klasör adının sonunda model adı yerine başlanan eğitim yazar: ör. `v4_<tarih>_v3-ince-ayar`, v3'ün en iyi ağırlıklarından yemekhane tepsisi kırpımlarıyla ince ayar yapılmış modeldir. Gerçek tepsilerdeki karşılaştırma: `ciktilar/gercek_tepsi_testi.md` (`python tools/gercek_karsilastir.py`).

Her eğitim klasöründe:

- `rapor/`: süre ve metrikler (`rapor.md`), sınıf başına metrikler, karışıklık matrisi, eğitim eğrileri
- `egitim/`: Ultralytics çıktıları; `results.png` (eğitim eğrileri), karışıklık matrisleri, `train_batch*.jpg` (eğitim örnekleri), `val_batch*_pred.jpg` (tahmin örnekleri), `results.csv`, ayarlar (`args.yaml`), ağırlıklar (`weights/`, repoya konmaz)
- `egitim/dogrulama/`: en iyi modelin son doğrulaması (karışıklık matrisi ve tahmin örnekleri)
- `model/`: ONNX model ve sınıf listesi (`.onnx` repoya konmaz)
