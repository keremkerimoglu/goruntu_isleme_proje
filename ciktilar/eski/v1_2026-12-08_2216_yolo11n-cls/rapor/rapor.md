# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-08T22:16 · Model: `runs\yolo\yemek\weights\best.pt` · Sınıf sayısı: 108

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 24 dk 6 sn |
| Toplam geçen süre | 24 dk 28 sn |
| Isı sınırı için bekleme | 11 dk 16 sn |
| Net hesaplama süresi (bekleme hariç) | 13 dk 13 sn |
| Tamamlanan tur (epoch) | 40 (planlanan 40, erken durdurma sabrı 15) |
| Tur başına ortalama | 36.2 sn |
| En iyi tur | 38 |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | yolo11n-cls.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 1430 | 782 | 648 |
| Doğruluk (accuracy) | %59.0 | %68.9 | %47.1 |
| Top-5 doğruluk | %84.1 | %90.3 | %76.5 |
| Makro kesinlik (precision) | %58.5 | %69.7 | %47.2 |
| Makro duyarlılık (recall) | %58.5 | %67.8 | %47.1 |
| Makro F1 | %57.3 | %66.9 | %45.4 |
| Ağırlıklı F1 | %57.9 | %68.0 | %45.4 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| mercimek_corbasi | %14.3 | %14.3 | %14.3 | 14 |
| haydari | %25.0 | %11.1 | %15.4 | 9 |
| et_sote | %22.2 | %14.3 | %17.4 | 14 |
| midye_tava | %25.0 | %14.3 | %18.2 | 14 |
| tantuni | %28.6 | %14.3 | %19.0 | 14 |
| kremali_mantar_corbasi | %18.2 | %22.2 | %20.0 | 9 |
| rosto_kofte | %28.6 | %22.2 | %25.0 | 9 |
| sandal_sefasi | %33.3 | %20.0 | %25.0 | 10 |
| firin_kofte | %40.0 | %20.0 | %26.7 | 10 |
| sulu_barbunya_yemegi | %37.5 | %21.4 | %27.3 | 14 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| ezogelin_corbasi | %81.8 | %100.0 | %90.0 | 9 |
| siyah_zeytin | %77.8 | %100.0 | %87.5 | 14 |
| ekmek | %81.2 | %92.9 | %86.7 | 14 |
| salatalik | %73.7 | %100.0 | %84.8 | 14 |
| brokoli | %91.7 | %78.6 | %84.6 | 14 |
| havuc | %76.5 | %92.9 | %83.9 | 14 |
| ayran | %80.0 | %85.7 | %82.8 | 14 |
| midye_dolma | %72.2 | %92.9 | %81.3 | 14 |
| beyaz_lahana_sarmasi | %90.9 | %71.4 | %80.0 | 14 |
| yesil_zeytin | %75.0 | %85.7 | %80.0 | 14 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| peynirli_borek | kiymali_borek | 5 | %35.7 |
| tavuk_suyu_corbasi | sebze_corbasi | 5 | %55.6 |
| tantuni | kokorec | 5 | %35.7 |
| tarhana_corbasi | mercimek_corbasi | 5 | %35.7 |
| dugun_corbasi | kremali_mantar_corbasi | 5 | %55.6 |
| tas_kebabi | hunkar_begendi | 4 | %28.6 |
| sutlac | sahlep | 4 | %28.6 |
| mercimek_corbasi | tarhana_corbasi | 4 | %28.6 |
| midye_tava | karnabahar | 4 | %28.6 |
| pirasa | patates_salatasi | 3 | %21.4 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
