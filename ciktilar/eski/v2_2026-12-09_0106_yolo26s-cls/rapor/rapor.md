# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-09T01:06 · Model: `runs\yolo\yemek\weights\best.pt` · Sınıf sayısı: 108

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 51 dk 51 sn |
| Toplam geçen süre | 52 dk 29 sn |
| Isı sınırı için bekleme | 18 dk 55 sn |
| Net hesaplama süresi (bekleme hariç) | 33 dk 34 sn |
| Tamamlanan tur (epoch) | 40 (planlanan 40, erken durdurma sabrı 15) |
| Tur başına ortalama | 77.8 sn |
| En iyi tur | 40 |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | yolo26s-cls.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 2936 | 2288 | 648 |
| Doğruluk (accuracy) | %69.9 | %79.9 | %34.7 |
| Top-5 doğruluk | %87.7 | %94.6 | %63.3 |
| Makro kesinlik (precision) | %67.4 | %79.5 | %37.7 |
| Makro duyarlılık (recall) | %66.1 | %75.9 | %34.7 |
| Makro F1 | %66.2 | %76.4 | %34.1 |
| Ağırlıklı F1 | %69.7 | %79.6 | %34.1 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| sebze_corbasi | %12.5 | %11.1 | %11.8 | 9 |
| tavuk_suyu_corbasi | %14.3 | %11.1 | %12.5 | 9 |
| firin_tavuk | %18.2 | %22.2 | %20.0 | 9 |
| dugun_corbasi | %22.2 | %22.2 | %22.2 | 9 |
| firin_kofte | %33.3 | %30.0 | %31.6 | 10 |
| snitzel | %30.0 | %33.3 | %31.6 | 9 |
| sulu_barbunya_yemegi | %38.1 | %28.6 | %32.7 | 28 |
| rosto_kofte | %33.3 | %33.3 | %33.3 | 9 |
| tavuk_kavurma | %33.3 | %33.3 | %33.3 | 9 |
| et_sote | %39.1 | %32.1 | %35.3 | 28 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| salatalik | %90.0 | %93.1 | %91.5 | 29 |
| cay | %87.5 | %93.3 | %90.3 | 30 |
| havuc | %84.4 | %96.4 | %90.0 | 28 |
| brokoli | %86.7 | %92.9 | %89.7 | 28 |
| kiymali_pide | %92.3 | %85.7 | %88.9 | 28 |
| ispanak | %86.2 | %89.3 | %87.7 | 28 |
| kazandibi | %88.9 | %85.7 | %87.3 | 28 |
| domates | %84.8 | %87.5 | %86.2 | 32 |
| haslanmis_yumurta | %85.7 | %85.7 | %85.7 | 28 |
| biber_dolma | %85.7 | %85.7 | %85.7 | 28 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| peynirli_borek | su_boregi | 9 | %26.5 |
| tas_kebabi | et_sote | 7 | %20.6 |
| peynirli_borek | kiymali_borek | 6 | %17.6 |
| cipura | levrek | 6 | %21.4 |
| cacik | yayla_corbasi | 6 | %21.4 |
| tas_kebabi | hunkar_begendi | 5 | %14.7 |
| mercimek_corbasi | tarhana_corbasi | 5 | %14.7 |
| lokma | nohut | 5 | %14.7 |
| icli_kofte | kemalpasa_tatlisi | 5 | %14.7 |
| yogurtlu_makarna | manti | 4 | %14.3 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
