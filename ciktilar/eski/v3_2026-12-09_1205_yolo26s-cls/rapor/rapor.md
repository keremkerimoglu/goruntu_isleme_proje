# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-09T12:06 · Model: `runs\yolo\yemek\weights\best.pt` · Sınıf sayısı: 108

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 2 sa 59 dk 40 sn |
| Toplam geçen süre | 2 sa 5 dk 27 sn |
| Isı sınırı için bekleme | 39 dk 24 sn |
| Net hesaplama süresi (bekleme hariç) | 1 sa 26 dk 2 sn |
| Tamamlanan tur (epoch) | 66 (planlanan 80, erken durdurma sabrı 15) |
| Tur başına ortalama | 163.3 sn |
| En iyi tur | 51 |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | yolo26s-cls.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7399 | 4159 | 3240 |
| Doğruluk (accuracy) | %69.9 | %82.7 | %53.5 |
| Top-5 doğruluk | %89.0 | %96.5 | %79.4 |
| Makro kesinlik (precision) | %68.7 | %78.3 | %54.2 |
| Makro duyarlılık (recall) | %67.9 | %77.8 | %53.5 |
| Makro F1 | %67.8 | %77.7 | %52.9 |
| Ağırlıklı F1 | %69.6 | %82.6 | %52.9 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| sebze_corbasi | %17.4 | %12.1 | %14.3 | 33 |
| rosto_kofte | %25.0 | %15.2 | %18.9 | 33 |
| tavuk_yahni | %36.8 | %20.6 | %26.4 | 34 |
| tavuk_suyu_corbasi | %34.6 | %27.3 | %30.5 | 33 |
| kremali_mantar_corbasi | %43.8 | %42.4 | %43.1 | 33 |
| et_sote | %57.8 | %35.1 | %43.7 | 74 |
| dugun_corbasi | %46.7 | %42.4 | %44.4 | 33 |
| patates_oturtma | %44.4 | %48.5 | %46.4 | 33 |
| puding | %65.0 | %39.4 | %49.1 | 33 |
| tavuk_sote | %47.4 | %52.2 | %49.7 | 69 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| havuc | %89.7 | %94.6 | %92.1 | 74 |
| brokoli | %87.5 | %95.9 | %91.5 | 73 |
| hamsi_tava | %84.5 | %94.7 | %89.3 | 75 |
| midye_dolma | %89.7 | %87.5 | %88.6 | 80 |
| cay | %84.0 | %90.7 | %87.2 | 75 |
| salatalik | %78.9 | %97.3 | %87.1 | 73 |
| patates_kizartmasi | %88.3 | %85.0 | %86.6 | 80 |
| siyah_zeytin | %87.7 | %85.3 | %86.5 | 75 |
| tursu | %92.3 | %80.0 | %85.7 | 75 |
| ispanak | %82.9 | %88.7 | %85.7 | 71 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| peynirli_borek | su_boregi | 15 | %19.5 |
| levrek | cipura | 14 | %17.7 |
| cipura | levrek | 12 | %16.2 |
| mercimek_corbasi | tarhana_corbasi | 12 | %15.0 |
| kiymali_borek | peynirli_borek | 12 | %17.6 |
| eriste | sulu_bamya_yemegi | 10 | %30.3 |
| domates_corbasi | tarhana_corbasi | 9 | %12.0 |
| patates_puresi | patates_salatasi | 9 | %11.0 |
| firin_kofte | izmir_kofte | 9 | %26.5 |
| zeytinyagli_fasulye | sulu_bamya_yemegi | 8 | %10.3 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
