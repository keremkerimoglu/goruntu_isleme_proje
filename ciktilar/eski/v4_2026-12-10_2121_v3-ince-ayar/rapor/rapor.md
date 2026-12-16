# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-10T22:32 · Model: `runs\yolo\yemek\weights\last.pt` · Sınıf sayısı: 108

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 45 dk 26 sn |
| Toplam geçen süre | 46 dk 23 sn |
| Isı sınırı için bekleme | 13 dk 23 sn |
| Net hesaplama süresi (bekleme hariç) | 33 dk 0 sn |
| Tamamlanan tur (epoch) | 16 (planlanan 20, erken durdurma sabrı 15) |
| Tur başına ortalama | 170.4 sn |
| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | 1 |
| Kullanılan ağırlık | son tur (16): ince ayarda doğrulama seti gerçek tepsi içermediği için en iyi tura göre seçilmez |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | C:\Users\KERIMOGLU\Desktop\goruntu_isleme_proje\ciktilar\eski\v3_2026-12-09_1205_yolo26s-cls\egitim\weights\best.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7399 | 4159 | 3240 |
| Doğruluk (accuracy) | %69.3 | %83.0 | %51.6 |
| Top-5 doğruluk | %87.7 | %96.1 | %77.1 |
| Makro kesinlik (precision) | %67.9 | %79.4 | %52.0 |
| Makro duyarlılık (recall) | %66.8 | %78.1 | %51.6 |
| Makro F1 | %66.9 | %78.3 | %51.1 |
| Ağırlıklı F1 | %68.8 | %82.9 | %51.1 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| rosto_kofte | %0.0 | %0.0 | %0.0 | 33 |
| sebze_corbasi | %16.7 | %9.1 | %11.8 | 33 |
| kremali_mantar_corbasi | %35.0 | %21.2 | %26.4 | 33 |
| tavuk_yahni | %50.0 | %20.6 | %29.2 | 34 |
| tavuk_suyu_corbasi | %44.4 | %24.2 | %31.4 | 33 |
| eriste | %66.7 | %36.4 | %47.1 | 33 |
| firin_tavuk | %53.8 | %42.4 | %47.5 | 33 |
| et_sote | %50.8 | %44.6 | %47.5 | 74 |
| puding | %65.0 | %39.4 | %49.1 | 33 |
| dugun_corbasi | %60.9 | %42.4 | %50.0 | 33 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| brokoli | %90.4 | %90.4 | %90.4 | 73 |
| havuc | %86.2 | %93.2 | %89.6 | 74 |
| hamsi_tava | %88.3 | %90.7 | %89.5 | 75 |
| siyah_zeytin | %90.0 | %84.0 | %86.9 | 75 |
| patates_kizartmasi | %88.3 | %85.0 | %86.6 | 80 |
| salatalik | %82.5 | %90.4 | %86.3 | 73 |
| haydari | %87.5 | %84.8 | %86.2 | 33 |
| midye_dolma | %83.5 | %88.8 | %86.1 | 80 |
| ispanak | %82.9 | %88.7 | %85.7 | 71 |
| kazandibi | %77.4 | %92.9 | %84.4 | 70 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| peynirli_borek | su_boregi | 16 | %20.8 |
| cipura | levrek | 15 | %20.3 |
| mercimek_corbasi | tarhana_corbasi | 13 | %16.2 |
| firin_kofte | izmir_kofte | 13 | %38.2 |
| levrek | cipura | 12 | %15.2 |
| domates_corbasi | tarhana_corbasi | 10 | %13.3 |
| patates_puresi | patates_salatasi | 10 | %12.2 |
| kiymali_borek | peynirli_borek | 9 | %13.2 |
| tantuni | kokorec | 8 | %10.7 |
| tulumba_tatlisi | lokma | 8 | %10.8 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
