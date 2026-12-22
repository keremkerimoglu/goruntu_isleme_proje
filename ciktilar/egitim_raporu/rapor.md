# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-22T17:38 · Model: `runs\yolo\yemek\weights\last.pt` · Sınıf sayısı: 109

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 52 dk 2 sn |
| Toplam geçen süre | 52 dk 50 sn |
| Isı sınırı için bekleme | 15 dk 59 sn |
| Net hesaplama süresi (bekleme hariç) | 36 dk 50 sn |
| Tamamlanan tur (epoch) | 12 (planlanan 12, erken durdurma sabrı 12) |
| Tur başına ortalama | 260.2 sn |
| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | 12 |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | C:\Users\KERIMOGLU\Desktop\goruntu_isleme_proje\ciktilar\eski\v7_2026-12-22_0248_v6-ince-ayar\egitim\weights\last.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7423 | 4159 | 3264 |
| Doğruluk (accuracy) | %69.3 | %83.1 | %51.8 |
| Top-5 doğruluk | %88.0 | %96.0 | %77.8 |
| Makro kesinlik (precision) | %67.4 | %76.1 | %51.7 |
| Makro duyarlılık (recall) | %67.0 | %77.6 | %51.9 |
| Makro F1 | %66.8 | %76.3 | %51.2 |
| Ağırlıklı F1 | %68.8 | %83.0 | %51.1 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| rosto_kofte | %8.3 | %3.0 | %4.4 | 33 |
| sebze_corbasi | %12.5 | %9.1 | %10.5 | 33 |
| tavuk_suyu_corbasi | %27.3 | %27.3 | %27.3 | 33 |
| dugun_corbasi | %46.7 | %21.2 | %29.2 | 33 |
| kremali_mantar_corbasi | %38.1 | %24.2 | %29.6 | 33 |
| tavuk_yahni | %42.1 | %23.5 | %30.2 | 34 |
| snitzel | %56.2 | %27.3 | %36.7 | 33 |
| firin_tavuk | %42.9 | %45.5 | %44.1 | 33 |
| et_sote | %49.2 | %41.9 | %45.3 | 74 |
| tavuk_sote | %47.2 | %49.3 | %48.2 | 69 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| bos_bolme | %96.0 | %100.0 | %98.0 | 24 |
| havuc | %89.7 | %94.6 | %92.1 | 74 |
| hamsi_tava | %89.5 | %90.7 | %90.1 | 75 |
| brokoli | %87.2 | %93.2 | %90.1 | 73 |
| cay | %87.2 | %90.7 | %88.9 | 75 |
| midye_dolma | %88.6 | %87.5 | %88.1 | 80 |
| salatalik | %81.9 | %93.2 | %87.2 | 73 |
| patates_kizartmasi | %84.5 | %88.8 | %86.6 | 80 |
| siyah_zeytin | %88.7 | %84.0 | %86.3 | 75 |
| ispanak | %81.2 | %91.5 | %86.1 | 71 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| cipura | levrek | 14 | %18.9 |
| peynirli_borek | su_boregi | 13 | %16.9 |
| firin_kofte | izmir_kofte | 13 | %38.2 |
| mercimek_corbasi | tarhana_corbasi | 12 | %15.0 |
| patates_puresi | patates_salatasi | 10 | %12.2 |
| kiymali_borek | peynirli_borek | 10 | %14.7 |
| levrek | cipura | 9 | %11.4 |
| domates_corbasi | tarhana_corbasi | 8 | %10.7 |
| cacik | yayla_corbasi | 7 | %9.3 |
| tarhana_corbasi | mercimek_corbasi | 7 | %9.5 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
