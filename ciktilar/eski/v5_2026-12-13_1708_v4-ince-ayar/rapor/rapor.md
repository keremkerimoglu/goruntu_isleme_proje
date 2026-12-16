# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-13T17:09 · Model: `runs\yolo\yemek\weights\last.pt` · Sınıf sayısı: 109

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 1 sa 0 dk 16 sn |
| Toplam geçen süre | 1 sa 1 dk 2 sn |
| Isı sınırı için bekleme | 16 dk 45 sn |
| Net hesaplama süresi (bekleme hariç) | 44 dk 17 sn |
| Tamamlanan tur (epoch) | 20 (planlanan 20, erken durdurma sabrı 20) |
| Tur başına ortalama | 180.8 sn |
| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | 19 |
| Kullanılan ağırlık | son tur (20): ince ayarda doğrulama seti gerçek tepsi içermediği için en iyi tura göre seçilmez |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | C:\Users\KERIMOGLU\Desktop\goruntu_isleme_proje\runs\yolo\baslangic_uyarlanmis.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7423 | 4159 | 3264 |
| Doğruluk (accuracy) | %69.5 | %83.3 | %51.9 |
| Top-5 doğruluk | %88.1 | %96.0 | %77.9 |
| Makro kesinlik (precision) | %68.1 | %80.0 | %52.0 |
| Makro duyarlılık (recall) | %67.2 | %78.6 | %52.0 |
| Makro F1 | %67.2 | %78.8 | %51.3 |
| Ağırlıklı F1 | %68.9 | %83.2 | %51.2 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| rosto_kofte | %0.0 | %0.0 | %0.0 | 33 |
| sebze_corbasi | %18.8 | %9.1 | %12.2 | 33 |
| tavuk_yahni | %36.8 | %20.6 | %26.4 | 34 |
| kremali_mantar_corbasi | %38.1 | %24.2 | %29.6 | 33 |
| tavuk_suyu_corbasi | %40.0 | %24.2 | %30.2 | 33 |
| eriste | %64.7 | %33.3 | %44.0 | 33 |
| firin_tavuk | %53.8 | %42.4 | %47.5 | 33 |
| et_sote | %53.3 | %43.2 | %47.8 | 74 |
| dugun_corbasi | %61.9 | %39.4 | %48.1 | 33 |
| kiymali_borek | %54.4 | %45.6 | %49.6 | 68 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| bos_bolme | %96.0 | %100.0 | %98.0 | 24 |
| brokoli | %93.1 | %91.8 | %92.4 | 73 |
| havuc | %88.6 | %94.6 | %91.5 | 74 |
| hamsi_tava | %87.2 | %90.7 | %88.9 | 75 |
| midye_dolma | %86.4 | %87.5 | %87.0 | 80 |
| patates_kizartmasi | %88.3 | %85.0 | %86.6 | 80 |
| siyah_zeytin | %87.7 | %85.3 | %86.5 | 75 |
| salatalik | %81.7 | %91.8 | %86.5 | 73 |
| ispanak | %83.8 | %87.3 | %85.5 | 71 |
| cay | %80.0 | %90.7 | %85.0 | 75 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| peynirli_borek | su_boregi | 15 | %19.5 |
| levrek | cipura | 13 | %16.5 |
| cipura | levrek | 13 | %17.6 |
| firin_kofte | izmir_kofte | 13 | %38.2 |
| mercimek_corbasi | tarhana_corbasi | 13 | %16.2 |
| domates_corbasi | tarhana_corbasi | 12 | %16.0 |
| kiymali_borek | peynirli_borek | 11 | %16.2 |
| patates_puresi | patates_salatasi | 10 | %12.2 |
| eriste | sulu_bamya_yemegi | 9 | %27.3 |
| et_sote | tavuk_sote | 8 | %10.8 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
