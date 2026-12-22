# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-22T02:49 · Model: `runs\yolo\yemek\weights\last.pt` · Sınıf sayısı: 109

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 59 dk 20 sn |
| Toplam geçen süre | 54 dk 47 sn |
| Isı sınırı için bekleme | 16 dk 55 sn |
| Net hesaplama süresi (bekleme hariç) | 37 dk 52 sn |
| Tamamlanan tur (epoch) | 20 (planlanan 20, erken durdurma sabrı 20) |
| Tur başına ortalama | 178.0 sn |
| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | 19 |
| Kullanılan ağırlık | son tur (20): ince ayarda doğrulama seti gerçek tepsi içermediği için en iyi tura göre seçilmez |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | C:\Users\KERIMOGLU\Desktop\goruntu_isleme_proje\ciktilar\eski\v6_2026-12-15_1406_v5-ince-ayar\egitim\weights\last.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7423 | 4159 | 3264 |
| Doğruluk (accuracy) | %69.2 | %82.9 | %51.7 |
| Top-5 doğruluk | %87.9 | %96.0 | %77.7 |
| Makro kesinlik (precision) | %67.4 | %75.8 | %51.5 |
| Makro duyarlılık (recall) | %67.1 | %78.3 | %51.8 |
| Makro F1 | %66.9 | %76.4 | %51.1 |
| Ağırlıklı F1 | %68.8 | %82.9 | %51.0 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| rosto_kofte | %7.7 | %3.0 | %4.3 | 33 |
| sebze_corbasi | %20.0 | %12.1 | %15.1 | 33 |
| tavuk_suyu_corbasi | %25.0 | %24.2 | %24.6 | 33 |
| kremali_mantar_corbasi | %36.8 | %21.2 | %26.9 | 33 |
| tavuk_yahni | %36.4 | %23.5 | %28.6 | 34 |
| dugun_corbasi | %55.6 | %30.3 | %39.2 | 33 |
| snitzel | %57.9 | %33.3 | %42.3 | 33 |
| et_sote | %47.0 | %41.9 | %44.3 | 74 |
| firin_tavuk | %48.3 | %42.4 | %45.2 | 33 |
| kiymali_borek | %50.9 | %42.6 | %46.4 | 68 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| bos_bolme | %96.0 | %100.0 | %98.0 | 24 |
| havuc | %89.7 | %94.6 | %92.1 | 74 |
| brokoli | %89.5 | %93.2 | %91.3 | 73 |
| hamsi_tava | %85.4 | %93.3 | %89.2 | 75 |
| siyah_zeytin | %92.5 | %82.7 | %87.3 | 75 |
| cay | %85.7 | %88.0 | %86.8 | 75 |
| salatalik | %81.0 | %93.2 | %86.6 | 73 |
| kazandibi | %81.0 | %91.4 | %85.9 | 70 |
| patates_kizartmasi | %84.3 | %87.5 | %85.9 | 80 |
| ispanak | %81.0 | %90.1 | %85.3 | 71 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| kiymali_borek | peynirli_borek | 14 | %20.6 |
| firin_kofte | izmir_kofte | 14 | %41.2 |
| peynirli_borek | su_boregi | 14 | %18.2 |
| mercimek_corbasi | tarhana_corbasi | 13 | %16.2 |
| cipura | levrek | 13 | %17.6 |
| domates_corbasi | tarhana_corbasi | 12 | %16.0 |
| patates_puresi | patates_salatasi | 10 | %12.2 |
| levrek | cipura | 10 | %12.7 |
| eriste | sulu_bamya_yemegi | 8 | %24.2 |
| bulgur_pilavi | kisir | 7 | %9.3 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
