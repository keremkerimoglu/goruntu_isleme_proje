# YOLO yemek sınıflandırma — eğitim raporu

Oluşturma: 2026-12-15T14:07 · Model: `runs\yolo\yemek\weights\last.pt` · Sınıf sayısı: 109

## Eğitim süresi ve ayarları

| | |
| --- | --- |
| Eğitim süresi (Ultralytics) | 1 sa 3 dk 6 sn |
| Toplam geçen süre | 1 sa 3 dk 51 sn |
| Isı sınırı için bekleme | 18 dk 30 sn |
| Net hesaplama süresi (bekleme hariç) | 45 dk 21 sn |
| Tamamlanan tur (epoch) | 20 (planlanan 20, erken durdurma sabrı 20) |
| Tur başına ortalama | 189.3 sn |
| Doğrulamada en iyi tur ((top-1 + top-5) / 2) | 16 |
| Kullanılan ağırlık | son tur (20): ince ayarda doğrulama seti gerçek tepsi içermediği için en iyi tura göre seçilmez |
| Cihaz | NVIDIA GeForce RTX 4060 Laptop GPU |
| Başlangıç modeli | C:\Users\KERIMOGLU\Desktop\goruntu_isleme_proje\ciktilar\eski\v5_2026-12-13_1708_v4-ince-ayar\egitim\weights\last.pt (önceden eğitilmiş, transfer öğrenme) |
| Görüntü boyutu / batch | 224 px / 16 |
| Donanım sınırı | yük %70, tur arası mola 10 sn |
| Sürümler | PyTorch 2.14.1+cu132, Ultralytics 8.4.230 |

## Genel sonuçlar (doğrulama seti)

| Metrik | Tümü | İnternet görselleri | Sentetik tepsi kesitleri |
| --- | --- | --- | --- |
| Örnek sayısı | 7423 | 4159 | 3264 |
| Doğruluk (accuracy) | %69.1 | %82.7 | %51.9 |
| Top-5 doğruluk | %88.0 | %96.2 | %77.5 |
| Makro kesinlik (precision) | %67.6 | %79.4 | %51.9 |
| Makro duyarlılık (recall) | %66.8 | %77.0 | %52.0 |
| Makro F1 | %66.7 | %77.3 | %51.2 |
| Ağırlıklı F1 | %68.6 | %82.5 | %51.1 |

Kesinlik, duyarlılık ve F1 bu projede NumPy ile hesaplandı; scikit-learn sonucu ile **aynı** çıktı.

Not: Doğrulama seti internet görsellerinden ve onlardan üretilen sentetik tepsi kesitlerinden oluşur. Yemekhanede çekilen gerçek tepsi fotoğrafları bu sayılara dahil değildir; onlar ayrıca değerlendirilir.

## En düşük F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| rosto_kofte | %0.0 | %0.0 | %0.0 | 33 |
| sebze_corbasi | %16.7 | %9.1 | %11.8 | 33 |
| kremali_mantar_corbasi | %36.8 | %21.2 | %26.9 | 33 |
| tavuk_suyu_corbasi | %37.5 | %27.3 | %31.6 | 33 |
| tavuk_yahni | %42.9 | %26.5 | %32.7 | 34 |
| firin_tavuk | %48.0 | %36.4 | %41.4 | 33 |
| snitzel | %64.7 | %33.3 | %44.0 | 33 |
| dugun_corbasi | %60.0 | %36.4 | %45.3 | 33 |
| et_sote | %50.0 | %44.6 | %47.1 | 74 |
| tavuk_sote | %48.5 | %46.4 | %47.4 | 69 |

## En yüksek F1'e sahip 10 sınıf

| Sınıf | Kesinlik | Duyarlılık | F1 | Destek |
| --- | --- | --- | --- | --- |
| bos_bolme | %96.0 | %100.0 | %98.0 | 24 |
| havuc | %88.6 | %94.6 | %91.5 | 74 |
| brokoli | %88.3 | %93.2 | %90.7 | 73 |
| salatalik | %82.9 | %93.2 | %87.7 | 73 |
| siyah_zeytin | %90.1 | %85.3 | %87.7 | 75 |
| midye_dolma | %88.5 | %86.2 | %87.3 | 80 |
| hamsi_tava | %83.1 | %92.0 | %87.3 | 75 |
| patates_kizartmasi | %86.4 | %87.5 | %87.0 | 80 |
| kazandibi | %79.5 | %94.3 | %86.3 | 70 |
| ispanak | %81.8 | %88.7 | %85.1 | 71 |

## En çok karıştırılan sınıflar

| Gerçek | Tahmin edilen | Sayı | Gerçek sınıfın yüzdesi |
| --- | --- | --- | --- |
| firin_kofte | izmir_kofte | 15 | %44.1 |
| mercimek_corbasi | tarhana_corbasi | 15 | %18.8 |
| cipura | levrek | 13 | %17.6 |
| peynirli_borek | su_boregi | 13 | %16.9 |
| kiymali_borek | peynirli_borek | 11 | %16.2 |
| levrek | cipura | 11 | %13.9 |
| domates_corbasi | tarhana_corbasi | 11 | %14.7 |
| patates_puresi | patates_salatasi | 9 | %11.0 |
| mercimek_koftesi | cig_kofte | 9 | %12.0 |
| eriste | sulu_bamya_yemegi | 8 | %24.2 |

## Dosyalar

- `sinif_metrikleri.csv`: tüm sınıfların kesinlik, duyarlılık, F1 ve destek değerleri
- `karisiklik_matrisi.csv`: karışıklık matrisi (satır gerçek, sütun tahmin)
- `egitim_egrileri.csv`, `results.png`: tur başına kayıp ve doğruluk
- `confusion_matrix_normalized.png`: normalize karışıklık matrisi (Ultralytics)
