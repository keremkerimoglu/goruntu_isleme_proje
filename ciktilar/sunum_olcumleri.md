# Sunumdaki karşılaştırma ölçümleri

`python tools/sunum_olcumleri.py hepsi` ile üretilir. Test verisi hiçbir eğitimde kullanılmadı: 26 tepsi fotoğrafından 99 bölme (55 yemekli, 44 boş) ve 846 internet fotoğrafı.

## Bütün modeller, aynı testlerde (son hatla)

| Model | Tepsi, yemekli bölme | Tepsi, boş bölme | İnternet, ilk tahmin | İnternet, ilk 5 |
|---|---|---|---|---|
| v1 | %16,4 (9/55) | 18/44 | %56,9 (481/846) | %86,4 (731/846) |
| v2 | %23,6 (13/55) | 18/44 | %65,7 (556/846) | %88,4 (748/846) |
| v3 | %27,3 (15/55) | 18/44 | %69,3 (586/846) | %89,8 (760/846) |
| v4 | %43,6 (24/55) | 18/44 | %69,5 (588/846) | %87,9 (744/846) |
| v5 | %60,0 (33/55) | 20/44 | %69,1 (585/846) | %87,6 (741/846) |
| v6 | %80,0 (44/55) | 42/44 | %69,0 (584/846) | %88,3 (747/846) |
| v7 | %80,0 (44/55) | 44/44 | %79,3 (671/846) | %96,6 (817/846) |
| v8 | %87,3 (48/55) | 38/44 | %79,0 (668/846) | %96,6 (817/846) |

## k-NN ve elle tasarlanmış öznitelikler

Referans: 32895 fotoğraf, 108 yemek. Tepsi: maskesi olan 39 yemekli bölme.

| Yöntem | İnternet testi | Tepsi |
|---|---|---|
| k-NN, yalnızca renk | %8,7 (74/846) | 5/39 |
| k-NN, yalnızca doku | %3,1 (26/846) | 9/39 |
| k-NN, renk + doku | %11,0 (93/846) | 8/39 |
| k-NN, renk + doku, günün menüsüyle | – | 16/39 |
| SVM (RBF), aynı 50 öznitelik | %13,7 (116/846) | – |
| Rastgele orman, aynı 50 öznitelik | %15,8 (134/846) | – |
| HOG + doğrusal SVM | %7,0 (59/846) | – |

Bölme başına süre (medyan, işlemcide): öznitelik çıkarma 93 ms + k-NN araması 11 ms; YOLO 8 ms.

## Tahmini günün menüsüyle kısıtlamak (YOLO, uygulamadaki model)

Serbest %87,3 (48/55), günün menüsüyle %72,7 (40/55). Doğru yemek 55 bölmenin 41 tanesinde o günün menüsünde yazıyor.

## Sentetik tepside tespit ve bölütleme

Tepsi tespiti: 120/120 doğru, medyan köşe hatası 1,5 piksel.

| Eklenen adım | IoU | Açık renkli yemeklerde IoU | Kesinlik | Duyarlılık | Boş bölmede yanlış alan |
|---|---|---|---|---|---|
| Gri seviye + Otsu | 0,159 | 0,082 | 0,185 | 0,457 | %70,4 |
| Lab'da çelikten uzaklık, tek Otsu | 0,511 | 0,155 | 0,991 | 0,537 | %0,0 |
| Bölme başına Otsu | 0,601 | 0,315 | 0,964 | 0,628 | %4,4 |
| + histerezis | 0,641 | 0,356 | 0,898 | 0,742 | %4,4 |
| + açma, kapama, küçük parça | 0,629 | 0,339 | 0,906 | 0,733 | %3,8 |
| + beyaz yemek ipuçları (uygulama) | 0,643 | 0,412 | 0,887 | 0,770 | %5,0 |

## Anahtar nokta ile tepsi hizalama

Sağlama: şablonun kendisi döndürülüp gürültü eklenince bulunuyor mu.

| Yöntem | Gerçek fotoğraf | Sağlama |
|---|---|---|
| SIFT + RANSAC | 0/56 | 20/20 |
| ORB + RANSAC | 0/56 | 20/20 |

## Tanımaya CLAHE'li görüntü verilirse

| Görüntü | Yemekli bölme | Boş bölme |
|---|---|---|
| beyaz dengeli (uygulama) | %87,3 (48/55) | 38/44 |
| CLAHE uygulanmış | %81,8 (45/55) | 38/44 |
