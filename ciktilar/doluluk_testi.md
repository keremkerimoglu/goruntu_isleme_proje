# Doluluk testi (99 test bölmesi)

Seviyeler: hiç yenmemiş (dolu), az yenmiş (kısmen), bitmiş. Test tepsileri eğitimde kullanılmadı.

| Yöntem | Doğru |
|---|---|
| Eski: bölütme alanı / (bölme x 0,85), eşik %10 / %60 | %66.7 (66/99) |
| Yeni: doluluk modeli (yolo26s-cls ince ayar) | %90.9 (90/99) |

Karışıklık matrisi (eski; satır gerçek, sütun tahmin):

| | Hiç yenmemiş | Az yenmiş | Bitmiş |
|---|---|---|---|
| Hiç yenmemiş | 11 | 6 | 7 |
| Az yenmiş | 8 | 6 | 7 |
| Bitmiş | 1 | 4 | 49 |

Karışıklık matrisi (yeni; satır gerçek, sütun tahmin):

| | Hiç yenmemiş | Az yenmiş | Bitmiş |
|---|---|---|---|
| Hiç yenmemiş | 22 | 2 | 0 |
| Az yenmiş | 4 | 17 | 0 |
| Bitmiş | 2 | 1 | 51 |

Yanlışlar (yeni model):

| Fotoğraf | Bölme | Gerçek | Tahmin | Eski yöntem (kalan %) |
|---|---|---|---|---|
| 2026-12-14_dolu_004 | tatli_yogurt | dolu | kismen | dolu (68.5) |
| 2026-12-08_001 | tatli_yogurt | kismen | dolu | kismen (42.4) |
| 2026-12-08_003 | corba | dolu | kismen | dolu (78.5) |
| 2026-12-08_005 | corba | kismen | dolu | dolu (81.9) |
| 2026-12-09_001 | corba | bitmis | dolu | bitmis (0.0) |
| 2026-12-10_001 | corba | bitmis | kismen | bitmis (0.0) |
| 2026-12-14_004 | corba | bitmis | dolu | kismen (25.8) |
| 2026-12-14_014 | corba | kismen | dolu | bitmis (0.0) |
| 2026-12-14_016 | corba | kismen | dolu | kismen (40.0) |
