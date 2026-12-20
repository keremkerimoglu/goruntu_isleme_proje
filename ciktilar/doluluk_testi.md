# Doluluk testi (99 test bölmesi)

Seviyeler: hiç yenmemiş (dolu), az yenmiş (kısmen), bitmiş. Test tepsileri eğitimde kullanılmadı.

| Yöntem | Doğru |
|---|---|
| Eski: bölütme alanı / (bölme x 0,85), eşik %10 / %60 | %72.7 (72/99) |
| Yeni: doluluk modeli (yolo26s-cls ince ayar) | %89.9 (89/99) |

Karışıklık matrisi (eski; satır gerçek, sütun tahmin):

| | Hiç yenmemiş | Az yenmiş | Bitmiş |
|---|---|---|---|
| Hiç yenmemiş | 8 | 8 | 8 |
| Az yenmiş | 2 | 12 | 7 |
| Bitmiş | 0 | 2 | 52 |

Karışıklık matrisi (yeni; satır gerçek, sütun tahmin):

| | Hiç yenmemiş | Az yenmiş | Bitmiş |
|---|---|---|---|
| Hiç yenmemiş | 22 | 1 | 1 |
| Az yenmiş | 4 | 15 | 2 |
| Bitmiş | 1 | 1 | 52 |

Yanlışlar (yeni model):

| Fotoğraf | Bölme | Gerçek | Tahmin | Eski yöntem (kalan %) |
|---|---|---|---|---|
| 2026-12-08_dolu_002 | ana_yemek_1 | dolu | bitmis | dolu (83.4) |
| 2026-12-08_001 | tatli_yogurt | kismen | dolu | kismen (19.6) |
| 2026-12-08_003 | ana_yemek_2 | dolu | kismen | bitmis (7.8) |
| 2026-12-08_005 | corba | kismen | dolu | dolu (76.3) |
| 2026-12-09_001 | corba | bitmis | dolu | bitmis (0.0) |
| 2026-12-10_001 | corba | bitmis | kismen | bitmis (0.0) |
| 2026-12-10_009 | tatli_yogurt | kismen | bitmis | bitmis (0.0) |
| 2026-12-14_014 | corba | kismen | dolu | bitmis (0.0) |
| 2026-12-14_015 | corba | kismen | dolu | bitmis (0.0) |
| artik_001 | tatli_yogurt | kismen | bitmis | bitmis (0.0) |
