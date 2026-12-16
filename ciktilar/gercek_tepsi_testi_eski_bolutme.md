# Gerçek tepsi testi (test tepsileri, 12 fotoğraf, 31 yemekli bölme)

Menüye bakılmadan, modelin bildiği bütün yemekler arasından seçim.

| Model | Doğruluk (uygulamadaki gibi) | Doğruluk (bölmenin tamamı) |
|---|---|---|
| v1 | %19.4 (6/31) | %25.8 (8/31) |
| v2 | %16.1 (5/31) | %32.3 (10/31) |
| son | %22.6 (7/31) | %29.0 (9/31) |

Yemek başına doğru sayısı (uygulamadaki gibi):

| Yemek | v1 | v2 | son |
|---|---|---|---|
| dugun_corbasi | 0/2 | 0/2 | 1/2 |
| eriste | 0/3 | 0/3 | 0/3 |
| kremali_mantar_corbasi | 0/1 | 0/1 | 0/1 |
| kuru_fasulye | 1/3 | 1/3 | 1/3 |
| makarna | 0/2 | 0/2 | 0/2 |
| mercimek_corbasi | 1/5 | 1/5 | 1/5 |
| pirinc_pilavi | 3/3 | 3/3 | 2/3 |
| tursu | 0/2 | 0/2 | 1/2 |
| yogurt | 0/5 | 0/5 | 0/5 |
| zeytinyagli_fasulye | 1/5 | 0/5 | 1/5 |

Bölme bölme tahminler (uygulamadaki gibi / bölmenin tamamı):

| Fotoğraf | Bölme | Gerçek | v1 | v2 | son |
|---|---|---|---|---|---|
| 2026-12-08_001 | tatli_yogurt | tursu | sehriye_corbasi / domates_corbasi | sehriye_corbasi / tursu | sehriye_corbasi / sehriye_corbasi |
| 2026-12-08_003 | corba | kuru_fasulye | menemen / menemen | sulu_mercimek_yemegi / sulu_mercimek_yemegi | sulu_mercimek_yemegi / ezogelin_corbasi |
| 2026-12-08_003 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | yogurtlu_makarna / pirinc_pilavi |
| 2026-12-08_005 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | sulu_mercimek_yemegi / sulu_mercimek_yemegi | sulu_mercimek_yemegi / sulu_mercimek_yemegi |
| 2026-12-08_005 | ana_yemek_1 | dugun_corbasi | ayran / ayran | yogurt / yogurt | dugun_corbasi / dugun_corbasi |
| 2026-12-08_005 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-08_dolu_002 | corba | kuru_fasulye | nohut / nohut | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_dolu_002 | tatli_yogurt | tursu | dondurma / tursu | pirasa / tursu | tursu / tursu |
| 2026-12-08_dolu_002 | ana_yemek_1 | dugun_corbasi | bulunamadı / sebze_corbasi | bulunamadı / yogurt | bulunamadı / dugun_corbasi |
| 2026-12-08_dolu_002 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-09_001 | corba | kremali_mantar_corbasi | bulunamadı / yogurtlu_makarna | bulunamadı / yayla_corbasi | bulunamadı / dugun_corbasi |
| 2026-12-10_001 | corba | mercimek_corbasi | bulunamadı / sebze_corbasi | bulunamadı / ekmek | bulunamadı / brokoli_corbasi |
| 2026-12-10_001 | ana_yemek_2 | zeytinyagli_fasulye | snitzel / menemen | tarhana_corbasi / tarhana_corbasi | kazandibi / kazandibi |
| 2026-12-10_003 | corba | mercimek_corbasi | ayran / yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_003 | tatli_yogurt | yogurt | bulunamadı / yogurt | bulunamadı / yogurt | bulunamadı / yogurt |
| 2026-12-10_003 | ana_yemek_2 | zeytinyagli_fasulye | snitzel / ispanak | ispanak / ispanak | cipura / cipura |
| 2026-12-10_005 | corba | mercimek_corbasi | mercimek_corbasi / sebze_corbasi | mercimek_corbasi / brokoli_corbasi | mercimek_corbasi / brokoli_corbasi |
| 2026-12-10_005 | tatli_yogurt | yogurt | bulunamadı / haydari | bulunamadı / yogurt | bulunamadı / cipura |
| 2026-12-10_005 | ana_yemek_1 | zeytinyagli_fasulye | domates_corbasi / domates_corbasi | menemen / menemen | menemen / menemen |
| 2026-12-10_005 | ana_yemek_2 | eriste | bulunamadı / ayran | bulunamadı / yaprak_sarma | bulunamadı / tursu |
| 2026-12-10_007 | ana_yemek_2 | zeytinyagli_fasulye | snitzel / snitzel | peynirli_borek / peynirli_borek | kazandibi / kazandibi |
| 2026-12-10_009 | corba | mercimek_corbasi | bulunamadı / sebze_corbasi | bulunamadı / mercimek_corbasi | bulunamadı / brokoli_corbasi |
| 2026-12-10_009 | tatli_yogurt | yogurt | bulunamadı / ispanak | bulunamadı / yogurt | bulunamadı / ayran |
| 2026-12-10_009 | ana_yemek_1 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | yaprak_sarma / yaprak_sarma | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_009 | ana_yemek_2 | eriste | bulunamadı / zeytinyagli_fasulye | bulunamadı / zeytinyagli_fasulye | bulunamadı / zeytinyagli_fasulye |
| 2026-12-10_011 | tatli_yogurt | yogurt | bulunamadı / cacik | bulunamadı / sulu_barbunya_yemegi | bulunamadı / ayran |
| 2026-12-10_011 | ana_yemek_1 | mercimek_corbasi | tarhana_corbasi / tarhana_corbasi | ekmek / ekmek | tarhana_corbasi / tarhana_corbasi |
| 2026-12-10_011 | ana_yemek_2 | eriste | patates_kizartmasi / eriste | patates_kizartmasi / patates_kizartmasi | patates_kizartmasi / patates_kizartmasi |
| artik_001 | corba | makarna | havuc / brokoli_corbasi | sulu_bamya_yemegi / brokoli_corbasi | meyve / tursu |
| artik_001 | tatli_yogurt | yogurt | bulunamadı / pirinc_pilavi | bulunamadı / ayran | bulunamadı / ayran |
| artik_001 | ana_yemek_2 | makarna | cipura / cipura | pirasa / zeytinyagli_fasulye | cipura / cipura |
