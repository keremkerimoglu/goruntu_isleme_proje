# Gerçek tepsi testi (test tepsileri, 26 fotoğraf, 55 yemekli + 44 boş bölme)

Menüye bakılmadan, modelin bildiği bütün yemekler arasından seçim. Boş bölmeler: yemek yok ya da yalnızca peçete, bardak, paket; doğru cevap "boş".

| Model | Yemekli bölme, uygulamadaki gibi | Yemekli bölme, bölmenin tamamı | Boş bölmeye boş dedi (uygulama) | Boş bölmeye boş dedi (bölmenin tamamı) |
|---|---|---|---|---|
| v7 | %80.0 (44/55) | %78.2 (43/55) | 44/44 | 43/44 |
| v8 | %87.3 (48/55) | %87.3 (48/55) | 38/44 | 38/44 |

Yemek başına doğru sayısı (uygulamadaki gibi):

| Yemek | v7 | v8 |
|---|---|---|
| bos | 0/0 | 0/0 |
| brokoli_corbasi | 9/9 | 9/9 |
| dugun_corbasi | 2/2 | 2/2 |
| ekmek | 0/3 | 3/3 |
| eriste | 2/3 | 2/3 |
| kremali_mantar_corbasi | 0/1 | 0/1 |
| kuru_fasulye | 3/3 | 3/3 |
| makarna | 0/2 | 0/2 |
| mercimek_corbasi | 4/5 | 4/5 |
| patates_puresi | 3/3 | 3/3 |
| pirinc_pilavi | 8/9 | 8/9 |
| snitzel+patates_puresi | 3/3 | 3/3 |
| tursu | 1/2 | 1/2 |
| yemek_degil | 0/0 | 0/0 |
| yogurt | 4/5 | 5/5 |
| zeytinyagli_fasulye | 5/5 | 5/5 |

Bölme bölme tahminler (uygulamadaki gibi / bölmenin tamamı):

| Fotoğraf | Bölme | Gerçek | v7 | v8 |
|---|---|---|---|---|
| 2026-12-08_001 | corba | yemek_degil | boş / boş | boş / boş |
| 2026-12-08_001 | tatli_yogurt | tursu | sulu_barbunya_yemegi / rosto_kofte | sulu_barbunya_yemegi / sulu_barbunya_yemegi |
| 2026-12-08_001 | ana_yemek_1 | bos | boş / boş | boş / boş |
| 2026-12-08_001 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-08_003 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_003 | tatli_yogurt | yemek_degil | boş / boş | cay / cig_kofte |
| 2026-12-08_003 | ana_yemek_1 | bos | boş / boş | boş / boş |
| 2026-12-08_003 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-08_005 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_005 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-08_005 | ana_yemek_1 | dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi |
| 2026-12-08_005 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-08_dolu_002 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_dolu_002 | tatli_yogurt | tursu | tursu / tursu | tursu / tursu |
| 2026-12-08_dolu_002 | ana_yemek_1 | dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi |
| 2026-12-08_dolu_002 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-09_001 | corba | kremali_mantar_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-09_001 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-10_001 | corba | mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_001 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-10_001 | ana_yemek_1 | bos | boş / boş | boş / boş |
| 2026-12-10_001 | ana_yemek_2 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_003 | corba | mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_003 | tatli_yogurt | yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_003 | ana_yemek_1 | bos | boş / boş | boş / boş |
| 2026-12-10_003 | ana_yemek_2 | zeytinyagli_fasulye | zeytinyagli_fasulye / ispanak | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_005 | corba | mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_005 | tatli_yogurt | yogurt | pirinc_pilavi / pirinc_pilavi | yogurt / yogurt |
| 2026-12-10_005 | ana_yemek_1 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_005 | ana_yemek_2 | eriste | boş / boş | boş / boş |
| 2026-12-10_007 | corba | yemek_degil | boş / boş | ekmek / ekmek |
| 2026-12-10_007 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-10_007 | ana_yemek_1 | yemek_degil | boş / boş | boş / boş |
| 2026-12-10_007 | ana_yemek_2 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_009 | corba | mercimek_corbasi | mercimek_corbasi / brokoli_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_009 | tatli_yogurt | yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_009 | ana_yemek_1 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_009 | ana_yemek_2 | eriste | eriste / zeytinyagli_fasulye | eriste / zeytinyagli_fasulye |
| 2026-12-10_011 | corba | bos | boş / boş | boş / boş |
| 2026-12-10_011 | tatli_yogurt | yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_011 | ana_yemek_1 | mercimek_corbasi | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_011 | ana_yemek_2 | eriste | eriste / eriste | eriste / eriste |
| artik_001 | corba | makarna | boş / boş | boş / boş |
| artik_001 | tatli_yogurt | yogurt | yogurt / yogurt | yogurt / yogurt |
| artik_001 | ana_yemek_2 | makarna | eriste / eriste | eriste / eriste |
| 2026-12-14_002 | corba | bos | boş / boş | boş / boş |
| 2026-12-14_002 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_002 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-14_003 | corba | bos | boş / boş | boş / boş |
| 2026-12-14_003 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_003 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-14_004 | corba | yemek_degil | boş / boş | ekmek / ekmek |
| 2026-12-14_004 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_004 | ana_yemek_1 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_004 | ana_yemek_2 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_005 | corba | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_005 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_005 | ana_yemek_1 | yemek_degil | boş / boş | ekmek / yogurt |
| 2026-12-14_005 | ana_yemek_2 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_006 | corba | yemek_degil | boş / boş | ekmek / ekmek |
| 2026-12-14_006 | tatli_yogurt | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_006 | ana_yemek_1 | yemek_degil | boş / yogurt | ekmek / yogurt |
| 2026-12-14_006 | ana_yemek_2 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_014 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_014 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_014 | ana_yemek_1 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_014 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-14_015 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_015 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_015 | ana_yemek_1 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_015 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-14_016 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_016 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_016 | ana_yemek_1 | yemek_degil | boş / boş | boş / boş |
| 2026-12-14_016 | ana_yemek_2 | bos | boş / boş | boş / boş |
| 2026-12-14_017 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_017 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_017 | ana_yemek_1 | patates_puresi | patates_puresi / patates_puresi | patates_puresi / patates_puresi |
| 2026-12-14_017 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_018 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_018 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_018 | ana_yemek_1 | patates_puresi | patates_puresi / patates_puresi | patates_puresi / patates_puresi |
| 2026-12-14_018 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_019 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_019 | tatli_yogurt | bos | boş / boş | boş / boş |
| 2026-12-14_019 | ana_yemek_1 | patates_puresi | patates_puresi / patates_puresi | patates_puresi / patates_puresi |
| 2026-12-14_019 | ana_yemek_2 | pirinc_pilavi | cay / pirinc_pilavi | ekmek / pirinc_pilavi |
| 2026-12-14_dolu_004 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_004 | tatli_yogurt | ekmek | tarhana_corbasi / tarhana_corbasi | ekmek / ekmek |
| 2026-12-14_dolu_004 | ana_yemek_1 | snitzel+patates_puresi | snitzel / snitzel | snitzel / snitzel |
| 2026-12-14_dolu_004 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_dolu_005 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_005 | tatli_yogurt | ekmek | tarhana_corbasi / tarhana_corbasi | ekmek / ekmek |
| 2026-12-14_dolu_005 | ana_yemek_1 | snitzel+patates_puresi | snitzel / snitzel | snitzel / snitzel |
| 2026-12-14_dolu_005 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_dolu_006 | corba | brokoli_corbasi | brokoli_corbasi / brokoli_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_006 | tatli_yogurt | ekmek | tarhana_corbasi / ekmek | ekmek / ekmek |
| 2026-12-14_dolu_006 | ana_yemek_1 | snitzel+patates_puresi | snitzel / snitzel | snitzel / snitzel |
| 2026-12-14_dolu_006 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
