# Gerçek tepsi testi (test tepsileri, 26 fotoğraf, 55 yemekli + 44 boş bölme)

Menüye bakılmadan, modelin bildiği bütün yemekler arasından seçim. Boş bölmeler: yemek yok ya da yalnızca peçete, bardak, paket; doğru cevap "boş".

| Model | Yemekli bölme, uygulamadaki gibi | Yemekli bölme, bölmenin tamamı | Boş bölmeye boş dedi (uygulama) | Boş bölmeye boş dedi (bölmenin tamamı) |
|---|---|---|---|---|
| v4 | %38.2 (21/55) | %58.2 (32/55) | 19/44 | 0/44 |
| v5 | %58.2 (32/55) | %54.5 (30/55) | 14/44 | 21/44 |
| v6 | %80.0 (44/55) | %78.2 (43/55) | 32/44 | 39/44 |

Yemek başına doğru sayısı (uygulamadaki gibi):

| Yemek | v4 | v5 | v6 |
|---|---|---|---|
| bos | 0/0 | 0/0 | 0/0 |
| brokoli_corbasi | 0/9 | 0/9 | 9/9 |
| dugun_corbasi | 2/2 | 2/2 | 2/2 |
| ekmek | 0/3 | 0/3 | 0/3 |
| eriste | 2/3 | 3/3 | 2/3 |
| kremali_mantar_corbasi | 0/1 | 0/1 | 0/1 |
| kuru_fasulye | 3/3 | 3/3 | 3/3 |
| makarna | 0/2 | 0/2 | 0/2 |
| mercimek_corbasi | 3/5 | 4/5 | 4/5 |
| patates_puresi | 2/3 | 1/3 | 3/3 |
| pirinc_pilavi | 4/9 | 8/9 | 8/9 |
| snitzel+patates_puresi | 0/3 | 1/3 | 3/3 |
| tursu | 1/2 | 1/2 | 1/2 |
| yemek_degil | 0/0 | 0/0 | 0/0 |
| yogurt | 0/5 | 4/5 | 4/5 |
| zeytinyagli_fasulye | 4/5 | 5/5 | 5/5 |

Bölme bölme tahminler (uygulamadaki gibi / bölmenin tamamı):

| Fotoğraf | Bölme | Gerçek | v4 | v5 | v6 |
|---|---|---|---|---|---|
| 2026-12-08_001 | corba | yemek_degil | manti / patlican_kebabi | manti / patlican_kebabi | boş / boş |
| 2026-12-08_001 | tatli_yogurt | tursu | biber_dolma / tursu | biber_dolma / rosto_kofte | sehriye_corbasi / rosto_kofte |
| 2026-12-08_001 | ana_yemek_1 | bos | boş / mercimek_corbasi | boş / boş | boş / boş |
| 2026-12-08_001 | ana_yemek_2 | bos | boş / eriste | boş / boş | boş / boş |
| 2026-12-08_003 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_003 | tatli_yogurt | yemek_degil | yogurt / sulu_barbunya_yemegi | yogurt / cig_kofte | boş / cig_kofte |
| 2026-12-08_003 | ana_yemek_1 | bos | boş / pirinc_pilavi | boş / boş | boş / boş |
| 2026-12-08_003 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-08_005 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_005 | tatli_yogurt | bos | siyah_zeytin / pirinc_pilavi | siyah_zeytin / pirinc_pilavi | siyah_zeytin / boş |
| 2026-12-08_005 | ana_yemek_1 | dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi |
| 2026-12-08_005 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-08_dolu_002 | corba | kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye | kuru_fasulye / kuru_fasulye |
| 2026-12-08_dolu_002 | tatli_yogurt | tursu | tursu / tursu | tursu / tursu | tursu / tursu |
| 2026-12-08_dolu_002 | ana_yemek_1 | dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi | dugun_corbasi / dugun_corbasi |
| 2026-12-08_dolu_002 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-09_001 | corba | kremali_mantar_corbasi | boş / dugun_corbasi | mercimek_corbasi / mercimek_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-09_001 | tatli_yogurt | yemek_degil | boş / midye_dolma | boş / boş | boş / boş |
| 2026-12-10_001 | corba | mercimek_corbasi | boş / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_001 | tatli_yogurt | yemek_degil | turk_kahvesi / sahlep | turk_kahvesi / turk_kahvesi | turk_kahvesi / boş |
| 2026-12-10_001 | ana_yemek_1 | bos | boş / pirinc_pilavi | boş / boş | boş / boş |
| 2026-12-10_001 | ana_yemek_2 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_003 | corba | mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_003 | tatli_yogurt | yogurt | boş / yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_003 | ana_yemek_1 | bos | siyah_zeytin / cipura | siyah_zeytin / boş | siyah_zeytin / boş |
| 2026-12-10_003 | ana_yemek_2 | zeytinyagli_fasulye | mercimek_corbasi / mercimek_corbasi | zeytinyagli_fasulye / mercimek_corbasi | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_005 | corba | mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_005 | tatli_yogurt | yogurt | boş / yogurt | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-10_005 | ana_yemek_1 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_005 | ana_yemek_2 | eriste | eriste / zeytinyagli_fasulye | eriste / boş | boş / boş |
| 2026-12-10_007 | corba | yemek_degil | ayran / sulu_barbunya_yemegi | mercimek_corbasi / sulu_barbunya_yemegi | boş / boş |
| 2026-12-10_007 | tatli_yogurt | yemek_degil | yaprak_sarma / yogurt | yogurt / yogurt | boş / boş |
| 2026-12-10_007 | ana_yemek_1 | yemek_degil | turk_kahvesi / turk_kahvesi | turk_kahvesi / turk_kahvesi | turk_kahvesi / turk_kahvesi |
| 2026-12-10_007 | ana_yemek_2 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_009 | corba | mercimek_corbasi | mercimek_corbasi / pirinc_pilavi | mercimek_corbasi / pirinc_pilavi | mercimek_corbasi / pirinc_pilavi |
| 2026-12-10_009 | tatli_yogurt | yogurt | boş / yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_009 | ana_yemek_1 | zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_009 | ana_yemek_2 | eriste | eriste / eriste | eriste / zeytinyagli_fasulye | eriste / zeytinyagli_fasulye |
| 2026-12-10_011 | corba | bos | boş / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi |
| 2026-12-10_011 | tatli_yogurt | yogurt | boş / yogurt | yogurt / yogurt | yogurt / yogurt |
| 2026-12-10_011 | ana_yemek_1 | mercimek_corbasi | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye | zeytinyagli_fasulye / zeytinyagli_fasulye |
| 2026-12-10_011 | ana_yemek_2 | eriste | patates_kizartmasi / patates_kizartmasi | eriste / eriste | eriste / eriste |
| artik_001 | corba | makarna | meyve / mercimek_corbasi | meyve / boş | meyve / boş |
| artik_001 | tatli_yogurt | yogurt | boş / yogurt | yogurt / yogurt | yogurt / yogurt |
| artik_001 | ana_yemek_2 | makarna | eriste / eriste | eriste / eriste | eriste / eriste |
| 2026-12-14_002 | corba | bos | boş / yogurt | yogurt / yogurt | boş / boş |
| 2026-12-14_002 | tatli_yogurt | bos | siyah_zeytin / yogurt | yogurt / boş | cay / boş |
| 2026-12-14_002 | ana_yemek_2 | bos | baklava / yogurt | hamsi_tava / boş | sulu_bamya_yemegi / boş |
| 2026-12-14_003 | corba | bos | yogurt / yogurt | yogurt / yogurt | yogurt / boş |
| 2026-12-14_003 | tatli_yogurt | bos | siyah_zeytin / yogurt | cay / boş | midye_tava / boş |
| 2026-12-14_003 | ana_yemek_2 | bos | cay / pirinc_pilavi | cay / boş | sucuklu_yumurta / boş |
| 2026-12-14_004 | corba | yemek_degil | yogurt / yogurt | yogurt / yogurt | boş / boş |
| 2026-12-14_004 | tatli_yogurt | yemek_degil | boş / cay | cay / cay | boş / boş |
| 2026-12-14_004 | ana_yemek_1 | yemek_degil | sulu_bamya_yemegi / yogurt | ayran / yogurt | yogurt / boş |
| 2026-12-14_004 | ana_yemek_2 | yemek_degil | boş / karnabahar | boş / boş | boş / boş |
| 2026-12-14_005 | corba | yemek_degil | zeytinyagli_fasulye / zeytinyagli_fasulye | tarhana_corbasi / tarhana_corbasi | boş / boş |
| 2026-12-14_005 | tatli_yogurt | yemek_degil | boş / yaprak_sarma | boş / boş | boş / boş |
| 2026-12-14_005 | ana_yemek_1 | yemek_degil | cig_kofte / yogurt | cig_kofte / yogurt | boş / yogurt |
| 2026-12-14_005 | ana_yemek_2 | yemek_degil | boş / beyaz_lahana_sarmasi | boş / boş | boş / boş |
| 2026-12-14_006 | corba | yemek_degil | zeytinyagli_fasulye / yogurt | kiymali_bezelye / yogurt | boş / boş |
| 2026-12-14_006 | tatli_yogurt | yemek_degil | boş / levrek | siyah_zeytin / siyah_zeytin | boş / boş |
| 2026-12-14_006 | ana_yemek_1 | yemek_degil | yogurt / yogurt | ayran / yogurt | boş / yogurt |
| 2026-12-14_006 | ana_yemek_2 | yemek_degil | boş / tursu | boş / boş | boş / boş |
| 2026-12-14_014 | corba | brokoli_corbasi | boş / mercimek_corbasi | mercimek_corbasi / mercimek_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_014 | tatli_yogurt | bos | boş / yaprak_sarma | mercimek_corbasi / mercimek_corbasi | boş / boş |
| 2026-12-14_014 | ana_yemek_1 | yemek_degil | ayran / cig_kofte | ayran / cig_kofte | boş / boş |
| 2026-12-14_014 | ana_yemek_2 | bos | boş / mercimek_corbasi | boş / boş | boş / boş |
| 2026-12-14_015 | corba | brokoli_corbasi | boş / sebze_corbasi | sebze_corbasi / sebze_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_015 | tatli_yogurt | bos | boş / yaprak_sarma | boş / boş | boş / boş |
| 2026-12-14_015 | ana_yemek_1 | yemek_degil | ayran / yogurt | ayran / yogurt | boş / boş |
| 2026-12-14_015 | ana_yemek_2 | bos | mercimek_corbasi / mercimek_corbasi | boş / boş | boş / boş |
| 2026-12-14_016 | corba | brokoli_corbasi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_016 | tatli_yogurt | bos | boş / mercimek_corbasi | boş / boş | boş / boş |
| 2026-12-14_016 | ana_yemek_1 | yemek_degil | ayran / yogurt | ayran / yogurt | boş / boş |
| 2026-12-14_016 | ana_yemek_2 | bos | sucuklu_yumurta / zeytinyagli_fasulye | sucuklu_yumurta / boş | sucuklu_yumurta / boş |
| 2026-12-14_017 | corba | brokoli_corbasi | boş / dugun_corbasi | dugun_corbasi / dugun_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_017 | tatli_yogurt | bos | boş / siyah_zeytin | yogurt / yogurt | boş / boş |
| 2026-12-14_017 | ana_yemek_1 | patates_puresi | patates_puresi / tavuk_suyu_corbasi | rosto_kofte / tavuk_suyu_corbasi | patates_puresi / patates_puresi |
| 2026-12-14_017 | ana_yemek_2 | pirinc_pilavi | boş / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_018 | corba | brokoli_corbasi | boş / dugun_corbasi | dugun_corbasi / dugun_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_018 | tatli_yogurt | bos | boş / yaprak_sarma | boş / boş | boş / boş |
| 2026-12-14_018 | ana_yemek_1 | patates_puresi | tavuk_suyu_corbasi / patates_puresi | rosto_kofte / rosto_kofte | patates_puresi / patates_puresi |
| 2026-12-14_018 | ana_yemek_2 | pirinc_pilavi | boş / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_019 | corba | brokoli_corbasi | yayla_corbasi / dugun_corbasi | yayla_corbasi / dugun_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_019 | tatli_yogurt | bos | cay / yogurt | siyah_zeytin / boş | boş / boş |
| 2026-12-14_019 | ana_yemek_1 | patates_puresi | patates_puresi / patates_puresi | patates_puresi / patates_puresi | patates_puresi / patates_puresi |
| 2026-12-14_019 | ana_yemek_2 | pirinc_pilavi | cay / pirinc_pilavi | cay / pirinc_pilavi | cay / pirinc_pilavi |
| 2026-12-14_dolu_004 | corba | brokoli_corbasi | boş / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_004 | tatli_yogurt | ekmek | mercimek_corbasi / tarhana_corbasi | mercimek_corbasi / tarhana_corbasi | snitzel / tarhana_corbasi |
| 2026-12-14_dolu_004 | ana_yemek_1 | snitzel+patates_puresi | omlet / patates_puresi | midye_tava / patates_puresi | snitzel / snitzel |
| 2026-12-14_dolu_004 | ana_yemek_2 | pirinc_pilavi | boş / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_dolu_005 | corba | brokoli_corbasi | boş / dugun_corbasi | dugun_corbasi / dugun_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_005 | tatli_yogurt | ekmek | tarhana_corbasi / tarhana_corbasi | tarhana_corbasi / tarhana_corbasi | tarhana_corbasi / sahlep |
| 2026-12-14_dolu_005 | ana_yemek_1 | snitzel+patates_puresi | dondurma / dondurma | patates_puresi / patates_puresi | snitzel / snitzel |
| 2026-12-14_dolu_005 | ana_yemek_2 | pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
| 2026-12-14_dolu_006 | corba | brokoli_corbasi | boş / dugun_corbasi | dugun_corbasi / dugun_corbasi | brokoli_corbasi / brokoli_corbasi |
| 2026-12-14_dolu_006 | tatli_yogurt | ekmek | tarhana_corbasi / tarhana_corbasi | tarhana_corbasi / tarhana_corbasi | tarhana_corbasi / tarhana_corbasi |
| 2026-12-14_dolu_006 | ana_yemek_1 | snitzel+patates_puresi | mumbar_dolmasi / mumbar_dolmasi | mumbar_dolmasi / mumbar_dolmasi | snitzel / snitzel |
| 2026-12-14_dolu_006 | ana_yemek_2 | pirinc_pilavi | kuru_fasulye / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi | pirinc_pilavi / pirinc_pilavi |
