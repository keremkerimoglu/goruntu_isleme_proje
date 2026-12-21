# Kalan miktar testi (test ayrımı: 26 fotoğraf, 99 bölme)

Gerçek değer: elle etiketlenen doluluk seviyesi (hiç yenmemiş / az yenmiş / bitmiş). Yüzde veren yöntemlerde seviye: <%15 bitmiş, ≥%85 hiç yenmemiş, arası az yenmiş. Yemek adı etiketten alındı.

| Yöntem | Doğruluk | Makro F1 | Hiç yenmemişte hata (gerçek %100) | Bitmişte hata (gerçek %0) | Az yenmişte ortalama tahmin |
|---|---|---|---|---|---|
| Alan (eski: Otsu, sabit %85 payda) | %62.6 | 0.438 | 64.9 puan | 3.9 puan | %27 |
| Alan (histerezis + yemek başına tam porsiyon) | %63.6 | 0.556 | 58.9 puan | 5.9 puan | %40 |
| Doluluk modeli + alan | %89.9 | 0.869 | 6.3 puan | 2.8 puan | %60 |
| Doluluk modeli + alan + çorba kenar kontrolü (uygulama) | %91.9 | 0.900 | 6.3 puan | 1.8 puan | %55 |

## Sınıf başına (kesinlik / duyarlılık / F1)

| Yöntem | Hiç yenmemiş | Az yenmiş | Bitmiş |
|---|---|---|---|
| Alan (eski: Otsu, sabit %85 payda) | 0.00 / 0.00 / 0.00 (n=24) | 0.40 / 0.67 / 0.50 (n=21) | 0.75 / 0.89 / 0.81 (n=54) |
| Alan (histerezis + yemek başına tam porsiyon) | 0.73 / 0.33 / 0.46 (n=24) | 0.43 / 0.48 / 0.45 (n=21) | 0.69 / 0.83 / 0.76 (n=54) |
| Doluluk modeli + alan | 0.81 / 0.92 / 0.86 (n=24) | 0.88 / 0.71 / 0.79 (n=21) | 0.95 / 0.96 / 0.95 (n=54) |
| Doluluk modeli + alan + çorba kenar kontrolü (uygulama) | 0.92 / 0.92 / 0.92 (n=24) | 0.85 / 0.81 / 0.83 (n=21) | 0.95 / 0.96 / 0.95 (n=54) |

## Tam porsiyon alanları (eğitim tepsilerinden, tools/tam_porsiyon.py)

| Yemek | Tam porsiyon / bölme alanı | Dolu örnek |
|---|---|---|
| dugun_corbasi | 0.74 | 1 |
| kuru_fasulye | 0.74 | 3 |
| mercimek_corbasi | 0.74 | 1 |
| patates_puresi | 0.53 | 3 |
| snitzel | 0.47 | 6 |
| tursu | 0.38 | 2 |
| zeytinyagli_fasulye | 0.84 | 1 |
| brokoli_corbasi | ölçülemiyor (çeliğe çok yakın): yalnızca seviye | 7 |
| pirinc_pilavi | ölçülemiyor (çeliğe çok yakın): yalnızca seviye | 10 |
| yogurt | ölçülemiyor (çeliğe çok yakın): yalnızca seviye | 1 |

Az yenmiş bölmelerde kullanılan değer: alanı ölçülebilen yemekte alan / tam porsiyon (9 bölme), diğerlerinde %49 (11 bölme; eğitimdeki az yenmiş bölmelerin medyanı).

Çorba kenar kontrolü: doluluk modeli bir çorbaya "hiç yenmemiş" dediğinde, çorba yüzeyinin bölme kenarından ne kadar içeride olduğu ölçülür (eğimli duvarlar: çorba azaldıkça duvar görünür). 10 çorba bölmesi ölçüldü, 3 tanesi "az yenmiş"e çevrildi. Eşik (52 px) etiketli bütün çorbalara bakılarak seçildi; bu satırın test sonucu iyimserdir.

![Karışıklık matrisleri](kalan_testi.png)
