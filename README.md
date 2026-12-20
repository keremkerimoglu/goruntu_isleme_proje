# Tabldot Yemek İsrafı Analizi

Tabldot tepsisinin fotoğrafından her bölmedeki yemeği tanıyan, ne kadarının kaldığını tahmin eden ve günün israf özetini çıkaran bir MVP ("3000 kişiye verilen ıspanağın %27'si, yaklaşık 160 kg, çöpe gitti"). Görüntü İşleme dersi projesi.

Akış: tepsi çöpe dökülmeden hemen önce fotoğraflanır → tepsi bulunup düzeltilir → her bölmedeki yemek bölgesi ayrılır → **YOLO** yemeğin ne olduğunu söyler → tahmin **günün menüsüyle karşılaştırılır** → bölmenin yüzde kaçının dolu olduğu hesaplanır → gün sonunda servis sayısıyla genellenip yemek bazında porsiyon ve kg olarak raporlanır.

Tepsi tespiti, segmentasyon ve kalan oran ekibin yazdığı klasik görüntü işleme hattıdır. Yemek tanımada YOLO ana yöntemdir; ekibin NumPy ile yazdığı k-NN her sonuçta karşılaştırma olarak da hesaplanır ve değerlendirmede iki yöntem kıyaslanır. Günün menüsü 4 yemekle sınırlı olduğu için tanıma, yüzlerce sınıf yerine yalnızca o günün yemekleri arasında doğrulanır.

## Kurulum

Python 3.12+ önerilir (proje 3.14 ile geliştirildi).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.menu yukle data/menu/aralik_2026.csv   # menüyü SQLite'a yükler
pytest -q                                          # kendi algoritmalarımız vs OpenCV / scikit-learn
```

## Kullanım

| İş | Komut |
|---|---|
| Arayüz | `streamlit run src/app.py` |
| YOLO modelini eğit (referans görsellerden) | `pip install -r requirements-yolo.txt` sonra `python tools/yolo_egit.py` |
| Bir günün menüsü | `python -m src.menu goster 2026-12-10` |
| Tepsiyi otomatik bul ve bölmeleri çiz | `python tools/bolme_demo.py data/ornekler/artik_001.jpg --otomatik` |
| Köşeleri elle işaretle | `python tools/kose_sec.py <foto>` |
| Sentetik test tepsileri üret | `python -m src.simulate --tarih 2026-12-10 --adet 100` |
| Değerlendirme (metrikler + deneyler) | `python -m src.evaluate data/sentetik/2026-12-10` |
| Referans görseli aktar: TurkishFood102 (Kaggle zip'i) | `python tools/turkishfood102_aktar.py --kaynak <archive.zip> --hepsi --adet 150` |
| Referans görseli aktar: TurkishFoods-25 | `python tools/turkishfoods_aktar.py --siniflar ispanak kuru_fasulye pirinc_pilavi izmir_kofte asure gozleme lokum simit --adet 150` |
| Referans görseli aktar: Roboflow turkish-food (kesitler) | `python tools/roboflow_aktar.py` |
| Yakın-kopya görselleri kenara al (dHash) | `python tools/kopya_temizle.py --kuru`, sonra `python tools/kopya_temizle.py` |
| Eğitim raporunu yeniden üret | `python tools/egitim_raporu.py` |
| Süren eğitimi izle (ikinci pencerede) | `.venv\Scripts\python tools\egitim_durumu.py --izle` |
| Yarım kalan eğitimi sürdür | `python tools/yolo_egit.py --devam` (ya da `egitimi_baslat.bat --devam`) |
| Gerçek tepsi kırpımlarını eğitime aktar (etiketlerden ve boş tepsi fotoğraflarından) | `python tools/gercek_aktar.py` |
| Gerçek kırpımlarla ince ayar | `python tools/yolo_egit.py --ince-ayar --mevcut-veri --tur 20` |
| Son eğitimin model, ONNX ve raporunu yeniden üret (eğitmeden) | `python tools/yolo_egit.py --sonuclari-yenile` |
| Gerçek tepsilerde modelleri karşılaştır (etiketli test) | `python tools/gercek_karsilastir.py` |
| Referans görsel durumu / %70-%30 ayırma | `python tools/referans_hazirla.py 2026-12-10 [--ayir]` |
| Dolu tepsilerden tam porsiyon ölçümü | `python tools/tam_porsiyon.py data/dolu/*.jpg` |

### Telefondan erişim

- **Aynı Wi-Fi:** `streamlit run src/app.py --server.address 0.0.0.0` ve telefonda `http://<bilgisayar-ip>:8501`. Fotoğraf yükleme alanı telefonda kamerayı da açabilir.
- **Canlı kamera (`st.camera_input`):** tarayıcılar kamerayı yalnızca HTTPS'te açar. `ngrok http 8501` ile HTTPS adresi alın veya uygulamayı Streamlit Community Cloud'a yükleyin.
- Sunumda internet sorunu yaşanırsa uygulama dizüstünde yerelde çalışır; yedek ekran kaydı alın.

### Başka bir arayüzden kullanmak (web sitesi, API)

`src/servis.py` analizi tek bir fonksiyon olarak verir; model bir kez yüklenir, her fotoğraf için JSON'a çevrilebilir bir sözlük döner. Menüye bakılmaz (tarih verilirse menü yalnızca uyarı için kullanılır), boş kararı ve kalan yüzdesi uygulamadakiyle aynıdır.

```python
from src.servis import TepsiServisi
servis = TepsiServisi()                      # sunucu açılırken bir kez
sonuc = servis.analiz(foto_baytlari, tarih="2026-12-14", gorseller=True)
```

Her bölme için: `durum` (yemek/bos), `yemek`, `yemek_adi`, `guven`, `kalan_yuzde` (ölçülemediyse `null`), `miktar_olculemedi`, `menu_uyarisi` ve en olası 5 yemek (`adaylar`). `gorseller=True` ile düzeltilmiş tepsi ve yemek maskeleri base64 JPEG olarak gelir. Tepsi bulunamazsa `{"tepsi_bulundu": false, "hata": "..."}` döner. Komut satırından denemek için: `python -m src.servis data/ornekler/artik_001.jpg --tarih 2026-12-10`. Ayrıntılı alan listesi dosyanın başındaki açıklamada.

Sistem bu yemekhanenin 5 bölmeli çelik tepsisine göre kurulmuştur (`data/tepsi/bolmeler.json`): başka biçimde bir tepsinin fotoğrafında bölmeler yanlış yere düşer.

## YOLO ile yemek tanıma

YOLO **sınıflandırma** modunda kullanılır (varsayılan `yolo26s-cls`; ilk deneme `yolo11n-cls` ile yapıldı): segmentasyonun bulduğu yemek bölgesi kırpılır ve model "bu kırpım hangi yemek?" sorusunu, eğitildiği tüm yemekler arasında olasılıklarla cevaplar. Tepsinin tamamında kutu çizen tespit modu, yüzlerce tepsi fotoğrafının elle etiketlenmesini gerektirdiği için seçilmedi.

**Eğitim** (`tools/yolo_egit.py`, eğitim yapılacak bilgisayarda; PyTorch indirir):

```bash
pip install -r requirements-yolo.txt
python tools/yolo_egit.py --tarih 2026-12-10      # yalnızca test gününün yemekleri
python tools/yolo_egit.py                         # referans görseli olan tüm yemekler
```

Referans görselleri açık lisanslı üç veri setinden gelir: [TurkishFood102](https://www.kaggle.com/datasets/bingolo/turkishcuisinenet) (CC BY 4.0), [TurkishFoods-25](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25) (Apache-2.0) ve [Roboflow turkish-food](https://universe.roboflow.com/kerems-workspace-vneuv/turkish-food-1cctb) (CC BY 4.0; tespit veri seti olduğu için her yemeğin kutusu/çokgeni kesilerek alınır). Bu setlerde olmayan 17 yemeğin görselleri elle toplandı. Setler aynı internet fotoğraflarını paylaşabildiği için aktarmadan sonra `tools/kopya_temizle.py` yakın-kopyaları fark karmasıyla (dHash) bulup `harici_veri/kopyalar/` altına taşır; böylece aynı fotoğraf hem eğitimde hem doğrulamada yer alıp doğruluğu şişirmez. Her görselin kaynağı `data/kaynaklar.csv` dosyasındadır. Veri seti `data/referans/<yemek>/` görsellerinden ve bu görsellerin dokusu boş tepsi şablonundaki bölmelere artık olarak yerleştirilerek üretilen sentetik kırpımlardan kurulur (%85 eğitim, %15 doğrulama; `test/` alt klasörleri eğitimde hiç kullanılmaz). Sentetik kırpımlarda görselin tamamı değil ortadaki yemek bölgesi kullanılır (tabak kenarı ve masa tepsiye yapışmasın diye); az görselli yemekler eğitim tarafında kopyalanarak en az 60 görsele tamamlanır. Sonuç `models/yemek_yolo_cls.onnx` (+ `.json`) olarak kaydedilir; uygulama ve değerlendirme bu dosyayı otomatik bulur. Süre ve metrikler `ciktilar/egitim_raporu/` altına yazılır. Her yeni eğitim başlarken önceki eğitimin model, rapor ve grafikleri `ciktilar/eski/v<N>_<tarih>_<model>/` altına kopyalanır; eski çıktılar silinmez ve sunumda karşılaştırılabilir (`ciktilar/eski/BENIOKU.md`). Çalıştırmak için yalnızca `onnxruntime` gerekir.

**Gerçek tepsi fotoğrafları.** Yemekhanede çektiğimiz tepsilerin her bölmesinde ne olduğu `data/gercek/etiketler.csv` dosyasında yazılıdır (yemek, ya da boş / yemek değil / belirsiz). Tepsiler gün gün yarı yarıya **eğitim** ve **test** diye ayrılır. `tools/gercek_aktar.py` eğitim tepsilerinden bölme kırpımları çıkarır (`data/referans/<yemek>/gercek_*.jpg`); bunlar eğitime çoğaltılarak (`--gercek-tekrar`) konur, doğrulamaya hiç konmaz. `tools/yolo_egit.py --ince-ayar --mevcut-veri` son modelin ağırlıklarından düşük öğrenme hızıyla başlar ve önceki veri setini (aynı doğrulama setiyle) kullanır. Gerçek başarı, eğitimde hiç kullanılmayan test tepsilerinde `tools/gercek_karsilastir.py` ile ölçülür (menüye bakılmadan, bütün yemekler arasından; sonuçlar `ciktilar/gercek_tepsi_testi.md`).

**Gerçek tepsilerde bölütme.** Etiketli 22 fotoğrafta bölütme 67 yemekli bölmenin 54'ünde yemek buluyor (duvar alt sınırına üst sınır ve beyaz yemek ipuçlarından önce 47); boş 10 bölmenin 2'sinde yanlış alarm veriyor (önce de 2). Dolu tepsilerde yemeğin kaplandığı alan ortalama %32'den %45'e çıktı. Hâlâ bulunamayanlar çoğunlukla çelikteki ince yoğurt ve pilav kalıntıları: parlaklıkları ve renkleri boş çeliğinkiyle aynı. Eşikler bu 22 fotoğrafa bakılarak seçildiği için sayılar iyimser olabilir.

**Gerçek test tepsilerinde sonuçlar** (31 yemekli bölme, menüye bakılmadan, yeni bölütmeyle):

| Model | Uygulamadaki gibi | Bölmenin tamamı |
|---|---|---|
| v1 | %19,4 | %25,8 |
| v2 | %19,4 | %32,3 |
| v3 | %29,0 | %29,0 |
| v4: v3'ten ince ayar, 1. tur | %45,2 | %61,3 |
| v4: v3'ten ince ayar, son tur | %58,1 | %74,2 |
| v5: v4'ten ince ayar + boş bölme sınıfı (uygulamadaki model) | %80,6 | %67,7 |

Boş test bölmeleri (14; yemek yok ya da yalnızca peçete, bardak, paket): v4 uygulamada 6'sına, v5 5'ine "boş" diyor; bölmenin tamamı verilince v4 hiçbirine, v5 6'sına. Boş bölme sınıfı yalnızca 7 örnekle eğitildi; yemek dışı nesneler (kahve fincanı, paket) hâlâ yemek sanılıyor.

**14 Aralık çekimleri (yeni yemekler ve yabancı maddeler).** 77 fotoğraf geldi (brokoli çorbası, şnitzel ve patates püresi, pirinç pilavı, ekmek; ayran kabı, plastik bardak, peçete, paketli ekmek, tuz/şeker paketi). Aynı tepsinin farklı açılardan çekimleri gruplandı ve bir grup bütünüyle ya eğitime ya teste kondu (aynı tepsi iki tarafta olursa test sonucu şişer: veri sızıntısı). Birebir aynı dosyalar, tepsinin bulunamadığı yakın çekimler ve fazladan tekrarlar atlandı (`harici_veri/yemekhane_cekim/eslestirme_yeni.csv`). Sonuç: 25 artık tepsi, 9 dolu tepsi, 9 boş tepsi fotoğrafı. Yabancı maddeli bölmeler `yemek_degil` etiketlendi (doğru cevap "boş"; eğitimde boş bölme sınıfına gider). İki yemekli bölmeler baskın olan önce `snitzel+patates_puresi` diye etiketlenir: ikisinden birini söyleyen tahmin doğru sayılır, eğitim kırpımı ilk yemeğe gider. Böylece eğitim kırpımları 71'den 223'e, boş bölme örnekleri 7'den 69'a çıktı. Test seti 55 yemekli ve 44 boş bölmeye büyüdü; v5 bu büyük test setinde uygulamadaki gibi %58,2 (32/55), boşlara 14/44 "boş" diyor. Yeni gelen brokoli çorbası, ekmek ve şnitzeli gerçek tepside hiç görmediği için hepsini kaçırıyor; v6 bu çekimlerle ince ayarlandı (v5'ten, 20 tur, 15 Aralık, 1 saat; doğrulama top-1 %69,2).

**Boş kararı bölmenin tamamına sorulur.** Boş bölme sınıfı yalnızca bölmenin tamamından kırpımlarla eğitilir. Uygulama önceden "boş mu?" sorusunu bölütmenin bulduğu küçük kırpıma soruyordu; çelikteki bir parlamanın kırpımını model çay, siyah zeytin gibi bir yemeğe benzetiyordu. Şimdi (`src/yolo.py` `bolme_tahmini`) önce bölmenin tamamına bakılır: en olası sınıf boş bölmeyse bölme boştur. Değilse yemeğin adı bölütmenin kırpımından gelir (model kırpıma da boş derse yine boş). Bu kural v6'da yemek doğruluğunu değiştirmedi, boş bölmeleri 32/44'ten 42/44'e çıkardı.

**Büyük test setinde sonuçlar** (55 yemekli + 44 boş bölme, menüye bakılmadan, yeni boş kararıyla):

| Model | Yemekli bölme, uygulamadaki gibi | Yemekli bölme, bölmenin tamamı | Boş bölmeye "boş" dedi |
|---|---|---|---|
| v4 | %38,2 (21/55) | %58,2 | 19/44 |
| v5 | %56,4 (31/55) | %54,5 | 21/44 |
| v6 (uygulamadaki model) | %80,0 (44/55) | %78,2 | 42/44 |

Eski test tepsilerinde v6 yemekte v5 kadar (24/31), boşta daha iyi (12/14, v5 6/14). 14 Aralık test tepsilerinde yemek 7/24'ten 20/24'e, boş 15/30'dan 30/30'a çıktı. Bu ikinci sayı iyimserdir: test tepsileri eğitimdekilerden farklı tepsiler ama aynı gün, aynı menü ve aynı ışıkta çekildi. Kalan hatalar: bütün hamburger ekmeği (eğitimde yalnızca ekmek parçaları vardı), kremalı mantar çorbası → brokoli çorbası (ikisi de krem çorba), bir kahve fincanı (yemek sanılıyor), makarna ↔ erişte.

İnce ayarda erken durdurma ve "en iyi tur" seçimi yapılmaz, son tur ağırlıkları kullanılır: doğrulama seti gerçek tepsi içermez ve ince ayar boyunca doğruluğu yaklaşık sabit kalır (%69,5 → %69,2), yani "en iyi tur" gerçek tepsilerle ilgisiz küçük oynamalara göre seçilir. v4'te doğrulamaya göre en iyi tur 1. turdu. İki ağırlığı da test tepsilerinde ölçtük; bu karşılaştırma test tepsilerine bakılarak yapıldığı için iyimserdir. Yoğurdun beşi de bölmenin tamamı verilince doğru tanınıyor ama bölütme bulamadığı için kaçıyordu; bölmenin tamamını sınıflandırmak ise boş bölmelerde de yüksek güvenle yemek tahmin ettiriyordu (ör. boş bölmeye %97 pilav).

**Boş bölme sınıfı (`bos_bolme`).** Modele "boş" diyebileceği bir sınıf eklenir. Örnekleri `tools/gercek_aktar.py` çıkarır: eğitim tepsilerinde boş ya da yalnızca peçete, bardak, paket olan bölmeler ve boş tepsi fotoğraflarının bölmeleri (`data/tepsi/bos_tepsi.jpg`, `data/bos_tepsiler/*.jpg`). Uygulama (`src/yolo.py` `bolme_tahmini`) bu sınıfı bilen bir modelle şöyle karar verir: bölütme yemek bulduysa yemek kırpımı, bulamadıysa bölmenin tamamı sınıflandırılır; model "boş bölme" derse bölme boştur (bölütme bir parlama ya da peçete bulmuş olsa da). Yemek bölmenin tamamından tanındıysa miktarı ölçülemez ve öyle gösterilir. Sınıf sayısı değiştiği için ince ayar, önceki modelin son katmanını yeni sınıf listesine sınıf adıyla aktararak başlar (Ultralytics bu durumda son katmanı sıfırdan kurardı). `tools/gercek_karsilastir.py` boş test bölmelerini de ölçer (doğru cevap "boş"); boş sınıfı olmayan v4 bu 14 bölmenin 6'sına boş diyor (bölütmenin bir şey bulmadığı bölmeler).

**Menüyle karşılaştırma** (`src/yolo.py`). Varsayılan olarak menü tahmini değiştirmez, yalnızca uyarı verir: model bütün yemekler arasından seçer. Okulun menüsü yanlış olabilir (10 Aralık'ta menüde ıspanak yazıyordu, tepside taze fasulye vardı) ve bu yemekhane bölmeleri her gün aynı kullanmıyor (çorba bazen ana yemek bölmesinde). Gerçek test tepsilerinde menü kısıtı ve bölme ipucu 28 bölmenin 11'inde doğru cevabı imkânsız kıldı.

| Durum | Anlamı | Sonuç |
|---|---|---|
| Menüyle uyuşuyor | YOLO'nun tahmini günün menüsünde | YOLO tahmini kabul edilir |
| Menüde yok (uyarı) | YOLO menüde olmayan bir yemek gördü | YOLO tahmini kabul edilir; uyarı ve menüdeki en olası yemek gösterilir |

Arayüzdeki "Menü kısıtı" kutusu (son çare; varsayılan kapalı) açılırsa model yalnızca günün yemekleri arasından seçer: menüde olmayan bir yemek görürse menüdeki adaylardan en olasısı yazılır, model günün yemeklerinin hiçbirini tanımıyorsa k-NN kullanılır. "Bölme ipucu" yalnızca menü kısıtıyla birlikte çalışır ve adayları bölmenin kategorisiyle (çorba, ana/yan, ek) sınırlar.

## Doluluk: ne kadar yendi?

Her bölme için üç seviye verilir: **hiç yenmemiş**, **az yenmiş** (bir kısmı yenmiş, belirgin yemek kalmış), **bitmiş** (boş, yalnızca iz ya da peçete/bardak gibi yemek dışı nesne). Bunu `models/doluluk_cls.onnx` modeli bölmenin tamamına bakarak söyler (`src/doluluk.py`); arayüzde "Durum" sütunu, `src/servis.py` çıktısında `doluluk` alanıdır.

**Neden alan oranı yetmedi.** Eski yöntem kalan yüzdeyi bölütmenin bulduğu yemek alanından hesaplıyordu: yemek pikseli / (bölme alanı × 0,85). Çorba, pilav ve yoğurt çeliğe renkçe çok yakın olduğu için bölütme dolu bir bölmede bile alan bulamayabiliyor; ince bir iz ise tam kalınlıkta yemek gibi sayılıyor. Test bölmelerinde eski yöntem hiç yenmemiş 24 bölmenin 8'ine "bitmiş" dedi.

**Yöntem.** Etiketli gerçek tepsi bölmelerinin (beyaz dengesi yapılmış, düzeltilmiş tepsiden bölmenin tamamı) üç seviyeyle etiketlenmesi (`data/gercek/etiketler.csv`, `doluluk` sütunu) ve ImageNet'te önceden eğitilmiş yolo26s-cls'nin bu kırpımlarla ince ayarlanması (transfer öğrenme). Eğitim/test ayrımı yemek etiketleriyle aynıdır; boş tepsi fotoğraflarının bölmeleri eğitime "bitmiş" olarak eklenir. Veri az (160 eğitim bölmesi) olduğu için sabit 30 tur kullanılır, en iyi tur seçilmez. Ara denemeler (aynı test bölmelerinde): elle tasarlanmış doku/renk öznitelikleri + lojistik regresyon %77-78, ImageNet gömmeleri + lojistik regresyon (doğrusal yoklama) %83, ince ayar %90.

**Sonuç** (99 test bölmesi, eğitimde hiç kullanılmadı; `python tools/doluluk_egit.py --olc`, ayrıntı `ciktilar/doluluk_testi.md`):

| Yöntem | Doğru |
|---|---|
| Eski: bölütme alanı, eşik %10 / %60 | %72,7 (72/99) |
| Doluluk modeli | %89,9 (89/99) |

Hataların çoğu "az yenmiş" ile komşu seviyeler arasında (ör. dibinde çorba kalmış bölme). Etiketler tek kişinin gözüne dayanır ve sınırdaki bölmelerde tartışmalıdır; testler de eğitimle aynı günlerden. Yeniden eğitmek için: `python tools/doluluk_egit.py` (GPU'da birkaç dakika, CPU'da ~10 dakika). Bölütmenin alanından hesaplanan "Dolu %" sütunu karşılaştırma için arayüzde kalır.

## Günlük analiz

Her tepsi bir kişi sayılır: o gün analiz edilen tepsi sayısı servis sayısıdır. Test için servis sayısı arayüzde elle girilebilir (ör. 3000); bu durumda fotoğraflanan tepsiler örneklem kabul edilir ve sonuçlar %95 güven aralığıyla genellenir (`src/analiz.py`).

- Tepside bulunamayan yemek tamamen yenmiş (%0) sayılır.
- Çöpe giden porsiyon = servis sayısı × ortalama kalan oran; kg = porsiyon × gramaj.
- Porsiyon gramajları `data/menu/gramajlar.json` dosyasındadır. Şu anki değerler **varsayılandır**; yemekhaneden alınıp güncellenmelidir.

## Görüntü işleme hattı

```
fotoğraf ─► 1 yeniden boyutlandırma
         ─► 2 tepsi tespiti + perspektif düzeltme ──► 1200×800 üstten görünüm
         ─► 3 ön işleme: Gauss, gray-world beyaz dengesi, CLAHE
         ─► 4 bölmeler: şablon maskeleri (bolmeler.json)
         ─► 5 segmentasyon: Lab'da çelikten uzaklık, Otsu, açma/kapama, bağlı bileşen ─► kalan %
         ─► 6 tanıma: YOLO (yemek kırpımı) ─► günün menüsüyle karşılaştırma
                      k-NN (HSV histogramı, LBP, Lab) karşılaştırma için
         ─► SQLite ─► günlük analiz (servis sayısı × kalan oran → porsiyon, kg)
```

| Adım | Dosya | Yöntem |
|---|---|---|
| 1-3 | `src/preprocess.py` | Ayrılabilir Gauss filtresi (kendi konvolüsyonumuz), gray-world (tepsi duvarlarına göre), CLAHE (OpenCV, L kanalı) |
| 2 | `src/tray_detect.py` | Aday dörtgenler: Canny + kontur + `approxPolyDP`, kenar şeridinden arka plan renk modeli (k-means), şablon eşleştirme (NCC). Tepsi kadrajı dolduruyorsa fotoğrafın kendisi de aday olur; tepsi için fazla uzun dörtgenler (kenar oranı > 2,1, ör. yalnızca üst sıra bölmeler) elenir. Adaylar şablonla yöne duyarlı kenar benzerliğiyle 4 dönmede ve 4 aynalı yönde puanlanır (kaşık bölmesi sağda olan aynalı tepsi modelleri için); aynalı yön ancak düz yönden 0,05 daha benzerse seçilir. Kaba-ince yerel aramayla ince ayarlanır. |
| 2 | `src/tray_template.py` | Homografi, 4 yön arasından seçim, köşe ince ayarı, bölme maskeleri |
| 5 | `src/segment.py` | Çelik rengi aynı fotoğraftaki tepsi duvarlarından öğrenilir (medyan/MAD). Bölme başına Otsu (kendi), duvarlardan alt sınır (en çok 6 birim: duvara dökülen yemek ya da ambalaj eşiği yükseltmesin), açma/kapama (kendi), bağlı bileşen. Beyaz yemekler için iki ipucu: parlaklık (ince parlama şeritleri yeniden inşa ile açmayla silinir) ve mat-pürüzsüz yüzey (Sobel gradyanı, kendi konvolüsyonumuz; düğün çorbası gibi kıvamlı yemekler). |
| 6 | `src/yolo.py`, `tools/yolo_egit.py` | YOLO sınıflandırma (ONNX, onnxruntime), menüyle karşılaştırma |
| 6 | `src/features.py`, `src/classify.py` | HSV histogramı (18+8+8), riu2 LBP (P=8, R=1, ara değerlemeli), Lab ortalama/std; z-skor + Öklid k-NN (karşılaştırma) |
| — | `src/analiz.py` | Günlük analiz: servis sayısı, porsiyon, kg, güven aralığı |
| — | `src/menu.py` | Ad normalleştirme ("KRE.MANTAR" → "Kremalı Mantar"), rapidfuzz ile birleştirme, SQLite |
| — | `src/simulate.py` | Sentetik tepsi: doku yapıştırma, düzensiz silme, perspektif/ışık/gürültü, JSON doğru değerler |
| — | `src/evaluate.py` | Köşe hatası, IoU, doğruluk + karışıklık matrisi, kalan oran MAE, deneyler (YOLO ve k-NN) |
| — | `src/app.py` | Streamlit: tahmin, günlük analiz, gün simülasyonu, algoritma karşılaştırma |

**Kendi yazdığımız algoritmalar** (NumPy; YOLO dışındaki tüm adımlar): konvolüsyon, Gauss çekirdeği ve filtresi, gray-world, Otsu, aşınma/genleşme/açma/kapama, histogram, LBP, k-NN, NCC. Her biri `tests/test_karsilastirma.py` içinde OpenCV / scikit-learn / scikit-image karşılığıyla karşılaştırılır; arayüzdeki "Algoritma karşılaştırma" sekmesi aynı karşılaştırmayı gerçek tepsi görüntüsünde yüzde olarak gösterir.

Kalan oran: `kalan % = yemek pikselleri / tam porsiyon pikselleri × 100`. Tam porsiyon, bölme alanının `data/tepsi/tam_porsiyon.json`'daki oranıdır (dosya yoksa %85). Dolu tepsi fotoğrafları toplanınca `tools/tam_porsiyon.py` bu dosyayı ölçerek üretir.

## Veri

```
data/
  tepsi/          boş tepsi fotoğrafı, şablon (sablon.png), bölme geometrisi (bolmeler.json)
  ornekler/       gerçek artık fotoğrafları (+ elle işaretlenmiş köşeler)
  gercek/<tarih>/ yemekhanede çekilen artık tepsiler (fotoğraflar ve <foto>.koseler.json elle köşeler repodadır)
  gercek/etiketler.csv  her tepsi bölmesinin yemeği ve eğitim/test ayrımı
  dolu/           dolu tepsiler (tam porsiyon ölçümü)
  bos_tepsiler/   yemek konmamış tepsi fotoğrafları (boş bölme sınıfı için)
  menu/           aylık menü (aralik_2026.jpg kaynak, aralik_2026.csv elle aktarılmış)
  referans/<sinif>/        k-NN referans görselleri (%70)  — repoya konmaz
  referans/<sinif>/test/   test görselleri (%30)           — repoya konmaz
  kaynaklar.csv   her görselin kaynağı ve lisansı
  sentetik/       simulate.py çıktıları — repoya konmaz
  yolo_veri/      YOLO eğitim veri seti (yolo_egit.py kurar) — repoya konmaz
models/
  yemek_yolo_cls.onnx  eğitilmiş YOLO modeli (+ .json: sınıflar, doğrulama doğruluğu)
ciktilar/
  egitim_raporu/       son eğitimin süresi ve metrikleri (rapor.md, rapor.json, karışıklık matrisi)
  eski/                önceki eğitimlerin model, rapor ve grafikleri (v0, v1, ...; model dosyaları repoya konmaz)
harici_veri/           indirilen veri setleri ve kenara alınan kopyalar — repoya konmaz
```

Telifli görseller repoya konmaz; `data/kaynaklar.csv` listesi ve `tools/referans_hazirla.py` ile yeniden toplanır. Bir yemeğin referans görseli yoksa sistem **yalnızca test amaçlı** renkli gürültü dokusu kullanır ve bunu arayüzde ve değerlendirme raporunda uyarı olarak gösterir.

## Bilinen sınırlılıklar

- YOLO yalnızca referans görseli olan yemekleri tanır; modelin bilmediği yemeklerde sistem k-NN'e döner.
- Referans görselleri internetten, tabakta servis edilmiş yemeklerdir; tepsideki artıklar farklı görünür. Sentetik kırpımlar bu farkı azaltır ama kapatmaz, bu yüzden sentetik doğrulama sonucu gerçek tepsideki başarıyı olduğundan iyi gösterebilir.
- İnternet veri setlerinde etiket gürültüsü var (ör. zeytin sınıfında erik fotoğrafı). Kopyalar otomatik temizlendi, yanlış etiketler elle ayıklanmadı.
- Elle toplanan 17 yemeğin yalnızca 20-27 görseli var; eğitimde kopyalanarak dengelenseler de çeşitlilikleri düşük kalır.
- Günlük analizde her kişinin menüdeki her yemekten bir porsiyon aldığı varsayılır; kg değerleri gramajlar kadar doğrudur.
- Beyaz ve açık renkli yemekler (yoğurt, pilav, sütlaç) çelikten renkle ayrılamıyor. Bu yemekler için parlaklık ipucu ekli, ama segmentasyon diğer yemeklerden belirgin şekilde zayıf.
- Kalan oran piksel alanına dayanır; yemek yüksekliği (çorba derinliği) ölçülemez.
- Sistem tek bir tepsi modeline göre ayarlıdır. Sentetik tepsiler aynı şablondan üretildiği için tepsi tespiti sentetik veride gerçeğe göre daha kolaydır.
