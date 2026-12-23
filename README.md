# Tabldot Yemek İsrafı Analizi

Tabldot tepsisinin fotoğrafından her bölmedeki yemeği tanıyan, ne kadarının kaldığını tahmin eden ve günün israf özetini çıkaran bir MVP ("3000 kişiye verilen ıspanağın %27'si, yaklaşık 160 kg, çöpe gitti"). Görüntü İşleme dersi projesi.

Akış: tepsi çöpe dökülmeden hemen önce fotoğraflanır → tepsi bulunup düzeltilir → her bölmedeki yemek bölgesi ayrılır → **YOLO** yemeğin ne olduğunu söyler → tahmin **günün menüsüyle karşılaştırılır** → **doluluk modeli + alan oranı** yemeğin ne kadarının kaldığını ölçer → gün sonunda **hangi yemeğin ne kadar sevildiği** (yenen oran: sevildi / orta / sevilmedi) ve servis sayısıyla genellenmiş israf (porsiyon, kg) raporlanır. Yemek tanıma tabldot dışındaki fotoğraflarda da (tabak, kâse) çalışır.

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
| Yemek başına tam porsiyon alanı (etiketli dolu bölmelerden) | `python tools/tam_porsiyon.py` |
| Kalan miktar yöntemlerini test tepsilerinde karşılaştır | `python tools/kalan_degerlendir.py` |
| Günlük beğeni/israf raporu (data/gercek/<tarih> fotoğraflarından) | `python tools/gun_analizi.py [--tarih 2026-12-14]` |
| Sitedeki hazır görselleri yenile (altı adım, örnek yemekler) | `python tools/site_gorselleri.py` |
| Bütün modelleri ve denenen yöntemleri aynı testte yeniden ölç (v1-v8, k-NN, bölütleme adımları, SIFT, CLAHE, menü kısıtı) | `python tools/sunum_olcumleri.py hepsi` (rapor: `ciktilar/sunum_olcumleri.md`) |

### Arayüz (`streamlit run src/app.py`)

Dört sayfa: masaüstünde üstteki, telefonda ekranın altındaki menüden geçilir ve her birinin kendi adresi vardır. **Streamlit 1.55 ya da üstü gerekir** (1.55 ve 1.67 ile denendi). Daha eski sürümde site ne yapılacağını yazıp durur: `pip install -U streamlit`.

| Sayfa | Ne yapar |
|---|---|
| Tepsi (`/`) | Tepsi fotoğrafı yüklenir ya da galeriden örnek seçilir. Tepsi sahnesi analizi adım adım oynatır: fotoğraf, köşeler, perspektif düzeltme, çelikten renk farkı, yemek alanları, sonuç. Bölmeye dokununca modelin ilk üç tahmini ve menü kontrolü açılır. Aynı tepsinin birkaç fotoğrafı birlikte verilirse bölme başına medyan alınır. Sonuç günün raporuna eklenir. |
| Gün sonu (`/gun-sonu`) | Günün bütün tepsileri küçük tepsiler olarak yan yana, hangi yemek ne kadar sevildi (yenen oran), ne kadar çöpe gitti (kg). `data/gercek/<tarih>` klasörü için toplu analiz (daha önce eklenen fotoğrafı ikinci kez eklemez), CSV / Markdown indirme |
| Yemek tanıma (`/yemek`) | **Tabldot şart değil:** herhangi bir yemek fotoğrafında 108 yemekten hangisi olduğu ve en olası adaylar. Fotoğrafın ortası, tamamı ve aynası modele gösterilip olasılıklar ortalanır (`src/yolo.py` → `genel_tahmin`). |
| Yöntem (`/yontem`) | Ölçülen sonuçlar ve işlem hattının altı adımı; tanıma ve kalan miktar testleri, yemek kapsamı, kendi algoritmalarımız vs kütüphaneler, gün simülasyonu, tanıma ayarları (yöntem, menü kısıtı, k-NN) |

- **Sahnedeki her şey gerçek ara sonuçtur:** köşeler, homografi, uzaklık haritası ve maskeler `analiz_et` çıktısından gelir (`src/arayuz/sahne_verisi.py`). Tarayıcı aynı homografiyi yeniden hesaplayıp ara karelerini oynatır.
- **k-NN yalnızca gerekince hazırlanır.** Referans görsellerinin öznitelikleri açılışı uzatıyordu; menü kısıtı kapalıyken k-NN sonucu değiştirmez (56 tepsinin 56'sında aynı sonuç). Kıyas sütunu için: Yöntem → Ayarlar → "Tepsilerde k-NN tahminini de göster".
- **Tepsi olmayan fotoğrafta uyarır.** Şablona uyum 0,36'nın altındaysa "tabldot tepsisi seçilemedi" yazar. Ölçüm: 57 tepsinin hepsi 0,37 ve üstünde, tepsi olmayan 60 görselin 53'ü altında.
- **Görünüm** `src/arayuz/` altındadır: `stil.css` (bütün sayfa), `sahne.js` / `.css` / `.html` (tepsi sahnesi), `galeri.*`, `parcalar.py` (küçük tepsiler, çubuklar), `bilesenler.py` (Streamlit bağlantısı). Tema `.streamlit/config.toml`'da. Renklerin anlamı sabittir: yeşil bitmiş / sevildi, hardal az yenmiş / orta, domates hiç yenmemiş / sevilmedi; mavi yalnızca tıklanan şeyler. Yazı tipleri (Anybody, Barlow; SIL OFL) `src/static/` içinde olduğu için site internetsiz de aynı görünür.
- Yöntem ve Yemek tanıma sayfalarındaki hazır görseller kendi tepsilerimizden üretilir; model değişince `python tools/site_gorselleri.py` ile yenilenir.

### Hangi yemekte ne çalışıyor

| | Yemek sayısı | Not |
|---|---|---|
| Tanıma (YOLO) | 108 | Hepsi; gerçek tepsi kırpımıyla eğitilen 15 yemek |
| Doluluk seviyesi (hiç yenmemiş / az yenmiş / bitmiş) | 108'inde çalışır, **16'sında ölçüldü** | Model bölmenin görüntüsüne bakar, yemeğe özgü değildir; etiketli veri yalnızca tepsilerde gördüğümüz 16 yemekte var |
| Alanla inceltilmiş kalan yüzdesi | 7 | Tam porsiyon alanı ölçülen yemekler; diğerlerinde "az yenmiş" = %49 |
| Gün sonu raporu (beğeni, israf) | Menüdeki her yemek | |

Yemek başına tablo: sitede Yöntem sayfası, Yemek kapsamı sekmesi (`src/kapsam.py`). Yeni bir yemeğin dolu ve artık tepsileri çekilip `data/gercek/etiketler.csv`'ye eklendikçe doluluk modeli (`tools/doluluk_egit.py`) ve tam porsiyon alanları (`tools/tam_porsiyon.py`) o yemeği de kapsar.

### Telefondan erişim

- **Aynı Wi-Fi:** `streamlit run src/app.py --server.address 0.0.0.0` ve telefonda `http://<bilgisayar-ip>:8501`. "Fotoğraf seç" düğmesi telefonda kamerayı da açar.
- **Bilgisayar kamerası (`st.camera_input`):** tarayıcılar kamerayı yalnızca `localhost`'ta ve HTTPS'te açar. `ngrok http 8501` ile HTTPS adresi alın veya uygulamayı Streamlit Community Cloud'a yükleyin.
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
| v6 | %80,0 (44/55) | %78,2 | 42/44 |

Eski test tepsilerinde v6 yemekte v5 kadar (24/31), boşta daha iyi (12/14, v5 6/14). 14 Aralık test tepsilerinde yemek 7/24'ten 20/24'e, boş 15/30'dan 30/30'a çıktı. Bu ikinci sayı iyimserdir: test tepsileri eğitimdekilerden farklı tepsiler ama aynı gün, aynı menü ve aynı ışıkta çekildi. Kalan hatalar: bütün hamburger ekmeği (eğitimde yalnızca ekmek parçaları vardı), kremalı mantar çorbası → brokoli çorbası (ikisi de krem çorba), bir kahve fincanı (yemek sanılıyor), makarna ↔ erişte.

İnce ayarda erken durdurma ve "en iyi tur" seçimi yapılmaz, son tur ağırlıkları kullanılır: doğrulama seti gerçek tepsi içermez ve ince ayar boyunca doğruluğu yaklaşık sabit kalır (%69,5 → %69,2), yani "en iyi tur" gerçek tepsilerle ilgisiz küçük oynamalara göre seçilir. v4'te doğrulamaya göre en iyi tur 1. turdu. İki ağırlığı da test tepsilerinde ölçtük; bu karşılaştırma test tepsilerine bakılarak yapıldığı için iyimserdir. Yoğurdun beşi de bölmenin tamamı verilince doğru tanınıyor ama bölütme bulamadığı için kaçıyordu; bölmenin tamamını sınıflandırmak ise boş bölmelerde de yüksek güvenle yemek tahmin ettiriyordu (ör. boş bölmeye %97 pilav).

**Boş bölme sınıfı (`bos_bolme`).** Modele "boş" diyebileceği bir sınıf eklenir. Örnekleri `tools/gercek_aktar.py` çıkarır: eğitim tepsilerinde boş ya da yalnızca peçete, bardak, paket olan bölmeler ve boş tepsi fotoğraflarının bölmeleri (`data/tepsi/bos_tepsi.jpg`, `data/bos_tepsiler/*.jpg`). Uygulama (`src/yolo.py` `bolme_tahmini`) bu sınıfı bilen bir modelle şöyle karar verir: bölütme yemek bulduysa yemek kırpımı, bulamadıysa bölmenin tamamı sınıflandırılır; model "boş bölme" derse bölme boştur (bölütme bir parlama ya da peçete bulmuş olsa da). Yemek bölmenin tamamından tanındıysa miktarı ölçülemez ve öyle gösterilir. Sınıf sayısı değiştiği için ince ayar, önceki modelin son katmanını yeni sınıf listesine sınıf adıyla aktararak başlar (Ultralytics bu durumda son katmanı sıfırdan kurardı). `tools/gercek_karsilastir.py` boş test bölmelerini de ölçer (doğru cevap "boş"); boş sınıfı olmayan v4 bu 14 bölmenin 6'sına boş diyor (bölütmenin bir şey bulmadığı bölmeler).

**Menüyle karşılaştırma** (`src/yolo.py`). Varsayılan olarak menü tahmini değiştirmez, yalnızca uyarı verir: model bütün yemekler arasından seçer. Okulun menüsü yanlış olabilir (10 Aralık'ta menüde ıspanak yazıyordu, tepside taze fasulye vardı) ve bu yemekhane bölmeleri her gün aynı kullanmıyor (çorba bazen ana yemek bölmesinde). Gerçek test tepsilerinde menü kısıtı ve bölme ipucu 28 bölmenin 11'inde doğru cevabı imkânsız kıldı.

| Durum | Anlamı | Sonuç |
|---|---|---|
| Menüyle uyuşuyor | YOLO'nun tahmini günün menüsünde | YOLO tahmini kabul edilir |
| Menüde yok (uyarı) | YOLO menüde olmayan bir yemek gördü | YOLO tahmini kabul edilir; uyarı ve menüdeki en olası yemek gösterilir |

Arayüzdeki "Menü kısıtı" kutusu (son çare; varsayılan kapalı) açılırsa model yalnızca günün yemekleri arasından seçer: menüde olmayan bir yemek görürse menüdeki adaylardan en olasısı yazılır, model günün yemeklerinin hiçbirini tanımıyorsa k-NN kullanılır. "Bölme ipucu" yalnızca menü kısıtıyla birlikte çalışır ve adayları bölmenin kategorisiyle (çorba, ana/yan, ek) sınırlar.

**Yeni internet görselleri ve internet testi (22 Aralık).** İki paketten (`Yeni50.zip`, `Yemekler.zip`; aynı 108 yemek) 5.750 fotoğraf geldi. `tools/yeni_gorsel_aktar.py` bunları eldeki bütün görsellerle dHash ile karşılaştırdı: 82 kopya ve elle bakılan 11 hatalı görsel elendi. 4.811'i eğitime eklendi, 846'sı eğitime hiç girmeyen internet testine ayrıldı (`data/internet_test/`; aynı tarif sayfasından gelenler bölünmez). `tools/internet_testi.py` modelleri bu testte karşılaştırır (`ciktilar/internet_testi.md`). Doğrulama seti değişmedi. Görsellerin 3.015'inin açık lisansı doğrulanmadı: yalnızca ders projesinde eğitim için yerelde kullanılır, repoya konmaz; kaynakları `data/kaynaklar.csv`'dedir.

**v7 (v6'dan ince ayar, 20 tur, 22 Aralık).**

| Model | İnternet testi, ilk tahmin (846) | İnternet testi, ilk 5 | Tepsi testi, yemekli bölme (55) | Tepsi testi, boş bölme (44) |
|---|---|---|---|---|
| v6 | %69,0 | %88,3 | %80,0 | 42/44 |
| v7 | %79,3 | %96,6 | %80,0 | 44/44 |

En çok artanlar v6'nın neredeyse hiç tanımadığı yemekler: ezogelin (0/8 → 6/8), fırın tavuk (1/11 → 7/11), tavuk suyu çorbası (1/11 → 7/11), brokoli çorbası (0/11 → 6/11). Mercimek çorbası düştü (9/11 → 5/11): model artık benzer çorbaları da tahmin ettiği için çorbalar birbirine karışabiliyor. İnternet testi yeni eğitim görselleriyle aynı kaynaklardan geldiği için iyimserdir.

**Ekmek görselleri (22 Aralık, v8 için).** v7 eğitimde olmayan 44 yuvarlak ekmeğin yalnızca 12'sine "ekmek" diyordu. `Kerem_Ekmek_Corba.zip` paketinden 167 ekmek yakın planı eğitime (3'er kopya) eklendi, 44 ekmek ve 35 çorba `data/ekmek_testi/` altına ayrıldı (`tools/ekmek_aktar.py`, `tools/ekmek_testi.py`). Etiket kuralı da düzeltildi: içi dolu paketli ekmek artık "ekmek"tir (önce yabancı madde sayılıyordu ve model paketli ekmeğe "boş" demeyi öğrenmişti); boş ekmek ambalajı yine `yemek_degil`dir. Paketteki tam tepsi fotoğrafları kutu etiketi olmadığı, çorbalar da türü belirsiz olduğu için eğitime konmadı.

**v8 (uygulamadaki model; v7'den ince ayar, 12 tur, 22 Aralık).**

| Test | v7 | v8 |
|---|---|---|
| Ekmek testi, açık ekmek (25) | 11 | 24 |
| Ekmek testi, paketli ekmek (19) | 1 | 15 |
| Ekmeğe çorba denmesi (44 ekmek) | 4 | 0 |
| İnternet testi, ilk tahmin (846) | %79,3 | %79,0 |
| Tepsi testi, yemekli bölme (55) | %80,0 | %87,3 |
| Tepsi testi, boş bölmeye "boş" (44) | 44 | 38 |

Boş bölmelerdeki kaybın çoğu, boş ekmek ambalajına ve ayran kabına "ekmek" denmesidir; eğitimde boş ambalajın yalnızca 3 karesi var. Doluluk modeli de yeni etiketlerle yeniden eğitildi (dolu paket "hiç yenmemiş"): test %89,9 → %90,9 (90/99). Boş ambalajlı bir test bölmesi (14 Aralık, 004) hâlâ dolu ekmek sanılıyor.

## Doluluk: ne kadar yendi?

Her bölme için üç seviye verilir: **hiç yenmemiş**, **az yenmiş** (bir kısmı yenmiş, belirgin yemek kalmış), **bitmiş** (boş, yalnızca iz ya da peçete/bardak gibi yemek dışı nesne). Bunu `models/doluluk_cls.onnx` modeli bölmenin tamamına bakarak söyler (`src/doluluk.py`); arayüzde "Durum" sütunu, `src/servis.py` çıktısında `doluluk` alanıdır.

**Neden alan oranı yetmedi.** Eski yöntem kalan yüzdeyi bölütmenin bulduğu yemek alanından hesaplıyordu: yemek pikseli / (bölme alanı × 0,85). Çorba, pilav ve yoğurt çeliğe renkçe çok yakın olduğu için bölütme dolu bir bölmede bile alan bulamayabiliyor; ince bir iz ise tam kalınlıkta yemek gibi sayılıyor. Test bölmelerinde eski yöntem hiç yenmemiş 24 bölmenin 8'ine "bitmiş" dedi.

**Yöntem.** Etiketli gerçek tepsi bölmelerinin (beyaz dengesi yapılmış, düzeltilmiş tepsiden bölmenin tamamı) üç seviyeyle etiketlenmesi (`data/gercek/etiketler.csv`, `doluluk` sütunu) ve ImageNet'te önceden eğitilmiş yolo26s-cls'nin bu kırpımlarla ince ayarlanması (transfer öğrenme). Eğitim/test ayrımı yemek etiketleriyle aynıdır; boş tepsi fotoğraflarının bölmeleri eğitime "bitmiş" olarak eklenir. Veri az (160 eğitim bölmesi) olduğu için sabit 30 tur kullanılır, en iyi tur seçilmez. Ara denemeler (aynı test bölmelerinde): elle tasarlanmış doku/renk öznitelikleri + lojistik regresyon %77-78, ImageNet gömmeleri + lojistik regresyon (doğrusal yoklama) %83, ince ayar %90.

**Sonuç** (99 test bölmesi, eğitimde hiç kullanılmadı; `python tools/doluluk_egit.py --olc`, ayrıntı `ciktilar/doluluk_testi.md`):

| Yöntem | Doğru |
|---|---|
| Eski: bölütme alanı, eşik %10 / %60 | %72,7 (72/99) |
| Doluluk modeli | %89,9 (89/99) |
| Doluluk modeli, 22 Aralık (paketli ekmek etiketleri düzeltildi) | %90,9 (90/99) |

Hataların çoğu "az yenmiş" ile komşu seviyeler arasında (ör. dibinde çorba kalmış bölme). Etiketler tek kişinin gözüne dayanır ve sınırdaki bölmelerde tartışmalıdır; testler de eğitimle aynı günlerden. Yeniden eğitmek için: `python tools/doluluk_egit.py` (GPU'da birkaç dakika, CPU'da ~10 dakika).

### Kalan miktar: piyasada nasıl ölçülüyor, biz nasıl ölçüyoruz

**Piyasa.** Yemek atığı ölçen ticari sistemler (Winnow, Leanpath, Orbisk, KITRO) miktarı kameradan değil, çöp kutusunun altındaki **teraziden** alır; kamera yalnızca atılan yemeğin ne olduğunu tanır. Yani "köftenin ne kadarı kaldı" sorusunu görüntüden çözmeye çalışmazlar, tartarlar.

**Terazisiz araştırmalar.** Okul ve yemekhane çalışmalarında iki yol var:
- *Görsel tahmin* (quarter-waste, fotoğrafla tahmin): eğitimli bir gözlemci tabağa bakıp kalanı birkaç seviyeden birine koyar (hepsi kaldı / yarısı / hiç kalmadı ...). Tartıyla karşılaştırıldığında toplu sonuçlarda güvenilir bulunmuştur.
- *Alan oranı*: yemeğin fotoğraftaki alanı, aynı yemeğin **tam porsiyonunun** alanıyla oranlanır. Piccoli vd. (2026, üniversite yemekhanesi, tepsiler ±1 g tartılmış) kütleyi `alan × yemeğe özgü katsayı` ile tahmin eder; katsayı her yemek için birkaç dolu tepsiden öğrenilir. Hata tam tabağın ~%10'u; kemikli tavuk ve karışık makarna en zor yemekler. 2B fotoğraf yüksekliği (çorba derinliği) göremez.

**Bizim yöntem (iki aşamalı, `src/kalan.py`).**
1. *Seviye, her yemekte:* doluluk modeli bölmenin tamamına bakıp hiç yenmemiş / az yenmiş / bitmiş der. Bu, görsel tahmin yönteminin otomatik hâlidir ve renkten bağımsızdır: pilav, yoğurt, açık renkli çorba da ölçülür.
2. *Miktar:* bitmiş → %0, hiç yenmemiş → %100. Az yenmişte:
   - alanı ölçülebilen yemekte (fasulye, şnitzel, püre, mercimek, düğün çorbası...) `alan / o yemeğin tam porsiyon alanı`, %10-%90 aralığına kırpılarak (seviye zaten "ne dolu ne bitmiş" diyor);
   - alanı ölçülemeyen yemekte (pilav, yoğurt, brokoli çorbası: bölütme dolu bölmede bile alan bulamıyor) eğitim tepsilerindeki az yenmiş bölmelerin tipik kalanı: **%49** ("yarısı kaldı"; `tam_porsiyon.json` → `kismen_yuzde`).

Tam porsiyon alanları `tools/tam_porsiyon.py` ile etiketli dolu bölmelerden (yalnızca eğitim ayrımı) yemek başına medyan olarak ölçülür; dolu bölmedeki medyan alanı bölmenin %30'undan küçük çıkan yemek "ölçülemeyen" listesine girer. Yeni dolu tepsi fotoğrafı eklenip `etiketler.csv`'de `doluluk = dolu` diye etiketlendikçe liste kendiliğinden büyür.

**Çorba kenar kontrolü.** Tepeden çekilen 2B fotoğrafta 3 cm'lik çorba ile dibe yayılmış ince bir çorba tabakası aynı renkte görünür; doluluk modeli bazı "dibi görünen" çorbalara "hiç yenmemiş" diyordu. Bölme duvarları eğimli olduğu için çorba azaldıkça sıvı yüzeyi kenardan içeri çekilir ve çelik duvar şerit hâlinde görünür. Model bir çorbaya "hiç yenmemiş" derse (`src/kalan.py` → `corba_kenar_olcumu`): çorbanın rengi bölmenin ortasından, çeliğin rengi tepsi duvarlarından alınır, her piksel en yakın renge atanır (en yakın merkez sınıflandırıcı, Lab), en büyük çorba bölgesinin sınırının bölme kenarına uzaklığı (uzaklık dönüşümü, medyan) ölçülür. Yüzey kenardan 52 pikselden (düzeltilmiş 1200×800 tepside) fazla içerideyse bölme "az yenmiş" sayılır. Etiketli çorbalarda gerçekten dolu bölmelerde bu uzaklık 15-49 piksel, modelin yanlışlıkla "dolu" dediği bölmelerde 55-62 piksel çıktı; eşik ikisinin arasıdır. Dolu çorba örneği az olduğu için (17 bölme) eşik test tepsileri de görülerek seçildi; aşağıdaki tablonun son satırı bu yüzden iyimserdir, yeni fotoğraflarla doğrulanmalıdır.

**Aynı tepsi, farklı açılar.** 14 Aralık klasöründe tepsilerin çoğu 3 kez, farklı açılardan çekildi; bu, ölçümün ne kadar oynadığını gösteriyor. Doluluk seviyesi (hiç yenmemiş / az yenmiş / bitmiş) aynı tepsinin fotoğraflarında neredeyse hep aynı çıktı. Oynayan, az yenmiş bölmelerde alandan hesaplanan yüzde: patates püresinde aynı tepsi için %64 / %57 / %75, başka bir tepside %36 / %44 / %66 (fotoğraf başına ±10-15 puan). Sebepleri:
- *Perspektif:* homografi tepsinin düzlemini düzeltir, ama püre ve şnitzel gibi yüksek yemekler eğik bakınca yandan da görünür ve alanları büyük ölçülür.
- *Işık ve yansıma:* çelikteki parlamalar ve ıslak yemeğin yansıması fotoğraftan fotoğrafa değişir; bölme başına Otsu eşiği de onunla birlikte oynar.
- *Tepsi tespiti:* köşelerdeki birkaç piksellik hata bölme maskesini kaydırır.
- Etiketler de açıya bağlı: 23-25 numaralı fotoğraflar aynı tepsi, çorba bölmesi elle "bitmiş", "hiç yenmemiş" ve "az yenmiş" diye üç farklı etiket almış.

Önlemler: Tepsi sayfasında aynı tepsinin birden fazla fotoğrafı birlikte verilebilir; her bölmede fotoğrafların medyanı alınır ve tepsi güne tek kayıt olarak eklenir (`src/pipeline.py` → `tepsileri_birlestir`). Fotoğraf belirgin eğikse (bulunan dörtgenin karşılıklı kenar oranı > 1,35) arayüz uyarır. Gün sonu raporunda tepsi başına oynamalar ortalanır. Not: 14 Aralık klasörü toplu analize verildiğinde aynı tepsinin 3 fotoğrafı 3 tepsi sayılır (oranlar etkilenmez, tepsi sayısı şişer); gerçek kullanımda her tepsiden bir fotoğraf ya da birleştirilmiş kayıt olmalı.

**Yemek dışı nesneler.** Model kapalı kümeli bir sınıflandırıcı: "yemek değil" diye bir sınıfı yok, her girdiye bildiği 109 sınıftan birini söyler. Etiketli tepsilerdeki 31 yemek dışı bölmenin (bardak, peçete, paket) 28'ine zaten "boş bölme" dedi, 3'üne düşük güvenle yemek dedi (Türk kahvesi %57 ve %62, yoğurt %47). Yemekli bölmelerde güveni %65'in altındaki 6 tahminin hepsi yanlıştı, doğru tahminlerin hepsi %75'in üstündeydi; tepside "çay" ve "Türk kahvesi" tahminleri de hep bardaktı. Bu yüzden tepside bu iki sınıf ve güveni %65'in altındaki tahminler "yemek tanınamadı" sayılır ve gün raporuna girmez (`src/pipeline.py` → `yemek_disi_eleme`). Eşik aynı 55 tepsiye bakılarak seçildi. Yemek tanıma sayfasında fotoğraf reddedilir ("Yemek tanınamadı", aday listesi gösterilmez) eğer en olası yemek %40'ın altındaysa ya da %60'ın altındayken fotoğrafın ortası, tamamı ve aynası farklı yemekler söylüyorsa (görünümler arası tutarsızlık, dağılım dışı girdinin bilinen bir işareti). Bu eşikler yemek dışı test fotoğrafı olmadan seçildi; tahminidir. Kalıcı çözüm, modele "yemek değil" sınıfı ekleyip yeniden eğitmek: bardak, peçete, paket, çatal-kaşık, el ve masa görselleri ile genel yemek dışı fotoğraflar. Bu iş için hazır bir veri seti var: Food-5K (EPFL; 2500 yemek, 2500 yemek dışı fotoğraf).

**Yemek / yemek değil kapısı (Yemek tanıma sayfası).** Güven eşiği her şeyi engelleyemiyor: model futbolcu fotoğrafına %100 "meyve" diyebiliyor. Bu yüzden fotoğraf yemek modelinden önce hazır bir ikili sınıflandırıcıdan geçer: [mrdbourke/food-not-food-classifier-nextvit-v2](https://huggingface.co/mrdbourke/food-not-food-classifier-nextvit-v2) (Apache 2.0, NextViT Small, ~3,5 milyon görselle eğitilmiş). "Yemek değil" derse fotoğraf reddedilir. Model dosyası yoksa sayfa yalnızca güven eşiğiyle çalışır. Tepsi analizinde kullanılmaz. Kurulum (torch'u olan bir bilgisayarda, bir kez):

```
pip install torch timm onnx huggingface_hub safetensors pillow
python tools/kapi_onnx.py                 # models/kapi_yemek.onnx (~123 MB, git dışında) ve .json
python tools/kapi_onnx.py --kucult        # isteğe bağlı: 8 bit ağırlık, ~32 MB
```

Uygulama modeli onnxruntime ile çalıştırır (`src/kapi.py`); torch yalnızca bu çeviri için gerekir. Çiğ sebze ve meyveyi büyük ihtimalle "yiyecek" sayar.

Bölütmeye de **histerezis eşikleme** eklendi (Canny'deki gibi iki eşik): Otsu eşiğini geçen pikseller kesin yemek, yalnızca alt sınırı geçen pikseller ancak kesin yemeğe bitişikse yemek sayılır. Salçalı yemeklerde Otsu eşiği kırmızı sosa göre yüksek kaldığı için sosun içindeki koyu yeşil fasulye "çelik" sayılıyordu (10 Aralık tepsisinde taze fasulye %59 → %99).

**Sonuç** (99 test bölmesi; tam porsiyon alanları ve doluluk modeli eğitim ayrımından öğrenildi; `python tools/kalan_degerlendir.py`, ayrıntı `ciktilar/kalan_testi.md`). Yüzde veren yöntemler seviyeye <%15 bitmiş, ≥%85 hiç yenmemiş diye çevrildi:

| Yöntem | Doğruluk | Makro F1 | Hiç yenmemişte hata (gerçek %100) | Bitmişte hata (gerçek %0) |
|---|---|---|---|---|
| Alan (eski: Otsu, sabit %85 payda) | %62,6 | 0,44 | 64,9 puan | 3,9 puan |
| Alan (histerezis + yemek başına tam porsiyon) | %63,6 | 0,56 | 58,9 puan | 5,9 puan |
| Doluluk modeli + alan | %90,9 | 0,88 | 2,5 puan | 4,6 puan |
| **+ çorba kenar kontrolü (uygulama)** | **%92,9** | **0,91** | **2,5 puan** | **3,7 puan** |

Alan tek başına dolu bölmelerin çoğunu kaçırıyor (açık renkli yemekler); iki aşamalı yöntemde dolu bölmedeki hata ~60 puandan 2,5 puana iniyor. Sınıf başına kesinlik/duyarlılık/F1 ve karışıklık matrisleri `ciktilar/kalan_testi.md` ve `ciktilar/kalan_testi.png` içinde. Tartı olmadığı için az yenmiş bölmelerde yüzdenin doğruluğu ölçülemedi, yalnızca seviye doğruluğu ölçüldü.

## Günlük analiz

Her tepsi bir kişi sayılır: o gün analiz edilen tepsi sayısı servis sayısıdır. Test için servis sayısı arayüzde elle girilebilir (ör. 3000); bu durumda fotoğraflanan tepsiler örneklem kabul edilir ve sonuçlar %95 güven aralığıyla genellenir (`src/analiz.py`).

- Tepside bulunamayan yemek tamamen yenmiş (%0) sayılır.
- **Beğeni:** yenen oran = 100 − ortalama kalan. Yenen ≥ %90 **sevildi**, %70-90 **orta**, < %70 **sevilmedi**. Eşikler Brezilya okul yemeği programının (PNAE) artık yöntemiyle kabul testinden alındı: bir yemeğin kabul edilmesi için tabaklarda en az %90'ının yenmesi gerekir; %70 programın eski asgari eşiğidir (FNDE, *Manual para aplicação dos testes de aceitabilidade no PNAE*, 2017). Ayrıca her yemek için "hiç dokunulmamış tepsi %" (kalan ≥ %90) gösterilir.
- **Menü yanlışsa:** menü yanlış ya da eksik olabiliyor (10 Aralık: menüde ıspanak, tepsilerde zeytinyağlı fasulye; 14 Aralık: şnitzelin yanında patates püresi). Menüdeki bir yemek hiçbir tepside görülmediyse ve menüde olmayan, aynı türden (çorba / çorba değil) bir yemek tepsilerin en az %20'sinde tanındıysa analizde menüdekinin yerine o sayılır: "Zeytinyağlı Fasulye (menüde: Ispanak)". Diğer menü dışı yemekler tepsilerin en az %10'unda görüldüyse ayrıca listelenir; kaç kişiye verildikleri bilinmediğinden yalnızca görüldükleri tepsilerden ortalama alınır ve kg toplamına katılmazlar. Tek tük tanımalar (çoğu bardak, paket gibi nesnelerde modelin yanılması) sıralamaya girmez, not olarak gösterilir.
- Çöpe giden porsiyon = servis sayısı × ortalama kalan oran; kg = porsiyon × gramaj.
- Porsiyon gramajları `data/menu/gramajlar.json` dosyasındadır. Şu anki değerler **varsayılandır**; yemekhaneden alınıp güncellenmelidir.
- **Toplu analiz:** Günlük analiz sekmesinde `data/gercek/<tarih>` klasöründeki bütün fotoğraflar tek düğmeyle analiz edilip kaydedilir. Komut satırı karşılığı `python tools/gun_analizi.py` (rapor: `ciktilar/gun_analizi.md`, grafik: `ciktilar/gun_analizi.png`).

Elimizdeki 4 günün sonucu (`ciktilar/gun_analizi.md`; tepsi sayısı az, yalnızca örnek): 14 Aralık'ta (25 tepsi) şnitzelin %88'i, pilavın %76'sı, brokoli çorbasının %70'i yendi: üçü de "orta"; çorbaya tepsilerin %16'sında neredeyse hiç dokunulmamış, israfın en büyük kalemi o. 10 Aralık'ta menüde ıspanak yazmasına rağmen 11 tepsinin hepsinde zeytinyağlı fasulye tanındı; fasulyenin yalnızca %39'u yendi.

## Görüntü işleme hattı

```
fotoğraf ─► 1 yeniden boyutlandırma
         ─► 2 tepsi tespiti + perspektif düzeltme ──► 1200×800 üstten görünüm
         ─► 3 ön işleme: Gauss, gray-world beyaz dengesi, CLAHE
         ─► 4 bölmeler: şablon maskeleri (bolmeler.json)
         ─► 5 segmentasyon: Lab'da çelikten uzaklık, Otsu + histerezis, açma/kapama, bağlı bileşen
         ─► 6 tanıma: YOLO (yemek kırpımı) ─► günün menüsüyle karşılaştırma
                      k-NN (HSV histogramı, LBP, Lab) karşılaştırma için
         ─► 7 kalan: doluluk seviyesi (bölmenin tamamı) + alan / yemeğin tam porsiyon alanı
         ─► SQLite ─► günlük analiz (yenen oran → beğeni; servis sayısı × kalan oran → porsiyon, kg)
```

| Adım | Dosya | Yöntem |
|---|---|---|
| 1-3 | `src/preprocess.py` | Ayrılabilir Gauss filtresi (kendi konvolüsyonumuz), gray-world (tepsi duvarlarına göre), CLAHE (OpenCV, L kanalı) |
| 2 | `src/tray_detect.py` | Aday dörtgenler: Canny + kontur + `approxPolyDP`, kenar şeridinden arka plan renk modeli (k-means; tohum sabit, aynı fotoğraf her seferinde aynı sonucu verir), şablon eşleştirme (NCC). Tepsi kadrajı dolduruyorsa fotoğrafın kendisi de aday olur; tepsi için fazla uzun dörtgenler (kenar oranı > 2,1, ör. yalnızca üst sıra bölmeler) elenir. Adaylar şablonla yöne duyarlı kenar benzerliğiyle 4 dönmede ve 4 aynalı yönde puanlanır (kaşık bölmesi sağda olan aynalı tepsi modelleri için); aynalı yön ancak düz yönden 0,05 daha benzerse seçilir. Kaba-ince yerel aramayla ince ayarlanır. |
| 2 | `src/tray_template.py` | Homografi, 4 yön arasından seçim, köşe ince ayarı, bölme maskeleri |
| 5 | `src/segment.py` | Çelik rengi aynı fotoğraftaki tepsi duvarlarından öğrenilir (medyan/MAD). Bölme başına Otsu (kendi) ve histerezis (güçlü: Otsu, zayıf: alt sınır; scikit-image ile karşılaştırılır), duvarlardan alt sınır (en çok 6 birim: duvara dökülen yemek ya da ambalaj eşiği yükseltmesin), açma/kapama (kendi), bağlı bileşen. Beyaz yemekler için iki ipucu: parlaklık (ince parlama şeritleri yeniden inşa ile açmayla silinir) ve mat-pürüzsüz yüzey (Sobel gradyanı, kendi konvolüsyonumuz; düğün çorbası gibi kıvamlı yemekler). |
| 6 | `src/yolo.py`, `tools/yolo_egit.py` | YOLO sınıflandırma (ONNX, onnxruntime), menüyle karşılaştırma |
| 6 | `src/features.py`, `src/classify.py` | HSV histogramı (18+8+8), riu2 LBP (P=8, R=1, ara değerlemeli), Lab ortalama/std; z-skor + Öklid k-NN (karşılaştırma) |
| 7 | `src/kalan.py`, `src/doluluk.py` | Kalan miktar: doluluk seviyesi + yemek başına tam porsiyon alanı |
| — | `src/analiz.py` | Günlük analiz: beğeni (yenen oran), servis sayısı, porsiyon, kg, güven aralığı |
| — | `src/menu.py` | Ad normalleştirme ("KRE.MANTAR" → "Kremalı Mantar"), rapidfuzz ile birleştirme, SQLite |
| — | `src/simulate.py` | Sentetik tepsi: doku yapıştırma, düzensiz silme, perspektif/ışık/gürültü, JSON doğru değerler |
| — | `src/evaluate.py` | Köşe hatası, IoU, doğruluk + karışıklık matrisi, kalan oran MAE, deneyler (YOLO ve k-NN) |
| — | `src/app.py` | Streamlit sayfaları: tepsi, gün sonu, yemek tanıma (tabldot dışı), yöntem |
| — | `src/arayuz/` | Sitenin görünümü: tepsi sahnesi (JavaScript, analiz çıktısını oynatır), galeri, küçük tepsiler, stil |
| — | `src/kapsam.py` | Yemek başına kapsam: tanıma, doluluk etiketi, tam porsiyon alanı |

**Kendi yazdığımız algoritmalar** (NumPy; YOLO dışındaki tüm adımlar): konvolüsyon, Gauss çekirdeği ve filtresi, gray-world, Otsu, aşınma/genleşme/açma/kapama, histogram, LBP, k-NN, NCC. Her biri `tests/test_karsilastirma.py` içinde OpenCV / scikit-learn / scikit-image karşılığıyla karşılaştırılır; arayüzdeki "Algoritma karşılaştırma" sekmesi aynı karşılaştırmayı gerçek tepsi görüntüsünde yüzde olarak gösterir.

Kalan oran: bkz. "Kalan miktar" bölümü. Doluluk modeli yoksa eski formül kullanılır: `kalan % = yemek pikselleri / tam porsiyon pikselleri × 100`; tam porsiyon, bölme alanının `data/tepsi/tam_porsiyon.json`'daki yemek (yoksa bölme) oranıdır, dosya yoksa %85.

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
- Kalan miktar 2B görüntüden ölçülür; yemek yüksekliği (çorba derinliği) doğrudan görülemez, çorbada yalnızca eğimli duvarların görünürlüğünden dolaylı olarak çıkarılır. Az yenmiş bölmelerde yüzde, alanı ölçülemeyen yemeklerde tipik değerdir (%49); tartı olmadan bu yüzdenin doğruluğu ölçülemedi. Ticari sistemler bu yüzden terazi kullanır.
- Beğeni, yemeğin ne kadarının yendiğinden çıkarılır; porsiyonun büyüklüğü, öğrencinin tok gelmesi gibi etkenler ayrılamaz.
- Sistem tek bir tepsi modeline göre ayarlıdır. Sentetik tepsiler aynı şablondan üretildiği için tepsi tespiti sentetik veride gerçeğe göre daha kolaydır.
