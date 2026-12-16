"""YOLO sınıflandırma modelini yemek referans görselleriyle eğitir ve ONNX'e aktarır.

Veri seti (data/yolo_veri/, repoya girmez) iki kaynaktan kurulur:
  1. data/referans/<sinif>/*.jpg  — referans görseller (test/ alt klasörü KULLANILMAZ;
     o görseller yalnızca son değerlendirme içindir).
  2. Sentetik bölme kırpımları — aynı referans görsellerin ORTASINDAKİ yemek bölgesi
     (tabak/masa kenarları hariç, src.simulate.yemek_bolgesi) boş tepsi şablonundaki
     bir bölmeye düzensiz bir artık şeklinde yerleştirilir ve çalışma anındaki gibi
     kırpılır (src.yolo.yemek_kirpimi). Böylece model, tepside göreceği "çelik zemin
     üstünde yemek kalıntısı" görüntülerini de görür.
  3. Yemekhaneden kendi çektiğimiz tepsilerin kırpımları (data/referans/<sinif>/gercek_*.jpg,
     tools/gercek_aktar.py çıkarır). Bunlar az olduğu için eğitime --gercek-tekrar (varsayılan
     15) kopya konur ve DOĞRULAMAYA HİÇ KONMAZ: gerçek tepsi başarısı, eğitimde hiç
     kullanılmayan test tepsilerinde ölçülür (tools/gercek_karsilastir.py). İnternet
     görsellerinin eğitim/doğrulama ayrımı da bu yüzden onlardan etkilenmez.
Her sınıfın (internet) görsellerinin %85'i eğitim, %15'i doğrulama (val) için ayrılır.
Az görseli olan sınıflar dengelenir: eğitimdeki referans görsel sayısı --en-az-egitim
(varsayılan 60) değerinin altındaysa görseller tekrar kopyalanır (oversampling). Model
her turda görselleri rastgele değiştirdiği (veri artırma) için kopyalar birebir aynı
görülmez; böylece az görselli yemekler eğitimde ezilmez. Doğrulama setine kopya konmaz.

Başlangıç modeli varsayılan olarak yolo26s-cls.pt'dir (ImageNet'te önceden eğitilmiş,
transfer öğrenme). Ultralytics ilk kullanımda ağırlıkları kendisi indirir.

Kurulum (yalnızca eğitim yapacak bilgisayarda; PyTorch indirir):
    pip install -r requirements-yolo.txt

Kullanım:
    python tools/yolo_egit.py                       # tüm sınıflar, 40 tur
    python tools/yolo_egit.py --tarih 2026-12-10    # yalnızca o günün yemekleri
    python tools/yolo_egit.py --tur 60 --sentetik 60
    python tools/yolo_egit.py --model yolo11n-cls.pt   # küçük model (ilk denemedeki)
    python tools/yolo_egit.py --devam              # yarım kalan eğitimi kaldığı turdan sürdür
    python tools/yolo_egit.py --ince-ayar --mevcut-veri --tur 20   # gerçek kırpımlarla ince ayar

İnce ayar (--ince-ayar): son eğitimin en iyi ağırlıklarından (ciktilar/eski/v<N>_.../egitim/
weights/best.pt) başlanır; öğrenme hızı düşük tutulur (SGD, lr0 0.001; sıfırdan eğitimin
onda biri), böylece önceki eğitimde öğrenilenler bozulmadan yeni görsellere uyum sağlanır.
--mevcut-veri ile veri seti yeniden kurulmaz: önceki eğitimin data/yolo_veri klasörü aynen
kullanılır (doğrulama seti aynı kalır, sonuçlar doğrudan karşılaştırılabilir), yalnızca gerçek
kırpımlar eğitime eklenir.

Yarım kalan eğitim (bilgisayar kapandı, pencere kapandı vb.): --devam ile son tamamlanan
turdan sürdürülür (runs/yolo/yemek/weights/last.pt). Veri seti yeniden KURULMAZ, yarım kalan
eğitimin data/yolo_veri klasörü aynen kullanılır; model, tur sayısı ve sentetik sayısı da
yarım kalan eğitimden okunur. Ağırlıklar, optimizer ve öğrenme hızı planı kaldığı yerden devam eder.

Donanım sınırları (dizüstü bilgisayarı aşırı ısıtmamak için, varsayılanlar korumacıdır):
    --yuk 70          işlemci/ekran kartı zamanın en fazla ~%70'inde çalışır; kalan sürede
                      her eğitim adımından sonra beklenir (ortalama ısı ve fan sesi düşer)
    --mola 10         her tur (epoch) sonunda 10 sn tam dinlenme
    --gpu-bellek 0.6  ekran kartı belleğinin en fazla %60'ı kullanılır
    --cpu-cekirdek N  işlemci çekirdeği sınırı (varsayılan: çekirdeklerin yarısı)
    --batch 16 --isci 2   küçük yığın ve az veri yükleyici = daha az bellek ve işlemci yükü
    --cihaz otomatik|cpu|0   0 = ilk NVIDIA ekran kartı; otomatik varsa onu seçer
Örnek (daha sakin):  python tools/yolo_egit.py --yuk 50 --mola 30
Örnek (sınırsız):    python tools/yolo_egit.py --yuk 100 --mola 0 --gpu-bellek 1 --batch 32

Çıktı: models/yemek_yolo_cls.onnx ve models/yemek_yolo_cls.json (sınıflar, görüntü
boyutu, doğrulama doğruluğu). Uygulama ve değerlendirme bu dosyayı otomatik kullanır.
Eğitim bitince süre ve metrik raporu da yazılır: ciktilar/egitim_raporu/rapor.md
(doğruluk, kesinlik, duyarlılık, F1, karışıklık matrisi; bkz. tools/egitim_raporu.py).
Eğitim BAŞLARKEN bir önceki eğitimin bütün çıktıları (model, rapor, Ultralytics grafikleri,
ağırlıklar, son doğrulama) ciktilar/eski/v<N>_<tarih>_<model>/ altına kopyalanır; hiçbiri
silinmez, denemeler sunumda karşılaştırılabilir (bkz. ciktilar/eski/BENIOKU.md).
"""
import argparse
import csv
import json
import shutil
import sys
import time
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import menu as menu_mod  # noqa: E402
from src.simulate import (REFERANS_KLASORU, artik_maskesi, porsiyon_maskesi, yemek_bolgesi,  # noqa: E402
                          referans_gorselleri)
from src.tray_template import KOK, bolme_maskeleri, bolmeleri_yukle, sablonu_yukle  # noqa: E402
from src.yolo import BOS_SINIF, MODEL_YOLU, yemek_kirpimi  # noqa: E402

VERI = KOK / "data" / "yolo_veri"
CALISMA = KOK / "runs" / "yolo" / "yemek"            # Ultralytics eğitim çıktıları (her eğitimde üzerine yazılır)
RAPOR = KOK / "ciktilar" / "egitim_raporu"           # son eğitimin süre ve metrik raporu
ESKI = KOK / "ciktilar" / "eski"                     # önceki eğitimler (silinmez)
GERCEK_ON_EK = "gercek_"                             # kendi çekimimiz: tools/gercek_aktar.py


def siniflari_bul(tarih=None, en_az=8):
    """Eğitilecek sınıflar: referans klasöründe en az `en_az` görseli olanlar
    (tarih verilirse yalnızca o günün tepsideki yemekleri)."""
    if tarih:
        db = menu_mod.baglan()
        adaylar = [m["sinif"] for m in menu_mod.gunun_menusu(db, tarih) if m["kategori"] != "icecek"]
    else:
        adaylar = sorted(p.name for p in REFERANS_KLASORU.iterdir()
                         if p.is_dir() and p.name != BOS_SINIF) if REFERANS_KLASORU.exists() else []
    sayilar = {s: len(referans_gorselleri(s)) for s in adaylar}
    secilen = [s for s, n in sayilar.items() if n >= en_az]
    return secilen, sayilar


def sentetik_kirpim(doku_yolu, sablon, bolmeler, rng):
    """Referans dokusunu rastgele bir bölmeye artık olarak yerleştirip kırpar."""
    ad = list(bolmeler)[rng.integers(len(bolmeler))]
    bolme = bolmeler[ad]
    porsiyon = porsiyon_maskesi(bolme, rng.uniform(0.6, 0.9), rng)
    artik = artik_maskesi(porsiyon, rng.uniform(0.1, 0.9), rng)
    if (artik > 0).sum() < 500:
        return None
    x, y, w, h = cv2.boundingRect(bolme)
    g = cv2.imread(str(doku_yolu))
    if g is None:
        return None
    g = yemek_bolgesi(g, rng)   # tabak/masa kenarı değil, yalnızca ortadaki yemek
    olcek = max(h / g.shape[0], w / g.shape[1]) * rng.uniform(1.0, 1.5)
    g = cv2.resize(g, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_LINEAR)
    y0, x0 = rng.integers(0, g.shape[0] - h + 1), rng.integers(0, g.shape[1] - w + 1)
    tam = np.zeros_like(sablon, dtype=np.float32)
    tam[y:y + h, x:x + w] = g[y0:y0 + h, x0:x0 + w]
    alfa = cv2.GaussianBlur(artik, (0, 0), 1.5).astype(np.float32)[:, :, None] / 255
    duz = sablon.astype(np.float32) * (1 - alfa) + tam * alfa
    # Işık ve renk sıcaklığı farkı
    duz *= rng.uniform(0.8, 1.15)
    duz[:, :, 0] *= rng.uniform(0.92, 1.08)
    duz[:, :, 2] *= rng.uniform(0.92, 1.08)
    duz = np.clip(duz, 0, 255).astype(np.uint8)
    return yemek_kirpimi(duz, artik)


def gercek_kopyalarini_ekle(siniflar, tekrar):
    """Gerçek tepsi kırpımlarını (data/referans/<sinif>/gercek_*.jpg) yalnızca eğitime, `tekrar`
    kopya olarak yazar; doğrulamaya hiç konmaz. Önceki kopyalar silinip yeniden yazılır.
    Dönüş: {sinif: benzersiz gerçek görsel sayısı}"""
    sayilar = {}
    for sinif in siniflar:
        hedef = VERI / "train" / sinif
        if not hedef.exists():
            continue
        for eski in hedef.glob(f"ref_{GERCEK_ON_EK}*"):
            eski.unlink()
        for yol in sorted((REFERANS_KLASORU / sinif).glob(f"{GERCEK_ON_EK}*.jpg")):
            g = cv2.imdecode(np.fromfile(str(yol), np.uint8), cv2.IMREAD_COLOR)
            if g is None:
                continue
            if max(g.shape[:2]) > 640:
                o = 640 / max(g.shape[:2])
                g = cv2.resize(g, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
            for k in range(tekrar):
                cv2.imwrite(str(hedef / f"ref_{yol.stem}_k{k:02d}.jpg"), g)
            sayilar[sinif] = sayilar.get(sinif, 0) + 1
    return sayilar


def bos_bolme_hazirla(rng, val_adet=24):
    """Boş bölme sınıfının (src.yolo.BOS_SINIF) eğitim ve doğrulama klasörlerini kurar.

    Eğitim örnekleri data/referans/bos_bolme/gercek_*.jpg dosyalarıdır (tools/gercek_aktar.py: eğitim
    tepsilerindeki boş ve yemek dışı nesneli bölmeler, boş tepsi fotoğrafları); bunları
    gercek_kopyalarini_ekle eğitime çoğaltarak koyar. Ultralytics sınıf sırasını klasör adlarından
    çıkardığı için her sınıfın doğrulamada da klasörü olmalı: doğrulamaya boş tepsi fotoğraflarının
    bölmelerinden kırpma, ışık ve ayna oynamalarıyla türetilmiş görüntüler konur. Bunlar eğitimdekilerle
    aynı fotoğraflardan geldiği için bu sınıfın doğrulama doğruluğu iyimserdir; gerçek ölçüm
    tools/gercek_karsilastir.py'deki boş test bölmeleridir.
    Dönüş: eğitimdeki benzersiz boş bölme görseli sayısı (0 ise sınıf eklenmez).
    """
    kaynak = sorted((REFERANS_KLASORU / BOS_SINIF).glob(f"{GERCEK_ON_EK}*.jpg"))
    for ayrim in ("train", "val"):
        hedef = VERI / ayrim / BOS_SINIF
        if hedef.exists():
            shutil.rmtree(hedef)
    if not kaynak:
        return 0
    (VERI / "train" / BOS_SINIF).mkdir(parents=True)
    val = VERI / "val" / BOS_SINIF
    val.mkdir(parents=True)
    tepsi = [y for y in kaynak if "bos_tepsi" in y.name] or kaynak
    for i in range(val_adet):
        g = cv2.imdecode(np.fromfile(str(tepsi[i % len(tepsi)]), np.uint8), cv2.IMREAD_COLOR)
        h, w = g.shape[:2]
        o = rng.uniform(0.8, 1.0)
        y0, x0 = int(rng.uniform(0, 1 - o) * h), int(rng.uniform(0, 1 - o) * w)
        g = g[y0:y0 + int(o * h), x0:x0 + int(o * w)]
        g = np.clip(g.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            g = g[:, ::-1]
        cv2.imwrite(str(val / f"sen_bos_{i:03d}.jpg"), g)
    return len(kaynak)


def siniflandiriciyi_uyarla(agirlik, siniflar, hedef):
    """İnce ayarda sınıf listesi değiştiyse (ör. boş bölme sınıfı eklendi) önceki modelin son
    katmanını yeni listeye SINIF ADIYLA aktarır ve yeni bir başlangıç ağırlığı yazar.

    Ultralytics sınıf sayısı farklı bir modeli eğitirken son katmanı rastgele yeniden kurar;
    düşük öğrenme hızıyla yapılan ince ayarda bu, öğrenilmiş 108 yemeği bir anda unutmak demek.
    Burada eski satırlar (ağırlık ve sapma) kopyalanır; yeni sınıfın satırı küçük rastgele
    değerlerle ve en düşük eski sapmayla başlar (başta nadiren seçilir, eğitimde öğrenilir).
    Dönüş: kullanılacak ağırlık dosyası (değişiklik yoksa verilen dosya).
    """
    import torch

    kayit = torch.load(str(agirlik), map_location="cpu", weights_only=False)
    model = kayit["model"]
    eski = [model.names[i] for i in range(len(model.names))]
    if eski == list(siniflar):
        return agirlik
    bas = model.model[-1].linear
    yeni = torch.nn.Linear(bas.in_features, len(siniflar)).to(bas.weight.dtype)
    with torch.no_grad():
        yeni.weight.normal_(0.0, 0.01)
        yeni.bias.fill_(float(bas.bias.min()))
        for i, s in enumerate(siniflar):
            if s in eski:
                j = eski.index(s)
                yeni.weight[i] = bas.weight[j]
                yeni.bias[i] = bas.bias[j]
    model.model[-1].linear = yeni
    model.names = dict(enumerate(siniflar))
    model.yaml["nc"] = len(siniflar)
    kayit["model"] = model
    for k in ("ema", "optimizer", "updates"):
        kayit[k] = None
    Path(hedef).parent.mkdir(parents=True, exist_ok=True)
    torch.save(kayit, str(hedef))
    eklenen = [s for s in siniflar if s not in eski]
    cikan = [s for s in eski if s not in siniflar]
    print(f"Son katman yeni sınıf listesine aktarıldı ({len(eski)} -> {len(siniflar)} sınıf; "
          f"eklenen: {', '.join(eklenen) or '-'}; çıkan: {', '.join(cikan) or '-'})")
    return Path(hedef)


def veri_setini_kur(siniflar, sentetik, rng, val_orani=0.15, en_az_egitim=60, gercek_tekrar=15):
    if VERI.exists():
        shutil.rmtree(VERI)
    sablon = sablonu_yukle(renkli=True)
    bolmeler = bolme_maskeleri(bolmeleri_yukle(), sadece_analiz=True)
    ozet = {}
    for sinif in siniflar:
        # gerçek kırpımlar ayrıma girmez (aşağıda yalnızca eğitime eklenir): böylece internet
        # görsellerinin eğitim/doğrulama ayrımı onlar eklendi diye değişmez
        yollar = [y for y in referans_gorselleri(sinif) if not y.name.startswith(GERCEK_ON_EK)]
        sira = rng.permutation(len(yollar))
        n_val = max(1, round(val_orani * len(yollar)))
        bolum = {"val": [yollar[i] for i in sira[:n_val]], "train": [yollar[i] for i in sira[n_val:]]}
        ozet[sinif] = {"train": 0, "val": 0, "tekrar": 0}
        for ayrim, liste in bolum.items():
            hedef = VERI / ayrim / sinif
            hedef.mkdir(parents=True, exist_ok=True)
            yazilan = []
            for yol in liste:                                   # 1) referans görseller
                g = cv2.imread(str(yol))
                if g is None:
                    continue
                if max(g.shape[:2]) > 640:
                    o = 640 / max(g.shape[:2])
                    g = cv2.resize(g, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(hedef / f"ref_{yol.stem}.jpg"), g)
                yazilan.append(hedef / f"ref_{yol.stem}.jpg")
                ozet[sinif][ayrim] += 1
            if ayrim == "train" and yazilan and len(yazilan) < en_az_egitim:   # 1b) dengeleme
                for i in range(en_az_egitim - len(yazilan)):
                    kaynak = yazilan[i % len(yazilan)]
                    shutil.copy(kaynak, kaynak.with_name(f"{kaynak.stem}_tekrar{i // len(yazilan) + 1}.jpg"))
                    ozet[sinif]["train"] += 1
                    ozet[sinif]["tekrar"] += 1
            adet = sentetik if ayrim == "train" else max(1, round(sentetik * val_orani))
            for i in range(adet):                               # 2) sentetik bölme kırpımları
                k = sentetik_kirpim(liste[rng.integers(len(liste))], sablon, bolmeler, rng)
                if k is not None:
                    cv2.imwrite(str(hedef / f"sen_{i:03d}.jpg"), k)
                    ozet[sinif][ayrim] += 1
    if bos_bolme_hazirla(rng):
        siniflar = list(siniflar) + [BOS_SINIF]
    gercek_kopyalarini_ekle(siniflar, gercek_tekrar)
    return veri_ozeti_oku()


def cihaz():
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def kaynaklari_sinirla(a):
    """İşlemci çekirdeği ve ekran kartı belleği sınırlarını uygular; seçilen cihazı döndürür."""
    import torch

    cekirdek = a.cpu_cekirdek or max(1, (os.cpu_count() or 2) // 2)
    torch.set_num_threads(cekirdek)
    secilen = cihaz() if a.cihaz == "otomatik" else (0 if a.cihaz == "0" else a.cihaz)

    if secilen == 0:
        torch.cuda.set_per_process_memory_fraction(a.gpu_bellek, 0)
        print(f"Ekran kartı: {torch.cuda.get_device_name(0)} | bellek sınırı %{100 * a.gpu_bellek:.0f}")
    else:
        print(f"Cihaz: {secilen}")
        if shutil.which("nvidia-smi") and not torch.cuda.is_available():
            print("UYARI: Bilgisayarda NVIDIA ekran kartı var ama kurulu PyTorch yalnızca işlemci "
                  "sürümü; eğitim işlemcide çalışacak. Ekran kartı için PyTorch'un CUDA sürümünü kurun.")
    print(f"İşlemci çekirdeği: {cekirdek}/{os.cpu_count()} | yük sınırı %{a.yuk} | "
          f"tur arası mola {a.mola} sn | batch {a.batch} | veri yükleyici {a.isci}")
    return secilen


def yuk_sinirlayici_ekle(model, yuk, mola, gpu):
    """Eğitime ısıyı düşüren beklemeler ekler (Ultralytics geri çağırma fonksiyonları).

    Her eğitim adımının (batch) süresi ölçülür ve ardından, cihazın zamanın yalnızca
    yuk% kadarında çalışacağı kadar beklenir. Örneğin yuk=70 ise 0,7 sn çalışan bir
    adımdan sonra 0,3 sn beklenir. Ayrıca her tur sonunda `mola` saniye dinlenilir.
    """
    import torch

    oran = max(0.05, min(1.0, yuk / 100))
    durum = {"basla": None, "bekleme": 0.0}   # bekleme: ısı sınırı için toplam uyku (sn)

    def adim_basi(trainer):
        durum["basla"] = time.perf_counter()

    def adim_sonu(trainer):
        if durum["basla"] is None or oran >= 1.0:
            return
        if gpu:
            torch.cuda.synchronize()  # ekran kartı işini bitirsin, süre doğru ölçülsün
        gecen = time.perf_counter() - durum["basla"]
        bekle = gecen * (1 / oran - 1)
        time.sleep(bekle)
        durum["bekleme"] += bekle

    def tur_sonu(trainer):
        if mola > 0:
            time.sleep(mola)
            durum["bekleme"] += mola

    model.add_callback("on_train_batch_start", adim_basi)
    model.add_callback("on_train_batch_end", adim_sonu)
    model.add_callback("on_train_epoch_end", tur_sonu)
    return durum


def onceki_egitimi_sakla():
    """Bir önceki eğitimin çıktılarını ciktilar/eski/v<N>_<tarih>_<model>/ altına kopyalar.

    Eğitim BAŞLARKEN çağrılır: runs/yolo/yemek eğitim sırasında, rapor ve model eğitim
    sonunda değişir. Kopyalananlar:
        model/   models/yemek_yolo_cls.onnx + .json
        rapor/   ciktilar/egitim_raporu/ (rapor.md: süre ve metrikler)
        egitim/  runs/yolo/yemek/ (grafikler, results.csv, ağırlıklar, dogrulama/)
    Aynı eğitim zaten saklandıysa (ör. yarıda kesilen bir eğitimden sonra) tekrar kopyalanmaz.
    """
    bilgi_yolu = MODEL_YOLU.with_suffix(".json")
    if not MODEL_YOLU.exists() or not bilgi_yolu.exists():
        return
    try:
        b = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
    except ValueError:
        return
    tarih = str(b.get("egitim_tarihi", "tarihsiz")).replace(":", "").replace("T", "_")
    kimlik = f"{tarih}_{Path(b.get('baslangic_modeli', 'model')).stem}"
    ESKI.mkdir(parents=True, exist_ok=True)
    mevcut = [d.name for d in ESKI.iterdir() if d.is_dir()]
    if any(ad.endswith(kimlik) for ad in mevcut):
        return
    numaralar = [int(m.group(1)) for ad in mevcut if (m := re.match(r"v(\d+)_", ad))]
    hedef = ESKI / f"v{max(numaralar, default=0) + 1}_{kimlik}"
    (hedef / "model").mkdir(parents=True)
    shutil.copy2(MODEL_YOLU, hedef / "model" / MODEL_YOLU.name)
    shutil.copy2(bilgi_yolu, hedef / "model" / bilgi_yolu.name)
    if RAPOR.exists():
        shutil.copytree(RAPOR, hedef / "rapor")
    if CALISMA.exists():
        shutil.copytree(CALISMA, hedef / "egitim")
    print(f"Önceki eğitim saklandı: {hedef.relative_to(KOK)}")


def son_saklanan_egitim():
    """ciktilar/eski/ altında en iyi ağırlıkları olan en yeni eğitim klasörü (v numarası en büyük)."""
    adaylar = [d for d in ESKI.glob("v*_*") if (d / "egitim" / "weights" / "best.pt").exists()
               and d.name[1:].split("_")[0].isdigit()]
    return max(adaylar, key=lambda d: int(d.name[1:].split("_")[0]), default=None)


def surdurulebilir_mi(yol):
    """last.pt yarım kalmış bir eğitimin kaydı mı? Biten eğitimde Ultralytics kaydı sadeleştirir
    (tur -1, optimizer yok); böyle bir kayıtla resume=True verilirse Ultralytics durmaz, varsayılan
    ayarlarla (başka veri seti, 100 tur) YENİ bir eğitim başlatır. Bunu önlemek için kontrol edilir."""
    import torch
    kayit = torch.load(str(yol), map_location="cpu", weights_only=False)
    if not isinstance(kayit, dict):
        return False
    tur = kayit.get("epoch")                         # 0 = ilk tur bitti (0'dan sayılır)
    return tur is not None and tur >= 0 and kayit.get("optimizer") is not None


def agirlik_secimi(a):
    """Eğitimden sonra kullanılacak ağırlık dosyası.

    Normal eğitimde doğrulamada en iyi tur (best.pt; Ultralytics (top-1 + top-5) / 2'ye göre seçer).
    İnce ayarda son tur (last.pt): doğrulama seti internet görselleri ve onlardan üretilen
    sentetik kırpımlardır, gerçek tepsi içermez; ince ayarın amacı ise gerçek tepsilerdir.
    Doğrulama doğruluğu ince ayar boyunca yaklaşık sabit kalır (eski bilgi unutulmuyor), bu
    yüzden "en iyi" tur gerçek tepsilerle ilgisi olmayan küçük oynamalara göre seçilmiş olur.
    """
    return "last.pt" if getattr(a, "ince_ayar", False) else "best.pt"


def egitim_egrileri_oku(calisma):
    """results.csv satırları (sütun adlarındaki boşluklar atılır)."""
    yol = Path(calisma) / "results.csv"
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8", newline="") as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def sonuclari_yaz(a, calisma, secilen, ozet, tarih=None):
    """Eğitimden sonraki adımlar: son doğrulama, ONNX, model bilgisi (models/*.json) ve rapor."""
    from ultralytics import YOLO

    calisma = Path(calisma)
    agirlik_adi = agirlik_secimi(a)
    egitilmis = YOLO(str(calisma / "weights" / agirlik_adi))
    # Son doğrulama eğitim klasörünün içine yazılır (runs/yolo/yemek/dogrulama); böylece
    # sonraki eğitim başlarken diğer çıktılarla birlikte ciktilar/eski/ altına saklanır.
    metrik = egitilmis.val(data=str(VERI), imgsz=a.boyut, split="val", verbose=False,
                           project=str(calisma), name="dogrulama", exist_ok=True)
    onnx = Path(egitilmis.export(format="onnx", imgsz=a.boyut))

    MODEL_YOLU.parent.mkdir(exist_ok=True)
    shutil.copy(onnx, MODEL_YOLU)
    egriler = egitim_egrileri_oku(calisma)
    if agirlik_adi == "last.pt" or not egriler:
        agirlik_turu = len(egriler) or None
    else:
        agirlik_turu = int(float(max(egriler, key=lambda r: float(r.get("metrics/accuracy_top1") or 0)
                                     + float(r.get("metrics/accuracy_top5") or 0))["epoch"]))
    adlar = egitilmis.names
    bilgi = {
        "siniflar": [adlar[i] for i in sorted(adlar)],
        "imgsz": a.boyut,
        "baslangic_modeli": a.baslangic or a.model,
        "egitim_tarihi": (tarih or datetime.now()).isoformat(timespec="minutes"),
        "tur": a.tur,
        "tamamlanan_tur": len(egriler) or None,
        "agirlik": agirlik_adi,
        "agirlik_turu": agirlik_turu,
        "dogrulama_top1": round(float(metrik.top1), 4),
        "veri": ozet,
    }
    MODEL_YOLU.with_suffix(".json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAğırlık: {agirlik_adi} ({agirlik_turu}. tur)")
    print(f"Doğrulama doğruluğu (top-1): %{100 * bilgi['dogrulama_top1']:.1f}")
    print(f"Model: {MODEL_YOLU.relative_to(KOK)} (+ .json)")

    # Süre ve metrik raporu (hata verse bile eğitilmiş model korunur)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from egitim_raporu import rapor_olustur
        rapor_olustur(cihaz=secilen, agirlik=agirlik_adi)
    except Exception as hata:  # noqa: BLE001
        print(f"Rapor oluşturulamadı ({hata}). Sonra elle: python tools/egitim_raporu.py")


def mevcut_sentetik_sayisi():
    sayilar = [sum(1 for f in d.iterdir() if f.name.startswith("sen_"))
               for d in (VERI / "train").iterdir() if d.is_dir()]
    return max(sayilar, default=0)


def veri_ozeti_oku():
    """Var olan data/yolo_veri'den sınıf başına eğitim/doğrulama sayıları (--devam için)."""
    ozet = {}
    for ayrim in ("train", "val"):
        for d in sorted(p for p in (VERI / ayrim).iterdir() if p.is_dir()):
            o = ozet.setdefault(d.name, {"train": 0, "val": 0, "tekrar": 0, "gercek": 0})
            for f in d.iterdir():
                o[ayrim] += 1
                o["tekrar"] += ayrim == "train" and "_tekrar" in f.name
                o["gercek"] += ayrim == "train" and f.name.startswith(f"ref_{GERCEK_ON_EK}") and f.stem.endswith("_k00")
    return ozet


EGITIM_AYARLARI = ("model", "tur", "batch", "boyut", "sentetik", "en_az_egitim", "tohum", "tarih",
                   "baslangic", "gercek_tekrar", "ince_ayar", "mevcut_veri", "lr0")


def ayarlari_kaydet(a):
    """Eğitimi tanımlayan ayarları runs/yolo/yemek/egitim_ayarlari.json'a yazar.

    Ultralytics devam ederken args.yaml'daki model adını last.pt yapar; eğitim ikinci kez
    yarıda kalırsa asıl ayarlar bu dosyadan okunur.
    """
    CALISMA.mkdir(parents=True, exist_ok=True)
    (CALISMA / "egitim_ayarlari.json").write_text(
        json.dumps({k: getattr(a, k, None) for k in EGITIM_AYARLARI}, ensure_ascii=False, indent=2), encoding="utf-8")


def devam_ayarlarini_oku(a):
    """Yarım kalan eğitimin ayarlarını (model, tur, yığın, boyut, sentetik sayısı...) a'ya yazar."""
    kayit = CALISMA / "egitim_ayarlari.json"
    if kayit.exists():
        for k, v in json.loads(kayit.read_text(encoding="utf-8")).items():
            setattr(a, k, v)
        return
    # Kayıt yoksa (bu dosyadan önceki sürümle başlatılmış eğitim) args.yaml ve veri setinden çıkar
    ayar = {}
    for satir in (CALISMA / "args.yaml").read_text(encoding="utf-8").splitlines():
        anahtar, _, deger = satir.partition(":")
        ayar[anahtar.strip()] = deger.strip()
    a.model = Path(ayar.get("model", a.model)).name
    a.tur = int(ayar.get("epochs", a.tur))
    a.batch = int(ayar.get("batch", a.batch))
    a.boyut = int(ayar.get("imgsz", a.boyut))
    # sentetik kırpımlar "sen_" ile başlar; eğitim tarafındaki sınıf başına sayısı = --sentetik
    # (doğrulamaya ayrıca bunun %15'i kadar konur)
    sayilar = [sum(1 for f in d.iterdir() if f.name.startswith("sen_"))
               for d in (VERI / "train").iterdir() if d.is_dir()]
    a.sentetik = max(sayilar, default=a.sentetik)
    ayarlari_kaydet(a)                               # sonraki bir kesintide de aynı ayarlar kullanılsın


def egitim_bilgisi_yaz(calisma, a, secilen, ozet, baslangic, duvar_sn, bekleme_sn):
    """Eğitimin süresini, cihazını ve ayarlarını calisma/egitim_bilgisi.json'a yazar."""
    import torch
    import ultralytics

    bilgi = {
        "baslangic": baslangic.isoformat(timespec="seconds"),
        "bitis": datetime.now().isoformat(timespec="seconds"),
        "duvar_saati_sn": round(duvar_sn, 1),
        "bekleme_sn": round(bekleme_sn, 1),
        "net_hesaplama_sn": round(duvar_sn - bekleme_sn, 1),
        "cihaz": "cuda:0" if secilen == 0 else str(secilen),
        "gpu": torch.cuda.get_device_name(0) if secilen == 0 else None,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "ayarlar": vars(a),
        "veri_ozeti": ozet,
    }
    if a.devam:
        bilgi["not"] = ("Eğitim yarıda kaldı ve --devam ile sürdürüldü; duvar saati ve bekleme "
                        "yalnızca sürdürülen kısmı kapsar (toplam eğitim süresi results.csv'den).")
    (calisma / "egitim_bilgisi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Eğitim süresi: {duvar_sn / 60:.1f} dk (ısı sınırı beklemesi {bekleme_sn / 60:.1f} dk dahil)")


def main():
    p = argparse.ArgumentParser(description="YOLO yemek sınıflandırma eğitimi")
    p.add_argument("--tarih", default=None, help="yalnızca bu günün yemekleri (YYYY-AA-GG)")
    p.add_argument("--model", default="yolo26s-cls.pt", help="başlangıç ağırlıkları (ultralytics)")
    p.add_argument("--tur", type=int, default=40, help="epoch sayısı")
    p.add_argument("--boyut", type=int, default=224)
    p.add_argument("--sentetik", type=int, default=40, help="sınıf başına sentetik bölme kırpımı")
    p.add_argument("--en-az", type=int, default=8, help="sınıf başına gereken en az referans görsel")
    p.add_argument("--en-az-egitim", type=int, default=60,
                   help="eğitimde sınıf başına en az referans görsel; azsa tekrar kopyalanır (0: kapalı)")
    p.add_argument("--tohum", type=int, default=0)
    # Donanım sınırları (bkz. dosya başındaki açıklama)
    p.add_argument("--cihaz", default="otomatik", help="otomatik | cpu | 0 (ilk NVIDIA ekran kartı)")
    p.add_argument("--yuk", type=int, default=70, help="cihazın çalışma oranı üst sınırı, %% (varsayılan 70)")
    p.add_argument("--mola", type=float, default=10, help="her tur sonunda bekleme, sn (varsayılan 10)")
    p.add_argument("--gpu-bellek", type=float, default=0.6, help="ekran kartı belleği üst sınırı, 0-1 (varsayılan 0.6)")
    p.add_argument("--cpu-cekirdek", type=int, default=None, help="işlemci çekirdeği sınırı (varsayılan yarısı)")
    p.add_argument("--batch", type=int, default=16, help="yığın boyutu (varsayılan 16)")
    p.add_argument("--isci", type=int, default=2, help="veri yükleyici işlem sayısı (varsayılan 2)")
    p.add_argument("--devam", action="store_true",
                   help="yarım kalan eğitimi runs/yolo/yemek/weights/last.pt'den sürdür (veri seti yeniden kurulmaz)")
    p.add_argument("--ince-ayar", action="store_true",
                   help="son eğitimin en iyi ağırlıklarından düşük öğrenme hızıyla başla (ciktilar/eski/v<N>_...)")
    p.add_argument("--mevcut-veri", action="store_true",
                   help="data/yolo_veri'yi yeniden kurma (aynı doğrulama seti); yalnızca gerçek kırpımları ekle")
    p.add_argument("--gercek-tekrar", type=int, default=15,
                   help="her gerçek tepsi kırpımının eğitimdeki kopya sayısı (varsayılan 15)")
    p.add_argument("--lr0", type=float, default=None,
                   help="başlangıç öğrenme hızı (verilirse optimizer SGD; --ince-ayar'da varsayılan 0.001)")
    p.add_argument("--sonuclari-yenile", action="store_true",
                   help="eğitmeden, son eğitimin sonuç adımlarını yeniden yap (doğrulama, ONNX, model bilgisi, "
                        "rapor); ince ayar eğitimlerinde son tur ağırlıklarıyla")
    a = p.parse_args()
    a.baslangic = None

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics kurulu değil: pip install -r requirements-yolo.txt")
    if a.sonuclari_yenile:                           # eğitim yok, arşivleme yok
        if not (CALISMA / "weights").exists() or not (VERI / "train").exists():
            sys.exit("Son eğitim bulunamadı: runs/yolo/yemek/weights veya data/yolo_veri yok.")
        devam_ayarlarini_oku(a)
        agirlik = CALISMA / "weights" / agirlik_secimi(a)
        if not agirlik.exists():
            sys.exit(f"Ağırlık dosyası yok: {agirlik.relative_to(KOK)}")
        print(f"Son eğitimin sonuçları yenileniyor: {agirlik.relative_to(KOK)} ({a.baslangic or Path(a.model).name})")
        sonuclari_yaz(a, CALISMA, kaynaklari_sinirla(a), veri_ozeti_oku(),
                      tarih=datetime.fromtimestamp(agirlik.stat().st_mtime))
        return
    if a.devam:                                      # sürdürülemiyorsa hiçbir şeye dokunmadan çık
        son_agirlik = CALISMA / "weights" / "last.pt"
        if not son_agirlik.exists() or not (VERI / "train").exists():
            sys.exit("Sürdürülecek eğitim yok: runs/yolo/yemek/weights/last.pt veya data/yolo_veri bulunamadı.")
        if not surdurulebilir_mi(son_agirlik):
            sys.exit("Sürdürülecek yarım eğitim yok: son eğitim tamamlanmış ya da yeni eğitim ilk turu "
                     "bitmeden kesilmiş. Baştan başlatmak için aynı komutu --devam olmadan çalıştırın.")
    onceki_egitimi_sakla()                           # runs/ ve rapor üzerine yazılmadan önce
    if a.ince_ayar and not a.devam:
        onceki = son_saklanan_egitim()
        if onceki is None:
            sys.exit("İnce ayar için önceki eğitim bulunamadı (ciktilar/eski/v<N>_.../egitim/weights/best.pt).")
        # Önceki modelin kullandığı ağırlıktan başlanır (ince ayarsa son tur; bkz. agirlik_secimi)
        onceki_bilgi = onceki / "model" / MODEL_YOLU.with_suffix(".json").name
        agirlik = "best.pt"
        if onceki_bilgi.exists():
            agirlik = json.loads(onceki_bilgi.read_text(encoding="utf-8")).get("agirlik") or "best.pt"
        if not (onceki / "egitim" / "weights" / agirlik).exists():
            agirlik = "best.pt"
        a.model = str(onceki / "egitim" / "weights" / agirlik)
        a.baslangic = f"{onceki.name.split('_')[0]}-ince-ayar"
        if a.lr0 is None:
            a.lr0 = 0.001
        print(f"İnce ayar: {Path(a.model).relative_to(KOK)} ağırlıklarından başlanıyor (lr0 {a.lr0})")

    if a.devam:
        devam_ayarlarini_oku(a)
        ozet = veri_ozeti_oku()
        print(f"Yarım kalan eğitim sürdürülüyor: {son_agirlik.relative_to(KOK)} "
              f"({a.baslangic or Path(a.model).name}, {a.tur} tur, sınıf başına {a.sentetik} sentetik; veri seti yeniden kurulmaz)")
    elif a.mevcut_veri:
        if not (VERI / "train").exists():
            sys.exit("data/yolo_veri yok: önce --mevcut-veri olmadan bir eğitim çalıştırın.")
        a.sentetik = mevcut_sentetik_sayisi()
        bos = bos_bolme_hazirla(np.random.default_rng(a.tohum))
        print(f"Boş bölme sınıfı: {bos} boş bölme görseli" if bos else
              "Boş bölme görseli yok (data/referans/bos_bolme): sınıf eklenmedi; önce tools/gercek_aktar.py")
        siniflar = sorted(d.name for d in (VERI / "train").iterdir() if d.is_dir())
        gercek = gercek_kopyalarini_ekle(siniflar, a.gercek_tekrar)
        ozet = veri_ozeti_oku()
        print(f"Mevcut veri seti kullanılıyor ({len(siniflar)} sınıf, doğrulama seti değişmez); "
              f"{sum(gercek.values())} gerçek tepsi kırpımı eğitime {a.gercek_tekrar}'er kopya eklendi:")
        for s, n in sorted(gercek.items()):
            print(f"  {s:<22} {n}")
    else:
        siniflar, sayilar = siniflari_bul(a.tarih, a.en_az)
        eksik = sorted(s for s, n in sayilar.items() if n < a.en_az)
        if eksik:
            print("Yeterli referans görseli olmayan sınıflar (atlandı):",
                  ", ".join(f"{s} ({sayilar[s]})" for s in eksik))
        if len(siniflar) < 2:
            sys.exit("En az 2 sınıf için referans görsel gerekiyor (data/referans/<sinif>/).")

        rng = np.random.default_rng(a.tohum)
        print(f"Veri seti kuruluyor: {len(siniflar)} sınıf -> {VERI}")
        ozet = veri_setini_kur(siniflar, a.sentetik, rng, en_az_egitim=a.en_az_egitim,
                               gercek_tekrar=a.gercek_tekrar)
        for s, o in ozet.items():
            tekrar = f"  (dengeleme kopyası {o['tekrar']})" if o.get("tekrar") else ""
            gercek = f"  (gerçek tepsi {o['gercek']} x {a.gercek_tekrar})" if o.get("gercek") else ""
            print(f"  {s:<22} eğitim {o['train']:>4}  doğrulama {o['val']:>4}{tekrar}{gercek}")

    if a.ince_ayar and not a.devam:
        veri_siniflari = sorted(d.name for d in (VERI / "train").iterdir() if d.is_dir())
        a.model = str(siniflandiriciyi_uyarla(a.model, veri_siniflari, KOK / "runs" / "yolo" / "baslangic_uyarlanmis.pt"))
    if not a.devam:
        ayarlari_kaydet(a)
    secilen = kaynaklari_sinirla(a)
    model = YOLO(str(CALISMA / "weights" / "last.pt") if a.devam else a.model)
    sinirlayici = yuk_sinirlayici_ekle(model, a.yuk, a.mola, gpu=(secilen == 0))
    baslangic, t0 = datetime.now(), time.perf_counter()
    if a.devam:   # ağırlıklar, optimizer, öğrenme hızı planı ve tur numarası last.pt'den gelir
        model.train(resume=True, device=secilen)
    else:
        # optimizer=auto lr0'ı yok sayar; elle öğrenme hızı için optimizer açıkça seçilir
        ek = {"optimizer": "SGD", "lr0": a.lr0, "warmup_epochs": 1} if a.lr0 else {}
        # İnce ayarda erken durdurma yok: doğrulama seti gerçek tepsi içermez (bkz. agirlik_secimi).
        sabir = a.tur if a.ince_ayar else 15
        model.train(data=str(VERI), epochs=a.tur, imgsz=a.boyut, batch=a.batch, workers=a.isci,
                    device=secilen, seed=a.tohum, project=str(KOK / "runs" / "yolo"), name="yemek",
                    exist_ok=True, patience=sabir, verbose=False, **ek)
    egitim_bilgisi_yaz(Path(model.trainer.save_dir), a, secilen, ozet, baslangic,
                       time.perf_counter() - t0, sinirlayici["bekleme"])
    sonuclari_yaz(a, Path(model.trainer.save_dir), secilen, ozet)


if __name__ == "__main__":
    main()
