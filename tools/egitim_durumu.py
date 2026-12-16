"""Süren (ya da biten) YOLO eğitiminin durumunu gösterir: kaçıncı tur, doğruluk, kalan süre.

Eğitim egitimi_baslat.bat ile başlatılınca çıktı ciktilar/egitim_log.txt dosyasına gider ve
ekranda görünmez. Bu araç İKİNCİ bir pencerede çalıştırılır; eğitime karışmaz, yalnızca okur:
    runs/yolo/yemek/results.csv   tamamlanan turlar (doğruluk, süre)
    runs/yolo/yemek/args.yaml     toplam tur sayısı ve erken durma sabrı
    ciktilar/egitim_log.txt       içinde bulunulan turun ilerlemesi (varsa)

Kullanım (proje klasöründe):
    .venv\\Scripts\\python tools\\egitim_durumu.py          # bir kez göster
    .venv\\Scripts\\python tools\\egitim_durumu.py --izle   # 30 sn'de bir yenile (Ctrl+C ile çık)
"""
import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
CALISMA = KOK / "runs" / "yolo" / "yemek"
LOG = KOK / "ciktilar" / "egitim_log.txt"
MODEL_BILGI = KOK / "models" / "yemek_yolo_cls.json"
RAPOR = KOK / "ciktilar" / "egitim_raporu" / "rapor.md"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TUR_SATIRI = re.compile(r"^\s*(\d+)/(\d+)\s.*?(\d+)%.*?\s(\d+)/(\d+)\s")


def yuzde(x):
    return f"%{100 * x:.1f}".replace(".", ",")


def sure_yazi(sn):
    dk = int(round(sn / 60))
    return f"{dk // 60} sa {dk % 60} dk" if dk >= 60 else f"{dk} dk"


def ayarlar():
    ayar = {}
    yol = CALISMA / "args.yaml"
    if yol.exists():
        for satir in yol.read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = satir.partition(":")
            ayar[k.strip()] = v.strip()
    return int(ayar.get("epochs", 0) or 0), int(ayar.get("patience", 0) or 0)


def turlar():
    yol = CALISMA / "results.csv"
    if not yol.exists():
        return []
    with open(yol, encoding="utf-8", errors="replace", newline="") as f:
        satirlar = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in satirlar if r.get("epoch")]


def log_ilerlemesi():
    """Günlüğün sonundan içinde bulunulan turun ilerlemesi: (tur, toplam, yüzde, adım, adım_sayısı, son satır)."""
    if not LOG.exists():
        return None, ""
    with open(LOG, "rb") as f:
        f.seek(max(0, LOG.stat().st_size - 6000))
        son = ANSI.sub("", f.read().decode("utf-8", errors="replace"))
    parcalar = [p.strip() for p in re.split(r"[\r\n]+", son) if p.strip()]
    for p in reversed(parcalar):
        m = TUR_SATIRI.match(p)
        if m:
            return tuple(int(x) for x in m.groups()), parcalar[-1]
    return None, parcalar[-1] if parcalar else ""


def durum_yazisi():
    simdi = datetime.now()
    toplam, sabir = ayarlar()
    satirlar = turlar()
    yazi = [f"Eğitim durumu ({simdi:%H:%M:%S})"]
    if not satirlar:
        _, son_satir = log_ilerlemesi()
        yazi.append("  Henüz tamamlanan tur yok (veri seti kuruluyor ya da eğitim başlamadı).")
        if son_satir:
            yazi.append(f"  Günlükteki son satır: {son_satir[:100]}")
        return "\n".join(yazi)

    son = satirlar[-1]
    son_tur = int(float(son["epoch"]))
    dogruluk = [float(r.get("metrics/accuracy_top1") or 0) for r in satirlar]
    en_iyi_i = max(range(len(dogruluk)), key=dogruluk.__getitem__)
    en_iyi_tur = int(float(satirlar[en_iyi_i]["epoch"]))
    # Tur süresi: süre sütunu birikimlidir; yarıda kalıp sürdürülen eğitimde sıfırlanır (negatif farkı atla)
    zaman = [float(r.get("time") or 0) for r in satirlar]
    farklar = [b - a for a, b in zip(zaman, zaman[1:]) if b > a][-5:]
    tur_sn = sum(farklar) / len(farklar) if farklar else (zaman[-1] if zaman else 0)
    son_degisim = datetime.fromtimestamp((CALISMA / "results.csv").stat().st_mtime)

    bitti = (MODEL_BILGI.exists() and RAPOR.exists() and toplam
             and MODEL_BILGI.stat().st_mtime > (CALISMA / "results.csv").stat().st_mtime)
    ilerleme, son_satir = log_ilerlemesi()
    log_taze = LOG.exists() and simdi - datetime.fromtimestamp(LOG.stat().st_mtime) < timedelta(minutes=10)

    if bitti:
        yazi.append(f"  EĞİTİM BİTTİ: {son_tur} tur. Rapor: ciktilar\\egitim_raporu\\rapor.md")
    elif ilerleme and log_taze and ilerleme[0] == son_tur + 1:
        tur, tur_toplam, yuz, adim, adim_say = ilerleme
        yazi.append(f"  Tur {tur}/{tur_toplam} sürüyor: %{yuz} ({adim}/{adim_say} adım)")
    elif log_taze and "top1_acc" in son_satir:
        yazi.append(f"  Tur {son_tur + 1}/{toplam}: eğitim kısmı bitti, doğrulama yapılıyor")
    else:
        yazi.append(f"  Tur {min(son_tur + 1, toplam)}/{toplam} (içinde bulunulan turun ilerlemesi günlükte yok)")

    yazi.append(f"  Son tamamlanan tur: {son_tur} ({son_degisim:%H:%M}) | doğruluk {yuzde(dogruluk[-1])}"
                f" | ilk 5 tahminde {yuzde(float(son.get('metrics/accuracy_top5') or 0))}")
    yazi.append(f"  En iyi: {yuzde(dogruluk[en_iyi_i])} ({en_iyi_tur}. tur)")
    if not bitti and toplam:
        oran = ilerleme[2] / 100 if ilerleme and log_taze and ilerleme[0] == son_tur + 1 else 0
        kalan_sn = max(0.0, (toplam - son_tur - oran) * tur_sn)
        yazi.append(f"  Tur başına ~{tur_sn / 60:.1f} dk |".replace(".", ",") + f" kalan {toplam - son_tur} tur ~{sure_yazi(kalan_sn)}"
                    f" | tahmini bitiş ~{simdi + timedelta(seconds=kalan_sn + 300):%H:%M} (rapor dahil)")
        if sabir and en_iyi_tur + sabir < toplam:
            yazi.append(f"  Erken durma: doğruluk {sabir} tur iyileşmezse durur (en iyi {en_iyi_tur}. tur;"
                        f" böyle giderse en geç {en_iyi_tur + sabir}. turda)")
        if simdi - son_degisim > timedelta(seconds=max(2.5 * tur_sn, 600)) and not log_taze:
            yazi.append("  UYARI: bir süredir yeni tur yok; eğitim durmuş olabilir. Bilgisayar kapandıysa:"
                        " egitimi_baslat.bat --devam")
    return "\n".join(yazi)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--izle", action="store_true", help="30 sn'de bir yenile (Ctrl+C ile çık)")
    p.add_argument("--aralik", type=int, default=30, help="yenileme aralığı, sn")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not a.izle:
        print(durum_yazisi())
        return
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(durum_yazisi())
            print(f"\n({a.aralik} sn'de bir yenilenir; çıkmak için Ctrl+C. Eğitim penceresini KAPATMAYIN.)")
            time.sleep(a.aralik)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
