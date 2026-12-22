"""Sayfalarda st.html ile gösterilen HTML/SVG parçaları (görünümleri stil.css'te). Streamlit gerektirmez, test edilir."""
from base64 import b64encode
from datetime import date
from html import escape

from src.analiz import iyelik

GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
SEVIYE_ADI = {"dolu": "hiç yenmemiş", "kismen": "az yenmiş", "bitmis": "bitmiş"}
MINI_BOLMELER = ["corba", "tatli_yogurt", "ana_yemek_1", "ana_yemek_2"]
BEGENI_SINIFI = {"Sevildi": "bitmis", "Orta": "kismen", "Sevilmedi": "dolu"}



def svg_resmi(svg, sinif):
    """SVG'yi <img> olarak verir: st.html satır içi <svg> etiketlerini siler."""
    veri = b64encode(svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1).encode()).decode()
    return f'<img class="{sinif}" src="data:image/svg+xml;base64,{veri}" alt="">'


# Tabldot tepsisinin beş bölmesi (data/tepsi/bolmeler.json ile aynı oranlar)
LOGO = svg_resmi("""<svg viewBox="0 0 120 80"><rect width="120" height="80" rx="15" fill="#2149c4"/><g fill="#fff">
<rect x="8" y="8" width="13" height="64" rx="6"/><rect x="26" y="8" width="51" height="24" rx="7"/>
<rect x="82" y="8" width="30" height="24" rx="7"/><rect x="26" y="37" width="41" height="35" rx="7"/>
<rect x="72" y="37" width="40" height="35" rx="7"/></g></svg>""", "logo")

CATAL_KASIK = svg_resmi("""<svg viewBox="0 0 90 420"><defs><linearGradient id="metal" x1="0" x2="1">
<stop offset="0" stop-color="#8d99a1"/><stop offset=".35" stop-color="#fdfefe"/><stop offset=".7" stop-color="#c3cdd3"/>
<stop offset="1" stop-color="#808c94"/></linearGradient></defs><g fill="url(#metal)" stroke="#7b8890" stroke-width=".8">
<path d="M9 14v58c0 12 5 19 10 23l-3 292c0 12 14 12 14 0l-3-292c5-4 10-11 10-23V14c0-5-5-5-5 0v50h-4V14c0-5-6-5-6 0v50h-4V14
c0-5-9-5-9 0z"/><path d="M66 10c12 0 17 22 17 45 0 22-6 34-12 38l3 294c0 12-15 12-15 0l3-294c-7-4-12-16-12-38
0-23 5-45 16-45z"/></g></svg>""", "catal-kasik")

# Doğru ve yanlış kadraj: solda tepsinin tamamı, sağda kesik tepsi
_TEPSI = """<rect width="62" height="42" rx="8" fill="#dfe6ea" stroke="#5a6a75" stroke-width="2"/>
<g fill="#fff" stroke="#5a6a75" stroke-width="1.4"><rect x="4" y="4" width="7" height="34" rx="3"/>
<rect x="14" y="4" width="25" height="13" rx="3.5"/><rect x="42" y="4" width="16" height="13" rx="3.5"/>
<rect x="14" y="20" width="20" height="18" rx="3.5"/><rect x="37" y="20" width="21" height="18" rx="3.5"/></g>"""
IPUCU_CIZIMI = svg_resmi(f"""<svg viewBox="0 0 250 96">
<defs><clipPath id="k"><rect x="140" y="14" width="86" height="62"/></clipPath></defs>
<g transform="rotate(-8 57 45) translate(26 24)">{_TEPSI}</g>
<g clip-path="url(#k)"><g transform="translate(168 34) rotate(-8) scale(1.3)">{_TEPSI}</g></g>
<g fill="none" stroke-width="3.4" stroke-linecap="round" stroke="#2149c4">
<path d="M14 26V14h14M86 14h14v12M100 64v12H86M28 76H14V64"/><path stroke-width="4.4" d="m106 80 6 7 12-15"/></g>
<g fill="none" stroke-width="3.4" stroke-linecap="round" stroke="#b5402b">
<path d="M140 26V14h14M212 14h14v12M226 64v12h-14M154 76h-14V64"/><path stroke-width="4.4" d="m233 74 12 12m0-12-12 12"/>
</g></svg>""", "ipucu-cizim")


def e(metin):
    return escape(str(metin), quote=True)


def tarih_yaz(tarih, gun=True):
    """"2026-12-14" -> "14 Aralık Pazartesi" (gun=False: "14 Aralık")."""
    t = date.fromisoformat(str(tarih))
    return f"{t.day} {AYLAR[t.month - 1]}" + (f" {GUNLER[t.weekday()]}" if gun else "")


def seviye(kalan_yuzde):
    """Kayıttaki kalan yüzdesinden doluluk seviyesi (src/kalan.py: bitmiş 0, hiç yenmemiş 100)."""
    return "bitmis" if kalan_yuzde < 0.5 else "dolu" if kalan_yuzde > 99.5 else "kismen"


# ---------------------------------------------------------------- tepsi duvarı
def mini_tepsi(bolmeler, ad, no, sinif=""):
    """Bir tepsinin küçük resmi: bölme, kalan yemek kadar doludur. bolmeler None: boş çerçeve (daha analiz edilmedi)."""
    if bolmeler is None:
        return '<div class="mini hayalet" aria-hidden="true">' + "<i></i>" * 5 + "</div>"
    goz, metin = ['<i class="kasik"></i>'], []
    for b in MINI_BOLMELER:
        s = bolmeler.get(b) or {}
        if s.get("sinif"):
            sv = seviye(s["kalan_yuzde"])
            goz.append(f'<i class="{sv}" style="--k:{s["kalan_yuzde"]:.0f}"></i>')
            metin.append(f"{ad(s['sinif'])} {SEVIYE_ADI[sv]}")
        else:
            goz.append("<i></i>")
    yazi = e(f"{no}. tepsi: " + (", ".join(metin) if metin else "yemek yok"))
    return (f'<div class="mini {sinif}" style="--n:{no}" role="img" aria-label="{yazi}" title="{yazi}">'
            + "".join(goz) + "</div>")


def tepsi_duvari(tepsiler, ad, toplam=0, canli=False):
    """Günün bütün tepsileri yan yana.

    toplam: boş çerçevelerle tamamlanacak sayı; canli: analiz sürüyor, yalnızca son tepsi belirerek gelir
    """
    n = len(tepsiler)
    ic = [mini_tepsi(t, ad, i + 1, ("yeni" if i == n - 1 else "") if canli else "gelen") for i, t in enumerate(tepsiler)]
    ic += [mini_tepsi(None, ad, i) for i in range(n, max(toplam, n))]
    return '<div class="duvar">' + "".join(ic) + "</div>"


DUVAR_ACIKLAMASI = '<p class="aciklama-satiri">' + "".join(
    f'<span><i class="nokta {sinif}"></i>{yazi}</span>' for sinif, yazi in
    [("dolu", "Hiç yenmemiş"), ("kismen", "Az yenmiş"), ("bitmis", "Bitmiş"), ("", "Bölmede yemek yok")]) + "</p>"


# ---------------------------------------------------------------- sayılar ve çubuklar
def ondalik(v):
    """10'dan küçükse tek ondalık ve virgül: 3.42 -> "3,4", 41.7 -> "42"."""
    return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}".replace(".", ",")


def sayan(deger, on="", son=""):
    """Sıfırdan hedefe sayan sayı (CSS); ekran okuyucu yalnızca sonucu okur."""
    n = int(round(deger))
    return (f'<span class="gizli">{e(on)}{n}{e(son)}</span><span class="sayan" aria-hidden="true" style="--son:{n}">'
            f'<span>{e(on)}</span><b></b><span>{e(son)}</span></span>')


def rapor_ozeti(a):
    """Günün sonucu tek cümle: ne kadar yemek çöpe gitti (gunluk_analiz çıktısı)."""
    t = a["toplam"]
    kisi = f"{a['servis_sayisi']:,}".replace(",", ".")
    taban = (f"{a['n_tepsi']} tepsinin ortalaması {kisi} kişiye genellendi." if a["servis_sayisi"] != a["n_tepsi"]
             else f"{a['n_tepsi']} tepsinin toplamı.")
    kg = t["cope_giden_kg"]
    miktar = sayan(kg, "", " kg") if kg >= 9.95 else f'<span class="sayan">{ondalik(kg)} kg</span>'
    oran = round(t["israf_orani_yuzde"])
    return (f'<div class="rapor-ozeti"><p class="cumle">Servis edilen yemeğin {sayan(oran, "%", iyelik(oran))} çöpe gitti: '
            f'{miktar}.</p><p class="soluk">{taban}</p></div>')


def begeni_cubuklari(siralama):
    """Yemek başına yenen oran; %70 ve %90 çizgileri beğeni eşikleri (src/analiz.py)."""
    satir = []
    for i, y in enumerate(siralama):
        sinif, oran = BEGENI_SINIFI.get(y["begeni"], ""), y["yenen_yuzde"]
        ek = "" if y.get("menude", True) else ' <span class="soluk">menüde yok</span>'
        gorulen = y["gorulen_tepsi"]
        alt = f"{y['begeni']}, {gorulen} tepside görüldü" if gorulen else "Hiçbir tepside kalmamış, bitirilmiş sayıldı"
        satir.append(f'<li class="{sinif}" style="--k:{oran:.1f};--i:{i}"><span class="ad">{e(y["ad"])}{ek}</span>'
                     f'<span class="deger">%{oran:.0f} yendi</span><span class="cubuk esikli"><i></i></span>'
                     f'<span class="alt-not">{e(alt)}</span></li>')
    return '<ol class="cubuklar">' + "".join(satir) + "</ol>"


def israf_cubuklari(yemekler):
    """Yemek başına çöpe giden kilogram, çoktan aza."""
    sirali = sorted(yemekler, key=lambda y: -y["cope_giden_kg"])
    en = max([y["cope_giden_kg"] for y in sirali] + [1e-9])
    return '<ol class="cubuklar israf">' + "".join(
        f'<li style="--k:{100 * y["cope_giden_kg"] / en:.1f};--i:{i}"><span class="ad">{e(y["ad"])}</span>'
        f'<span class="deger">{ondalik(y["cope_giden_kg"])} kg</span><span class="cubuk"><i></i></span>'
        f'<span class="alt-not">Her porsiyonun ortalama %{y["ortalama_kalan_yuzde"]:.0f} kadarı kaldı</span></li>'
        for i, y in enumerate(sirali)) + "</ol>"


def tahmin_cubuklari(adaylar, ad, en_az=3):
    """Modelin en olası yemekleri: [(sınıf, olasılık), ...]. İlk en_az aday her zaman, sonrakiler %1'i geçerse görünür."""
    adaylar = [a for i, a in enumerate(adaylar) if i < en_az or a[1] >= 0.01]
    return '<ol class="cubuklar tahmin">' + "".join(
        f'<li class="{"ilk" if i == 0 else ""}" style="--k:{100 * p:.1f};--i:{i}"><span class="ad">{e(ad(s))}</span>'
        f'<span class="deger">%{100 * p:.0f}</span><span class="cubuk"><i></i></span></li>'
        for i, (s, p) in enumerate(adaylar)) + "</ol>"


# ---------------------------------------------------------------- bekleme ve tabak
def tarama(foto, baslik, metin):
    """Analiz sürerken gösterilen tepsi: fotoğrafın üstünde gezen ışık (sahne aynı yerde devam eder)."""
    return ('<div class="bekleme"><div class="cerceve"><div class="ic">'
            f'<img src="{foto}" alt="Analiz edilen fotoğraf"><i class="isik"></i></div></div>'
            f'<div class="emaye" role="status"><h3>{e(baslik)}</h3><p>{e(metin)}</p>'
            + '<div class="satir-iz"></div>' * 3 + "</div></div>")


def tabak(foto, tariyor=False):
    """Yemek fotoğrafı emaye tabağın içinde."""
    return (f'<div class="tabak{" tariyor" if tariyor else ""}"><div class="ic">'
            f'<img src="{foto}" alt="Yüklenen yemek fotoğrafı"><i class="isik"></i></div></div>')
