// Tepsi sahnesi: analiz adımlarını gerçek ara sonuçlarla oynatır (veri: sahne_verisi.py).
//
// Adımlar: 0 fotoğraf, 1 tepsi bulundu, 2 perspektif düzeltildi, 3 çelikten uzaklık, 4 yemek alanları, 5 sonuç
// Her adımın son hali sahne.css'tedir (.g2 = en az 2. adım, .s3 = tam 3. adım); JavaScript yalnızca adımı
// değiştirir, perspektif düzeltmeyi kare kare hesaplar ve sayıları saydırır.

const ADIMLAR = [                                         // [duraktaki ad, başlık, açıklama]
  ["Fotoğraf", "Fotoğraf", "Tepsi eğik, dönük, hatta ayna görüntüsü olabilir."],
  ["Tepsi", "Tepsi bulundu", "Dört köşesi işaretlendi. Tepsinin dışındaki her şey bundan sonra yok sayılır."],
  ["Düzeltme", "Tam üstten bakışa çevrildi", "Köşelerden hesaplanan homografi perspektifi düzeltti ve tepsi beş bölmeli şablona oturdu."],
  ["Renk farkı", "Çelikten ne kadar farklı?", "Her noktanın rengi çelikle karşılaştırıldı. Açık yerler çeliğe benzemiyor, koyu yerler boş çelik."],
  ["Yemek alanı", "Yemek alanları çizildi", "Çelikten yeterince farklı bölgeler, bölmede ne kadar yer kapladıkları ölçülsün diye ayrıldı."],
  ["Sonuç", "", "Bölmenin kenarındaki çizgi ne kadar kaldığını gösterir. Bir bölmeye dokununca modelin tahminleri açılır."],
];
const SURELER = [1000, 1500, 2300, 2100, 1700];           // bir sonraki adıma geçmeden önce beklenen süre (ms)
const SON = ADIMLAR.length - 1;
const SVG = "http://www.w3.org/2000/svg";

// ---------------------------------------------------------------- perspektif
// Fotoğraftaki dört noktayı (p) ekrandaki dört noktaya (q) taşıyan homografi: 8 bilinmeyenli doğrusal sistem.
function homografi(p, q) {
  const A = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = p[i], [u, v] = q[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  for (let k = 0; k < 8; k++) {                           // Gauss eleme, satır seçmeli
    let m = k;
    for (let i = k + 1; i < 8; i++) if (Math.abs(A[i][k]) > Math.abs(A[m][k])) m = i;
    [A[k], A[m]] = [A[m], A[k]];
    if (Math.abs(A[k][k]) < 1e-9) return null;            // noktalar üst üste: bu karede çizme
    for (let i = 0; i < 8; i++) {
      if (i === k) continue;
      const c = A[i][k] / A[k][k];
      for (let j = k; j < 9; j++) A[i][j] -= c * A[k][j];
    }
  }
  return A.map((s, i) => s[8] / s[i]);
}

const matris3d = (h) => `matrix3d(${[h[0], h[3], 0, h[6], h[1], h[4], 0, h[7], 0, 0, 1, 0, h[2], h[5], 0, 1].join(",")})`;

// Köşelerin fotoğraftaki yerinden (S) tepsinin düz haline (T) giden yol. Köşeleri doğrudan kaydırmak ters duran
// tepside görüntüyü bir noktaya büzer; bu yüzden hareket dönme + ölçek + (aynalı tepside) çevirme + kalan eğrilik
// diye ayrılır ve her biri ayrı ayrı sıfıra indirilir.
function kosePlani(S, T) {
  const orta = (P) => [P.reduce((a, p) => a + p[0], 0) / 4, P.reduce((a, p) => a + p[1], 0) / 4];
  const cs = orta(S), ct = orta(T);
  const s = S.map((p) => [p[0] - cs[0], p[1] - cs[1]]), t = T.map((p) => [p[0] - ct[0], p[1] - ct[1]]);
  const benzerlik = (u) => {                              // s ≈ z·u; z karmaşık sayı: açısı dönme, boyu ölçek
    let re = 0, im = 0, n = 0;
    u.forEach(([a, b], i) => { re += a * s[i][0] + b * s[i][1]; im += a * s[i][1] - b * s[i][0]; n += a * a + b * b; });
    re /= n; im /= n;
    const hata = u.reduce((e, [a, b], i) => e + Math.hypot(re * a - im * b - s[i][0], im * a + re * b - s[i][1]), 0);
    return { olcek: Math.hypot(re, im), aci: Math.atan2(im, re), hata };
  };
  const duz = benzerlik(t), ayna = benzerlik(t.map(([a, b]) => [-a, b]));
  const aynali = ayna.hata < duz.hata, b = aynali ? ayna : duz, c0 = Math.cos(b.aci), d0 = Math.sin(b.aci);
  const egrilik = s.map(([x, y], i) => [                  // dönme ve ölçek geri alınınca köşelerin şablondan sapması
    (c0 * x + d0 * y) / b.olcek - (aynali ? -t[i][0] : t[i][0]), (c0 * y - d0 * x) / b.olcek - t[i][1]]);
  return (e) => {                                         // e: 0 fotoğraftaki yeri, 1 düzeltilmiş yeri
    const k = 1 - e, olcek = Math.pow(b.olcek, k), c = Math.cos(b.aci * k), d = Math.sin(b.aci * k);
    let m = aynali ? -Math.cos(Math.PI * e) : 1;
    if (Math.abs(m) < 0.03) m = m < 0 ? -0.03 : 0.03;     // tam yandan görünürken matris tersinmez olur
    return t.map(([a, y], i) => {
      const px = a * m + egrilik[i][0] * k, py = y + egrilik[i][1] * k;
      return [cs[0] * k + ct[0] * e + olcek * (c * px - d * py), cs[1] * k + ct[1] * e + olcek * (d * px + c * py)];
    });
  };
}

const yumusak = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

const oge = (ad, sinif, metin) => {
  const e = document.createElement(ad);
  if (sinif) e.className = sinif;
  if (metin !== undefined) e.textContent = metin;
  return e;
};
const cizgi = (ad, ozellik) => {
  const e = document.createElementNS(SVG, ad);
  for (const [k, v] of Object.entries(ozellik)) e.setAttribute(k, v);
  return e;
};

// ---------------------------------------------------------------- sahne
class Sahne {
  constructor(kok) {
    this.kok = kok;
    this.b = (s) => kok.querySelector(s);
    this.ic = this.b(".ic");
    this.azHareket = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.adim = -1; this.morf = 0; this.morfNo = 0; this.kosu = 0; this.hiz = 1; this.secili = null;
    this.duraklar = ADIMLAR.map(([ad], i) => {            // tepsinin yemekhane rayında durduğu yerler
      const d = oge("button", "durak");
      d.type = "button"; d.style.left = `${(100 * i) / SON}%`;
      d.append(oge("span", "nokta"), oge("span", "ad", ad));
      d.onclick = () => { this.kosu++; this.git(i, true); };
      this.b(".ray").append(d);
      return d;
    });
    this.b(".oynat").onclick = () => {
      if (this.oynuyor) { this.kosu++; this.git(SON, true); } else this.oynat(1);
    };
    this.izleyici = new ResizeObserver(() => this.olcul());
    this.izleyici.observe(this.ic);
  }

  kur(veri) {                                             // yeni analiz: çizimleri ve sonuç satırlarını yeniden kur
    this.veri = veri;
    const { b } = this, r = veri.yaricap;
    b(".foto").src = veri.foto; b(".duz").src = veri.duz; b(".isi").src = veri.isi;
    for (const s of [".sablon", ".alanlar", ".kenarlar", ".plakalar", ".satirlar"]) b(s).replaceChildren();
    for (const [x, y, w, h] of veri.sabit_kutular)
      b(".sablon").append(cizgi("rect", { x, y, width: w, height: h, rx: r, pathLength: 1 }));
    veri.bolmeler.forEach((m, i) => {
      const [x, y, w, h] = m.kutu;
      const ic = { x: x + 7, y: y + 7, width: w - 14, height: h - 14, rx: r - 7, pathLength: 100, "data-b": m.id };
      b(".sablon").append(cizgi("rect", { x, y, width: w, height: h, rx: r, pathLength: 1, style: `--i:${i + 1}` }));
      if (m.yol) b(".alanlar").append(cizgi("path", { d: m.yol, pathLength: 1, "fill-rule": "evenodd", style: `--i:${i}` }));
      if (m.yemek) {
        const oran = m.durum === "bitmis" ? 100 : m.kalan ?? 0;
        b(".kenarlar").append(cizgi("rect", { ...ic, class: "yatak" }),
          cizgi("rect", { ...ic, class: `oran ${m.durum}`, style: `--i:${i};--k:${oran}` }));
      }
      b(".plakalar").append(this.plaka(m, i));
      b(".satirlar").append(this.satir(m, i));
    });
  }

  plaka(m, i) {                                           // bölmenin üstündeki yazı
    const [x, y, w, h] = m.kutu, p = oge("button", `plaka ${m.durum}`);
    p.type = "button"; p.dataset.b = m.id;
    p.style.cssText = `--i:${i};left:${x / 12}%;top:${y / 8}%;width:${w / 12}%;height:${h / 8}%`;
    if (m.kalan !== null && m.durum !== "bitmis") p.append(oge("span", "sayi", "%0"));
    p.append(oge("span", "yemek", m.yemek ?? m.durum_adi));
    if (m.yemek) p.append(oge("span", "durum", m.durum_adi));
    p.setAttribute("aria-label", `${m.bolme}: ${m.yemek ?? m.durum_adi}${m.yemek ? `, ${m.durum_adi}` : ""}`);
    p.onclick = () => this.sec(m.id);
    p.onmouseenter = () => this.vurgula(m.id); p.onmouseleave = () => this.vurgula(null);
    return p;
  }

  satir(m, i) {                                           // listedeki satır ve açılan ayrıntısı
    const li = oge("li", m.durum), s = oge("button", "satir");
    li.dataset.b = m.id; li.style.setProperty("--i", i); s.type = "button";
    s.append(oge("span", "yemek", m.yemek ?? m.bolme), oge("span", "durum", m.durum_adi));
    if (m.yemek) {
      const olcek = oge("span", "olcek"), dolgu = oge("i"), kaldi = oge("span", "kaldi");
      dolgu.style.setProperty("--k", m.kalan ?? 0); olcek.append(dolgu);
      if (m.kalan === null) kaldi.textContent = "Miktarı ölçülemedi";
      else kaldi.append(m.durum === "kismen" ? "yaklaşık " : "", oge("span", "sayi", "%0"), " kaldı");
      s.append(olcek, oge("span", "bolme", m.bolme), kaldi);
    }
    li.append(s);
    li.onmouseenter = () => this.vurgula(m.id); li.onmouseleave = () => this.vurgula(null);
    if (!m.adaylar.length && !m.notlar.length) { s.disabled = true; return li; }

    const d = oge("div", "detay"), ic = oge("div");
    for (const n of m.notlar) ic.append(oge("p", "", n));
    if (m.adaylar.length) {
      const ol = oge("ol");
      for (const [ad, p] of m.adaylar) {
        const a = oge("li"); a.append(oge("span", "", ad), oge("span", "p", `%${Math.round(100 * p)}`));
        a.style.setProperty("--k", 100 * p); ol.append(a);
      }
      ic.append(oge("p", "", "Modelin ilk üç tahmini"), ol);
    }
    d.append(ic); li.append(d);
    s.setAttribute("aria-expanded", "false");
    s.onclick = () => this.sec(m.id);
    return li;
  }

  sec(id) {
    this.secili = this.secili === id ? null : id;
    for (const li of this.b(".satirlar").children) {
      const acik = li.dataset.b === this.secili;
      li.classList.toggle("acik", acik);
      li.querySelector(".satir[aria-expanded]")?.setAttribute("aria-expanded", acik);
    }
    this.vurgula(null);
  }

  vurgula(id) {                                           // üstüne gelinen ya da seçilen bölmenin dışındakileri soluklaştırır
    const v = id ?? this.secili;
    for (const e of this.kok.querySelectorAll("[data-b]")) e.classList.toggle("sonuk", v !== null && e.dataset.b !== v);
  }

  // ---- geometri
  olcul() {
    const W = this.ic.clientWidth, H = this.ic.clientHeight;
    if (!W || !this.veri) return;
    this.ic.style.setProperty("--r", `${(W * this.veri.yaricap) / 1200}px`);
    const o = this.veri.oran, fw = Math.min(W, H * o), fh = fw / o, ox = (W - fw) / 2, oy = (H - fh) / 2;
    const foto = this.b(".foto");
    foto.style.width = `${fw}px`; foto.style.height = `${fh}px`;
    this.P = this.veri.koseler.map(([x, y]) => [x * fw, y * fh]);
    this.plan = kosePlani(this.P.map(([x, y]) => [x + ox, y + oy]), [[0, 0], [W, 0], [W, H], [0, H]]);
    this.boyut = [W, H];
    this.b(".dortgen").setAttribute("viewBox", `0 0 ${W} ${H}`);
    this.cizMorf(this.morf);
  }

  cizMorf(e) {
    this.morf = e;
    if (!this.plan) return;
    const Q = this.plan(e), h = homografi(this.P, Q), [W, H] = this.boyut;
    if (h) this.b(".foto").style.transform = matris3d(h);
    const yol = `M${Q.map((q) => q.map((v) => v.toFixed(1)).join(" ")).join("L")}Z`;
    this.b(".hat").setAttribute("d", yol);
    this.b(".perde").setAttribute("d", `M0 0H${W}V${H}H0Z${yol}`);
    const g = this.b(".koseler");
    if (!g.children.length) Q.forEach((_, i) => g.append(cizgi("circle", { r: 7, style: `--i:${i}` })));
    Q.forEach(([x, y], i) => { g.children[i].setAttribute("cx", x); g.children[i].setAttribute("cy", y); });
  }

  morfla(hedef, sure) {
    const no = ++this.morfNo, bas = this.morf, t0 = performance.now();
    if (sure <= 0 || this.azHareket) { this.cizMorf(hedef); return; }
    const kare = (t) => {
      if (no !== this.morfNo) return;
      const x = Math.min(1, Math.max(0, (t - t0) / sure));
      this.cizMorf(bas + (hedef - bas) * yumusak(x));
      if (x < 1) requestAnimationFrame(kare);
    };
    requestAnimationFrame(kare);
  }

  // ---- oynatma
  git(adim, atladi = false) {
    const onceki = this.adim, k = this.kok, [, baslik, anlatim] = ADIMLAR[adim];
    this.adim = adim; this.oynuyor = !atladi && adim < SON;
    for (let i = 0; i <= SON; i++) { k.classList.toggle(`g${i}`, adim >= i); k.classList.toggle(`s${i}`, adim === i); }
    k.classList.toggle("oynuyor", this.oynuyor);
    if (adim === SON || atladi) k.classList.add("sonuc");  // sonuç görününce ya da adıma elle geçilince liste açılır
    this.duraklar.forEach((d, i) => {
      d.classList.toggle("gecti", i <= adim);
      if (i === adim) d.setAttribute("aria-current", "step"); else d.removeAttribute("aria-current");
    });
    this.b(".ray").style.setProperty("--yer", adim / SON);
    this.b(".oynat").textContent = this.oynuyor ? "Sonucu göster" : "Baştan izle";
    this.b(".baslik").textContent = baslik || this.veri.baslik;
    this.b(".anlatim").textContent = anlatim;
    const hedef = adim >= 2 ? 1 : 0;
    if (hedef !== (onceki >= 2 ? 1 : 0)) this.morfla(hedef, 1250 * this.hiz);
    if (adim === SON && onceki !== SON) this.saydir(); else if (atladi) this.sayilar(1);
  }

  sayilar(oran) {
    this.veri.bolmeler.forEach((m, i) => {
      for (const s of [".plakalar", ".satirlar"]) {
        const e = this.b(s).children[i].querySelector(".sayi");
        if (e) e.textContent = `%${Math.round(m.kalan * oran)}`;
      }
    });
  }

  saydir() {
    if (this.azHareket) { this.sayilar(1); return; }
    const t0 = performance.now(), no = (this.sayimNo = (this.sayimNo ?? 0) + 1);
    const kare = (t) => {
      if (no !== this.sayimNo) return;
      const x = Math.min(1, Math.max(0, (t - t0) / 1000));
      this.sayilar(1 - Math.pow(1 - x, 3));
      if (x < 1) requestAnimationFrame(kare);
    };
    requestAnimationFrame(kare);
  }

  sonaGec() {                                             // animasyonsuz, doğrudan sonuç
    this.kosu++; this.kok.classList.add("kurulum");
    this.cizMorf(1); this.adim = SON; this.git(SON, true); this.sayilar(1);
    void this.kok.offsetWidth; this.kok.classList.remove("kurulum");
  }

  async oynat(hiz) {
    const no = ++this.kosu, k = this.kok;
    this.hiz = hiz; k.style.setProperty("--hiz", hiz);
    if (this.secili) this.sec(this.secili);
    if (this.azHareket) { this.sonaGec(); return; }
    k.classList.add("kurulum"); k.classList.remove("sonuc");   // başa sar: bu sırada geçiş animasyonu yok
    this.morfNo++; this.sayimNo = (this.sayimNo ?? 0) + 1;
    this.cizMorf(0); this.sayilar(0); this.adim = -1; this.git(0);
    void k.offsetWidth; k.classList.remove("kurulum");
    for (let i = 0; i < SON; i++) {
      if (i) this.git(i);
      await new Promise((r) => setTimeout(r, SURELER[i] * hiz));
      if (no !== this.kosu) return;                       // kullanıcı bir adıma geçti ya da yeni sonuç geldi
    }
    this.git(SON);
  }

  kapat() { this.kosu++; this.morfNo++; this.izleyici.disconnect(); }
}

// Sonucun altındaki düğmeler: güne ekle, raporu aç, başka tepsi
function eylemler(s, data, tetikle) {
  const kutu = s.b(".eylem"), durum = JSON.stringify([data.anahtar, data.kayit ?? null, data.gun]);
  if (kutu.dataset.durum === durum) return;
  const yeniEklendi = Boolean(kutu.dataset.durum) && Boolean(data.kayit);
  kutu.dataset.durum = durum; kutu.replaceChildren();
  const dugme = (sinif, metin, ad) => {
    const d = oge("button", sinif, metin);
    d.type = "button"; d.onclick = () => tetikle(ad, true); kutu.append(d);
    return d;
  };
  if (data.kayit) {
    const k = oge("div", yeniEklendi ? "kayitli yeni" : "kayitli");
    k.append(oge("span", "damga", "Eklendi"), oge("p", "", `${data.gun} raporunda ${data.kayit.sayi} tepsi var.`));
    kutu.append(k);
    dugme("birincil", "Raporu aç", "rapor");
  } else {
    const d = dugme("birincil", `${data.gun} raporuna ekle`, "kaydet"), f = d.onclick;
    d.onclick = () => { d.disabled = true; d.textContent = "Ekleniyor"; f(); };
  }
  dugme("ikincil", "Başka tepsi", "yeni");
}

export default function ({ parentElement, data, setTriggerValue }) {
  const kok = parentElement.querySelector(".sahne");
  const s = (kok.__sahne ??= new Sahne(kok));
  if (s.anahtar !== data.anahtar) {
    s.anahtar = data.anahtar;
    s.kur(data); s.olcul();
    Promise.all([".foto", ".duz"].map((g) => s.b(g).decode().catch(() => {})))
      .then(() => {
        if (s.anahtar !== data.anahtar) return;           // bu arada başka fotoğraf geldi
        if (data.oynatma === "sonuc") s.sonaGec(); else s.oynat(data.oynatma === "hizli" ? 0.45 : 1);
      });
  }
  eylemler(s, data, setTriggerValue);
}
