// Örnek fotoğraf galerisi: küçük resme tıklanınca Python'a seçilen örneğin kimliğini gönderir.
export default function ({ parentElement, data, setTriggerValue }) {
  const kok = parentElement.querySelector(".galeri"), iz = JSON.stringify([data.surum, data.secili]);
  if (kok.dataset.iz === iz) return;                      // aynı içerik: yeniden kurma
  kok.dataset.iz = iz;
  kok.replaceChildren();
  kok.style.setProperty("--sutun", data.sutun ?? 3);
  for (const o of data.ornekler) {
    const d = document.createElement("button"), r = document.createElement("img"), a = document.createElement("span");
    d.type = "button"; r.src = o.resim; r.alt = ""; a.textContent = o.ad;
    d.append(r, a);
    if (o.id === data.secili) d.setAttribute("aria-pressed", "true");
    d.onclick = () => {
      kok.classList.add("bekliyor"); d.classList.add("secilen");
      setTriggerValue("sec", o.id);
      setTimeout(() => { kok.classList.remove("bekliyor"); d.classList.remove("secilen"); }, 8000);
    };
    kok.append(d);
  }
}
