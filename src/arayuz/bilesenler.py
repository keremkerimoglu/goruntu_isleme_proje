"""Sitenin Streamlit bileşenleri: tepsi sahnesi ve örnek galerisi (st.components.v2), bütün sayfanın stili."""
from pathlib import Path

import streamlit as st

KLASOR = Path(__file__).resolve().parent


def _oku(dosya):
    return (KLASOR / dosya).read_text(encoding="utf-8")


_SAHNE = st.components.v2.component("tepsi_sahnesi", html=_oku("sahne.html"), css=_oku("sahne.css"), js=_oku("sahne.js"))
_GALERI = st.components.v2.component("ornek_galerisi", html='<div class="galeri"></div>', css=_oku("galeri.css"),
                                     js=_oku("galeri.js"))


def stil_yukle():
    st.html(KLASOR / "stil.css")


def sahne(veri, gun, kayit=None):
    """Tepsi sahnesini gösterir; basılan düğmeyi döndürür: "kaydet", "rapor", "yeni" ya da None.

    veri: sahne_verisi.sahne_verisi çıktısı; gun: düğmede yazacak gün; kayit: {"sayi": günün tepsi sayısı} (eklendiyse)
    """
    s = _SAHNE(data={**veri, "gun": gun, "kayit": kayit}, key="sahne", on_kaydet_change=lambda: None,
               on_rapor_change=lambda: None, on_yeni_change=lambda: None)
    return next((d for d in ("kaydet", "rapor", "yeni") if s.get(d)), None)


def galeri(ornekler, key, secili=None, sutun=3):
    """Tıklanabilir küçük resimler; tıklanan örneğin kimliğini döndürür. ornekler: [{"id", "ad", "resim"}]"""
    surum = "|".join(o["id"] for o in ornekler)
    s = _GALERI(data={"ornekler": ornekler, "surum": surum, "secili": secili, "sutun": sutun}, key=key,
                on_sec_change=lambda: None)
    return s.get("sec")
