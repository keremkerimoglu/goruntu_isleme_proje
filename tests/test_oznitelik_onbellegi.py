"""Referans öznitelik önbelleği: sonuç önbellekli ve önbelleksiz aynı, görsel değişince yeniden hesaplanır."""
import cv2
import numpy as np

import src.pipeline as pl


def test_onbellek_ayni_sonucu_verir(tmp_path, monkeypatch):
    klasor = tmp_path / "referans" / "pilav"
    klasor.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        cv2.imwrite(str(klasor / f"{i}.jpg"), rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
    monkeypatch.setattr(pl, "referans_gorselleri", lambda s, ayrim="referans": sorted(klasor.glob("*.jpg")) if s == "pilav" else [])
    monkeypatch.setattr(pl, "ONBELLEK_KLASORU", tmp_path / "onbellek")

    onbelleksiz = pl.referans_kumesi(["pilav", "x"], onbellek_kullan=False)
    ilk = pl.referans_kumesi(["pilav", "x"])                      # hesaplar ve yazar
    assert (tmp_path / "onbellek" / "renk+doku" / "pilav.npz").exists()
    ikinci = pl.referans_kumesi(["pilav", "x"])                   # önbellekten okur
    for r in (ilk, ikinci):
        assert np.allclose(r.X, onbelleksiz.X) and list(r.y) == list(onbelleksiz.y)
        assert np.allclose(r.lab["pilav"], onbelleksiz.lab["pilav"]) and r.kaynak == onbelleksiz.kaynak

    # görsel eklenince önbellek geçersiz olur
    cv2.imwrite(str(klasor / "3.jpg"), rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
    assert (pl.referans_kumesi(["pilav"]).y == "pilav").sum() == 4
