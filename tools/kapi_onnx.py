"""Yemek / yemek değil kapı modelini Hugging Face'ten indirip ONNX'e çevirir (bir kez çalıştırılır).

Model: mrdbourke/food-not-food-classifier-nextvit-v2 (Apache 2.0). NextViT Small, 384 piksel girdi,
iki sınıf: food_or_drink / not_food_or_drink. Yemek tanıma sayfası bu modeli onnxruntime ile kullanır
(src/kapi.py); torch ve timm yalnızca bu çeviri için gerekir, uygulamanın kendisi için gerekmez.

Kurulum (torch'u olan bir bilgisayarda, bir kez):
    pip install torch timm onnx huggingface_hub safetensors pillow
Çalıştırma (proje kök klasöründen):
    python tools/kapi_onnx.py                      # 32 bit, ~123 MB
    python tools/kapi_onnx.py --kucult             # 8 bit ağırlık (dinamik nicemleme), ~32 MB
    ... --deneme foto.jpg                          # torch ile ONNX sonucunu karşılaştır
Çıktılar:
    models/kapi_yemek.onnx   (git dışında: GitHub'ın 100 MB dosya sınırı; herkes bu betiği bir kez çalıştırır)
    models/kapi_yemek.json   (ön işleme ayarları ve sınıf adları)
Not: 16 bite çevirme (onnxconverter-common) bu modelde onnxruntime'ın yükleyemediği bir grafik üretti
(dikkat katmanındaki Cast düğümü), bu yüzden kullanılmıyor.
"""
import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
MODEL_DEPOSU = "mrdbourke/food-not-food-classifier-nextvit-v2"
TIMM_ADI = "nextvit_small.bd_ssld_6m_in1k_384"
SINIFLAR = ["food_or_drink", "not_food_or_drink"]
CIKTI = KOK / "models" / "kapi_yemek.onnx"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kucult", action="store_true", help="ağırlıkları 8 bite nicemle (~32 MB)")
    p.add_argument("--deneme", help="çeviriden sonra torch ile ONNX'i karşılaştırmak için bir fotoğraf")
    a = p.parse_args()
    try:
        import numpy as np
        import onnx
        import timm
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
    except ImportError as e:
        sys.exit(f"Eksik paket: {e.name}. Kurulum: pip install torch timm onnx huggingface_hub safetensors pillow")

    print("Ağırlıklar indiriliyor:", MODEL_DEPOSU)
    model = timm.create_model(TIMM_ADI, pretrained=False, num_classes=2)
    model.load_state_dict(load_file(hf_hub_download(MODEL_DEPOSU, "model.safetensors")))
    model.eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    boyut = int(cfg["input_size"][-1])

    CIKTI.parent.mkdir(exist_ok=True)
    gecici = CIKTI.with_suffix(".fp32.onnx")
    print("ONNX'e çevriliyor...")
    ornek = torch.zeros(1, 3, boyut, boyut)
    ayar = dict(input_names=["images"], output_names=["logits"], opset_version=17)
    try:                                            # torch >= 2.5: eski (TorchScript) dışa aktarıcıyı seç
        torch.onnx.export(model, ornek, str(gecici), dynamo=False, **ayar)
    except TypeError:
        torch.onnx.export(model, ornek, str(gecici), **ayar)
    if a.kucult:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(gecici), str(CIKTI), weight_type=QuantType.QInt8)
        gecici.unlink()
    else:
        gecici.replace(CIKTI)
    onnx.checker.check_model(str(CIKTI))

    bilgi = {"kaynak": f"https://huggingface.co/{MODEL_DEPOSU}", "lisans": "Apache-2.0", "timm": TIMM_ADI,
             "siniflar": SINIFLAR, "yemek_sinifi": "food_or_drink", "boyut": boyut,
             "ortalama": [float(v) for v in cfg["mean"]], "sapma": [float(v) for v in cfg["std"]],
             "kirpma_orani": float(cfg.get("crop_pct", 1.0)), "aradegerleme": cfg.get("interpolation", "bicubic")}
    CIKTI.with_suffix(".json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Yazıldı: {CIKTI.relative_to(KOK)} ({CIKTI.stat().st_size / 1e6:.0f} MB), "
          f"{CIKTI.with_suffix('.json').relative_to(KOK)}")

    if a.deneme:                                    # torch ile ONNX aynı sonucu veriyor mu
        import cv2
        sys.path.insert(0, str(KOK))
        from src.kapi import KapiModeli
        from PIL import Image
        t = timm.data.create_transform(**cfg, is_training=False)
        with torch.no_grad():
            p_torch = torch.softmax(model(t(Image.open(a.deneme).convert("RGB")).unsqueeze(0)), 1)[0].numpy()
        p_onnx = KapiModeli(CIKTI).olasiliklar(cv2.imread(a.deneme))
        print("torch:", dict(zip(SINIFLAR, np.round(p_torch, 4))), "onnx:", {k: round(v, 4) for k, v in p_onnx.items()})


if __name__ == "__main__":
    main()
