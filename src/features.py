"""Feature extraction using timm (ResNet-50, DINOv2) and HuggingFace Phikon-v2."""

from __future__ import annotations

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

from src.data import tile_roi_with_tme
from src.stain_norm import MacenkoNormalizer


@torch.no_grad()
def extract_timm_bags(
    records: list[dict],
    model_name: str,
    device: torch.device,
    use_macenko: bool = False,
    img_size: int = 224,
) -> list[dict]:
    """Extract frozen tile-bag embeddings for a timm vision backbone."""
    macenko = MacenkoNormalizer() if use_macenko else None
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=cfg["mean"], std=cfg["std"]),
        ]
    )
    bags = []
    for rec in tqdm(records, desc=f"{model_name} (mac={use_macenko})"):
        img_np = np.array(Image.open(rec["path"]).convert("RGB"))
        if macenko is not None:
            img_np = macenko(img_np)
        tiles, coords, tme = tile_roi_with_tme(img_np, rec)
        batch = torch.stack([tf(t) for t in tiles]).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            feats = model(batch)
        bags.append(
            {
                "feats": feats.float().cpu(),
                "label": rec["label"],
                "coords": coords,
                "tme": torch.tensor(tme),
                **rec,
            }
        )
    del model
    torch.cuda.empty_cache()
    return bags


@torch.no_grad()
def extract_phikon_v2_bags(
    records: list[dict], device: torch.device, use_macenko: bool = True
) -> list[dict]:
    """Extract 1024-d CLS embeddings from owkin/phikon-v2 (ViT-L/16, 460M histology tiles)."""
    macenko = MacenkoNormalizer() if use_macenko else None
    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained("owkin/phikon-v2").to(device).eval()
    bags = []
    for rec in tqdm(records, desc=f"owkin/phikon-v2 (mac={use_macenko})"):
        img_np = np.array(Image.open(rec["path"]).convert("RGB"))
        if macenko is not None:
            img_np = macenko(img_np)
        tiles, coords, tme = tile_roi_with_tme(img_np, rec)
        inputs = processor(images=tiles, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(**inputs)
            feats = out.last_hidden_state[:, 0, :]
        bags.append(
            {
                "feats": feats.float().cpu(),
                "label": rec["label"],
                "coords": coords,
                "tme": torch.tensor(tme),
                **rec,
            }
        )
    del model
    torch.cuda.empty_cache()
    return bags
