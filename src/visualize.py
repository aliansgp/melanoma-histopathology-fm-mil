"""Visualization utilities for stain normalization and spatial MIL/TIL overlays."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image

from src.data import iter_polygons
from src.stain_norm import MacenkoNormalizer


def plot_stain_norm(roi_path: Path, out_path: Path) -> None:
    """Save a side-by-side Raw H&E vs. Macenko Stain Normalized comparison."""
    macenko = MacenkoNormalizer()
    raw = np.array(Image.open(roi_path).convert("RGB"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(raw)
    axes[0].set_title("Raw H&E")
    axes[0].axis("off")
    axes[1].imshow(macenko(raw))
    axes[1].set_title("Macenko Normalized")
    axes[1].axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_spatial_tme_overlay(
    model: torch.nn.Module,
    bag: dict,
    device: torch.device,
    out_path: Path,
) -> None:
    """Plot SpatialTransMIL attention, predicted TIL density, and Ground-Truth GeoJSON."""
    model.eval()
    with torch.no_grad():
        logit, attn, tme_pred = model(bag["feats"].to(device), bag["coords"])
        prob = torch.sigmoid(logit).item()

    img = np.array(Image.open(bag["path"]).convert("RGB"))
    height, width, _ = img.shape
    th, tw = height // 4, width // 4
    attn_map = np.zeros((height, width), dtype=np.float32)
    til_map = np.zeros((height, width), dtype=np.float32)
    til_vals = tme_pred[:, 1].cpu().numpy() if tme_pred is not None else np.zeros(len(bag["coords"]))

    for (r, c), w, tp in zip(bag["coords"], attn.cpu().numpy(), til_vals):
        attn_map[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = w
        til_map[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tp

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(img)
    axes[0].imshow(attn_map, cmap="jet", alpha=0.45)
    axes[0].set_title(f"SpatialTransMIL Attention (P={prob:.2f}, Y={bag['label']})")
    axes[0].axis("off")

    axes[1].imshow(img)
    axes[1].imshow(til_map, cmap="viridis", alpha=0.5)
    axes[1].set_title("Predicted Tile TIL Density")
    axes[1].axis("off")

    axes[2].imshow(img)
    if bag.get("tissue_gj") is not None:
        with open(bag["tissue_gj"], "r", encoding="utf-8") as f:
            for feat in json.load(f).get("features", []):
                cls_name = feat.get("properties", {}).get("classification", {}).get("name", "").lower()
                for poly in iter_polygons(feat.get("geometry", {})):
                    axes[2].add_patch(
                        MplPolygon(
                            poly,
                            closed=True,
                            fill=False,
                            edgecolor=("red" if "tumor" in cls_name else "cyan"),
                            linewidth=1.5,
                        )
                    )
    axes[2].set_title("Ground-Truth GeoJSON (Red=Tumor)")
    axes[2].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
