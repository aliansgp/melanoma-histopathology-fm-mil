"""CLI entrypoint for the PUMA Dermatopathology Foundation Model & Spatial MIL benchmark."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.data import find_puma_files
from src.features import extract_phikon_v2_bags, extract_timm_bags
from src.models import GatedAttentionMIL, SpatialTMETransformerMIL
from src.train import evaluate_5fold
from src.visualize import plot_spatial_tme_overlay, plot_stain_norm


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="PUMA Melanoma H&E Foundation Model Benchmark")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--save-dir", type=Path, default=Path("weights"))
    parser.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    records = find_puma_files(args.data_dir)
    print(f"Loaded {len(records)} ROIs | Primary: {sum(r['label'] == 0 for r in records)} | Metastatic: {sum(r['label'] == 1 for r in records)}")

    plot_stain_norm(records[0]["path"], args.fig_dir / "stain_norm_comparison.png")

    bags_resnet = extract_timm_bags(records, "resnet50", device, use_macenko=False, img_size=224)
    bags_dinov2 = extract_timm_bags(records, "vit_base_patch14_dinov2.lvd142m", device, use_macenko=False, img_size=518)
    bags_phikon_raw = extract_phikon_v2_bags(records, device, use_macenko=False)
    bags_phikon_mac = extract_phikon_v2_bags(records, device, use_macenko=True)

    results = {
        "ResNet-50 + Gated-MIL": evaluate_5fold(
            bags_resnet, GatedAttentionMIL, "ResNet-50 + Gated-MIL", device, epochs=args.epochs, seed=args.seed,
            save_path=args.save_dir / "resnet50_gated_mil.pt",
        ),
        "DINOv2 (Natural) + Gated-MIL": evaluate_5fold(
            bags_dinov2, GatedAttentionMIL, "DINOv2 (Natural) + Gated-MIL", device, epochs=args.epochs, seed=args.seed,
            save_path=args.save_dir / "dinov2_gated_mil.pt",
        ),
        "Phikon-v2 (Histology) + Gated-MIL": evaluate_5fold(
            bags_phikon_raw, GatedAttentionMIL, "Phikon-v2 (Histology) + Gated-MIL", device, epochs=args.epochs, seed=args.seed,
            save_path=args.save_dir / "phikon_v2_gated_mil.pt",
        ),
        "Phikon-v2 + Macenko + SpatialTransMIL + TME": evaluate_5fold(
            bags_phikon_mac, SpatialTMETransformerMIL, "Phikon-v2 + Macenko + SpatialTransMIL + TME",
            device, multitask=True, epochs=args.epochs, seed=args.seed,
            save_path=args.save_dir / "phikon_v2_spatial_tme_mil.pt",
        ),
    }

    summary = {
        k: {m: v for m, v in r.items() if m not in {"model", "val"}}
        for k, r in results.items()
    }
    args.save_dir.mkdir(parents=True, exist_ok=True)
    with open(args.save_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    best = results["Phikon-v2 + Macenko + SpatialTransMIL + TME"]
    sample_bag = next((b for b in best["val"] if b.get("tissue_gj") is not None), best["val"][0])
    plot_spatial_tme_overlay(best["model"], sample_bag, device, args.fig_dir / "spatial_tme_overlay.png")


if __name__ == "__main__":
    main()
