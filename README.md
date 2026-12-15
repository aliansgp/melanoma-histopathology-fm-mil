# Dermatopathology Foundation Model & Spatial MIL Benchmark (PUMA Melanoma H&E)

Reproducible PyTorch benchmark evaluating computational pathology foundation models, Macenko H&E stain normalization, and 2D-Spatial Transformer Multiple Instance Learning (MIL) with auxiliary Tumor Microenvironment (TME / TIL) supervision on the PUMA Melanoma Histopathology dataset (`Zenodo 14213079` / `csmp-hub/puma`).

## Architecture

![Model Architecture](docs/figures/architecture.png)

*(Editable source: [`docs/architecture.drawio`](docs/architecture.drawio))*

## 5-Fold Cross-Validation Results (Kaggle GPU, 205 Melanoma ROIs)

| Model | AUROC (5-fold) | Accuracy | Macro-F1 | Held-out TIL-r |
| :--- | :---: | :---: | :---: | :---: |
| `ResNet-50` (ImageNet) + `GatedAttentionMIL` | `0.938 ± 0.013` | `0.830` | `0.827` | - |
| `DINOv2 ViT-B/14` (Natural) + `GatedAttentionMIL` | `0.955 ± 0.027` | `0.777` | `0.763` | - |
| `owkin/phikon-v2` (Histology) + `GatedAttentionMIL` | **`0.963 ± 0.021`** | **`0.869`** | **`0.869`** | - |
| `owkin/phikon-v2` + Macenko + `SpatialTMETransformerMIL` | `0.938 ± 0.039` | `0.811` | `0.807` | `0.431` |

### Key Empirical Findings
1. Histology-pretrained foundation models transfer well: `Phikon-v2` (pre-trained on 460M histology tiles) improves Macro-F1 by +4.2% over `ResNet-50` and +10.6% over natural-image `DINOv2`.
2. Macenko SVD on stain-diverse foundation models: because `Phikon-v2` was already pre-trained across diverse un-normalized cohorts, applying Macenko normalization on every ROI slightly distorted subtle melanin and eosin cues.
3. TME and TIL spatial grounding: adding an auxiliary per-tile tumor-fraction and lymphocyte-density head yields 0.431 Pearson correlation on held-out ROIs and localizes immune-rich stroma regions in attention and TIL overlays.

## Visual Results

### Spatial Attention & Predicted TIL Density vs. Ground-Truth GeoJSON
![Spatial Attention and TIL Overlay](docs/figures/spatial_tme_overlay.png)

### Macenko H&E Stain Normalization
![Macenko Stain Normalization](docs/figures/stain_norm_comparison.png)

## Project Structure

```text
├── docs/
│   ├── architecture.drawio              # Draw.io architecture diagram
│   └── figures/                         # Architecture, overlay, and stain-norm PNGs
├── src/
│   ├── data.py                          # HuggingFace csmp-hub/puma loader, GeoJSON TME targets, tiling
│   ├── stain_norm.py                    # Pure-NumPy Macenko (2009) H&E normalizer
│   ├── features.py                      # Frozen feature extraction (timm & owkin/phikon-v2)
│   ├── models.py                        # GatedAttentionMIL & SpatialTMETransformerMIL
│   ├── train.py                         # 5-fold stratified CV & checkpoint saving
│   └── visualize.py                     # Stain norm & spatial attention/TIL overlays
├── weights/                             # Saved best-fold .pt checkpoints & results_summary.json
├── download_puma.py                     # Standalone Zenodo 14213079 downloader
├── run_benchmark.py                     # Modular CLI entrypoint
├── kaggle_puma_dermatopathology_fm.ipynb # Self-contained Kaggle notebook
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python run_benchmark.py --epochs 20 --save-dir weights
```

## Limitations & Next Steps
- ROI-level vs. gigapixel WSI: PUMA provides pre-selected `1024×1024` ROIs; scaling to full clinical WSIs requires tissue segmentation and thousands of tiles per slide.
- External cohort validation: the next step is evaluating cross-cohort generalization on Kriegsmann et al. (129k skin H&E tiles) or TCGA-SKCM.
- Multimodal alignment: extending the spatial aggregator to align H&E embeddings with pathology reports and spatial omics (following `CONCH` and `SPACE-MEL`).
