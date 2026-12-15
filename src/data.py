"""Dataset discovery, HuggingFace fallback, tiling, and GeoJSON TME target extraction."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from PIL import Image


def download_puma_hf(dest_dir: Path) -> Path:
    """Download core PUMA files from HuggingFace csmp-hub/puma and unpack puma.parquet."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    print("Downloading core PUMA dataset from HuggingFace (csmp-hub/puma)...")
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(
        snapshot_download(
            repo_id="csmp-hub/puma",
            repo_type="dataset",
            local_dir=str(dest_dir),
            ignore_patterns=["*context*", "*Context*"],
        )
    )
    for zpath in sorted(local_dir.rglob("*.zip")):
        if "context" in zpath.name.lower():
            continue
        out_sub = dest_dir / zpath.stem
        if not (out_sub.exists() and any(out_sub.iterdir())):
            out_sub.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(out_sub)

    pq_path = local_dir / "puma.parquet"
    rois_dir = dest_dir / "rois"
    if pq_path.exists() and not (rois_dir.exists() and any(rois_dir.iterdir())):
        print("Unpacking ROI images from puma.parquet...")
        rois_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(pq_path, columns=["id", "image", "specimen_type"])
        for _, row in df.iterrows():
            rid = str(row["id"])
            if "primary" not in rid.lower() and "metastatic" not in rid.lower():
                rid = f"{row['specimen_type']}_{rid}"
            img_obj = row["image"]
            img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            Image.open(io.BytesIO(img_bytes)).convert("RGB").save(rois_dir / f"{rid}.png")
    return local_dir


def find_puma_files(data_root: Path | None = None) -> list[dict]:
    """Locate PUMA ROI images and match corresponding tissue/nuclei GeoJSONs."""
    search_roots = [data_root] if data_root else []
    search_roots += [
        Path("/kaggle/input"),
        Path("/kaggle/working/data/puma"),
        Path("data/puma"),
        Path("."),
    ]
    img_exts = {".tif", ".tiff", ".png"}

    def scan_images(roots: list[Path]):
        for root in roots:
            if not root.exists():
                continue
            imgs = [
                p
                for p in sorted(root.rglob("*"))
                if p.suffix.lower() in img_exts
                and ("primary" in p.stem.lower() or "metastatic" in p.stem.lower())
                and "context" not in str(p).lower()
            ]
            if imgs:
                return imgs, root
        return [], None

    imgs, active_root = scan_images(search_roots)
    if not imgs:
        fallback = Path("/kaggle/working/data/puma") if Path("/kaggle").exists() else Path("data/puma")
        download_puma_hf(fallback)
        imgs, active_root = scan_images([fallback])

    if not imgs or active_root is None:
        raise FileNotFoundError("Could not locate or download PUMA ROI images.")

    tissue_map, nuclei_map = {}, {}
    for gj in active_root.rglob("*.geojson"):
        if gj.stem.endswith("_tissue"):
            tissue_map[gj.stem[:-7]] = gj
        elif gj.stem.endswith("_nuclei"):
            nuclei_map[gj.stem[:-7]] = gj

    return [
        {
            "path": p,
            "label": 1 if "metastatic" in p.stem.lower() else 0,
            "tissue_gj": tissue_map.get(p.stem),
            "nuclei_gj": nuclei_map.get(p.stem),
        }
        for p in imgs
    ]


def iter_polygons(geom: dict):
    """Yield 2D Nx2 outer rings from Polygon or MultiPolygon GeoJSON geometries."""
    gtype, coords = geom.get("type"), geom.get("coordinates")
    if not coords:
        return
    if gtype == "Polygon":
        yield np.asarray(coords[0], dtype=np.float32)
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                yield np.asarray(poly[0], dtype=np.float32)


def compute_tile_tme_targets(rec: dict, height: int, width: int, grid_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-tile [tumor_fraction, til_density] from PUMA GeoJSONs."""
    th, tw = height // grid_size, width // grid_size
    tumor_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    til_grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    if rec["tissue_gj"] is not None:
        with open(rec["tissue_gj"], "r", encoding="utf-8") as f:
            gj = json.load(f)
        step = 16
        yy, xx = np.mgrid[0:height:step, 0:width:step]
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        tumor_mask = np.zeros(len(pts), dtype=bool)
        for feat in gj.get("features", []):
            cls_name = feat.get("properties", {}).get("classification", {}).get("name", "").lower()
            if "tumor" in cls_name:
                for poly in iter_polygons(feat.get("geometry", {})):
                    if poly.ndim == 2 and len(poly) >= 3:
                        tumor_mask |= MplPath(poly).contains_points(pts)
        tumor_2d = tumor_mask.reshape(yy.shape)
        gh, gw = yy.shape[0] // grid_size, yy.shape[1] // grid_size
        for r in range(grid_size):
            for c in range(grid_size):
                tumor_grid[r, c] = tumor_2d[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw].mean()

    if rec["nuclei_gj"] is not None:
        with open(rec["nuclei_gj"], "r", encoding="utf-8") as f:
            gj = json.load(f)
        for feat in gj.get("features", []):
            cls_name = feat.get("properties", {}).get("classification", {}).get("name", "").lower()
            geom = feat.get("geometry", {})
            if "lymphocyte" in cls_name and geom.get("coordinates"):
                polys = list(iter_polygons(geom))
                pts = (
                    np.vstack([p.reshape(-1, 2) for p in polys])
                    if polys
                    else np.asarray(geom["coordinates"], dtype=np.float32).reshape(-1, 2)
                )
                cx, cy = pts.mean(axis=0)
                r_idx = min(grid_size - 1, max(0, int(cy // th)))
                c_idx = min(grid_size - 1, max(0, int(cx // tw)))
                til_grid[r_idx, c_idx] += 1.0
        til_grid = np.log1p(til_grid) / 5.0

    return tumor_grid, til_grid


def tile_roi_with_tme(
    img_np: np.ndarray, rec: dict, grid_size: int = 4, bg_thresh: float = 235.0
) -> tuple[list[Image.Image], list[tuple[int, int]], np.ndarray]:
    """Slice an ROI into non-overlapping tissue tiles paired with TME targets."""
    height, width, _ = img_np.shape
    th, tw = height // grid_size, width // grid_size
    tumor_grid, til_grid = compute_tile_tme_targets(rec, height, width, grid_size)
    tiles, coords, tme_targets = [], [], []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = img_np[r * th : (r + 1) * th, c * tw : (c + 1) * tw]
            if patch.mean() < bg_thresh:
                tiles.append(Image.fromarray(patch))
                coords.append((r, c))
                tme_targets.append([tumor_grid[r, c], til_grid[r, c]])
    if not tiles:
        tiles.append(Image.fromarray(img_np[:th, :tw]))
        coords.append((0, 0))
        tme_targets.append([tumor_grid[0, 0], til_grid[0, 0]])
    return tiles, coords, np.array(tme_targets, dtype=np.float32)
