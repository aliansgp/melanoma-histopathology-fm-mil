"""Download and extract the core PUMA Melanoma Histopathology dataset from Zenodo.

Zenodo record: https://zenodo.org/records/14213079 (DOI: 10.5281/zenodo.14213079)
Core files (~665 MB total):
  - 01_training_dataset_tif_ROIs.zip (~645 MB)
  - 01_training_dataset_geojson_nuclei.zip (~16 MB)
  - 01_training_dataset_geojson_tissue.zip (~3 MB)
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ZENODO_RECORD_ID = "14213079"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

CORE_FILES = {
    "01_training_dataset_tif_ROIs.zip": "rois",
    "01_training_dataset_geojson_nuclei.zip": "geojson_nuclei",
    "01_training_dataset_geojson_tissue.zip": "geojson_tissue",
}
CONTEXT_FILE = "01_training_dataset_tif_context_ROIs.zip"


def md5_file(path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Stream-download a file with resume support if partially downloaded."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    if expected_size and existing == expected_size:
        print(f"[skip] {dest.name} already downloaded ({existing / 1e6:.1f} MB)")
        return

    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    mode = "ab" if existing > 0 else "wb"

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # Already complete
            return
        r.raise_for_status()
        if r.status_code == 200 and existing > 0:
            mode = "wb"
            existing = 0

        total = expected_size or (existing + int(r.headers.get("content-length", 0)))
        with dest.open(mode) as f, tqdm(
            total=total,
            initial=existing,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    """Extract zip archive if target directory is not yet populated."""
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] {out_dir} already extracted")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PUMA Melanoma H&E dataset")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "puma",
        help="Destination directory for archives and extracted files",
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Also download the ~14.1 GB context ROIs archive",
    )
    args = parser.parse_args()

    archives_dir = args.data_dir / "archives"
    target_map = dict(CORE_FILES)
    if args.include_context:
        target_map[CONTEXT_FILE] = "context_rois"

    print(f"Fetching Zenodo metadata for record {ZENODO_RECORD_ID}...")
    resp = requests.get(ZENODO_API_URL, timeout=30)
    resp.raise_for_status()
    files = resp.json().get("files", [])
    by_name = {f["key"]: f for f in files}

    for filename, subdir in target_map.items():
        if filename not in by_name:
            raise RuntimeError(f"Expected file {filename} not found in Zenodo record {ZENODO_RECORD_ID}")
        meta = by_name[filename]
        url = meta["links"]["self"]
        size = meta.get("size")
        checksum = meta.get("checksum", "")

        zip_path = archives_dir / filename
        download_file(url, zip_path, expected_size=size)

        if checksum.startswith("md5:"):
            expected_md5 = checksum.split(":", 1)[1]
            actual_md5 = md5_file(zip_path)
            if actual_md5 != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {filename}: {actual_md5} != {expected_md5}")
            print(f"[ok] {filename} MD5 verified")

        extract_zip(zip_path, args.data_dir / subdir)

    print("\nDone! PUMA dataset is ready in:", args.data_dir)


if __name__ == "__main__":
    main()
