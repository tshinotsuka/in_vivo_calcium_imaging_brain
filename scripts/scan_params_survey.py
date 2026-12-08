"""List the scan settings of every dataset from its metadata.yaml.

Compares galvo and resonant imaging without reading any TIFF. All values come
from raw/metadata.yaml, which generate_metadata.py writes with the ScanImage
reader in in_vivo_water_imaging_brain (src/metadata/scanimage_meta.py). This
script only reads that index and derives the field of view and the area
imaged per second.

Usage:
    python scripts/scan_params_survey.py <modality_dir> [--out scan_params.csv]

<modality_dir> holds the dataset folders, for example
/mnt/nas/tshino/projects/2026_aqp4ko_water_intoxication/2photon
"""

import argparse
import csv
import re
from pathlib import Path

import yaml


def image_size(v):
    """Return (width, height) in px from a list, a dict or a '512x512' string."""
    if v is None:
        return None, None
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return int(v[0]), int(v[1])
    if isinstance(v, dict):
        w = v.get("x") or v.get("width")
        h = v.get("y") or v.get("height")
        return (int(w), int(h)) if w and h else (None, None)
    nums = re.findall(r"\d+", str(v))
    return (int(nums[0]), int(nums[1])) if len(nums) >= 2 else (None, None)


def read_row(meta_path):
    md = yaml.safe_load(meta_path.read_text()) or {}
    im = md.get("imaging") or {}
    acq = im.get("acquisition") or {}
    w, h = image_size(acq.get("image_size_px"))
    um = acq.get("pixel_size_um")
    fr = acq.get("frame_rate_hz")
    row = {
        "scanner": im.get("scanner_type"),
        "frame_rate_hz": fr,
        "width_px": w, "height_px": h,
        "zoom": acq.get("zoom"),
        "um_per_px": um,
        "fov_x_um": None, "fov_y_um": None,
        "mm2_per_s": None,
        "genotype": (md.get("subject") or {}).get("genotype"),
    }
    if um and w and h:
        row["fov_x_um"] = round(float(um) * w, 1)
        row["fov_y_um"] = round(float(um) * h, 1)
        if fr:
            row["mm2_per_s"] = round(row["fov_x_um"] * row["fov_y_um"] / 1e6 * float(fr), 3)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("modality_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("scan_params.csv"))
    a = ap.parse_args()

    cols = ["dataset", "scanner", "frame_rate_hz", "width_px", "height_px", "zoom",
            "um_per_px", "fov_x_um", "fov_y_um", "mm2_per_s", "genotype"]
    rows, missing = [], []
    for ds in sorted(p for p in a.modality_dir.iterdir() if p.is_dir()):
        meta = ds / "raw" / "metadata.yaml"
        if not meta.is_file():
            missing.append(ds.name)
            continue
        rows.append({"dataset": ds.name, **read_row(meta)})

    w = [28, 9, 9, 6, 6, 5, 8, 8, 8, 8, 8]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else ("-" if v is None else str(v))
    print("  ".join(c[:n].ljust(n) for c, n in zip(cols, w)))
    for r in rows:
        print("  ".join(fmt(r[c])[:n].ljust(n) for c, n in zip(cols, w)))
    if missing:
        print("\nno raw/metadata.yaml (run generate_metadata.py first):")
        for m in missing:
            print("  ", m)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
