"""Write Suite2p's registered movie (data.bin) as one TIFF per acquisition.

DeepCAD-RT reads a folder of TIFFs. This writes the registered functional
channel, split at the acquisition boundaries in ops["frames_per_file"], as
int16 TIFFs named after the acquisitions in frame_ledger.csv (or acq01..).
Frames are copied unchanged; nothing is filtered or rescaled.

Usage:
    python scripts/export_registered_tif.py <dataset_dir> [--run s2p_series]
        [--out <dir>]   # default: <dataset>/work/registered_tif
        [--acq 1 2]     # only these acquisitions (1-based); default all
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--acq", type=int, nargs="+")
    ap.add_argument("--chunk", type=int, default=500)
    a = ap.parse_args()

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    out = a.out or a.dataset / "work" / "registered_tif"
    out.mkdir(parents=True, exist_ok=True)

    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    Ly, Lx, nf = ops["Ly"], ops["Lx"], ops["nframes"]
    mov = np.memmap(plane / "data.bin", dtype=np.int16, mode="r", shape=(nf, Ly, Lx))
    fpf = np.asarray(ops["frames_per_file"])
    edges = np.concatenate([[0], np.cumsum(fpf)])
    if edges[-1] != nf:
        raise SystemExit(f"frames_per_file sums to {edges[-1]}, data.bin has {nf} frames")

    names = []
    ledger = s2p / "frame_ledger.csv"
    if ledger.is_file():
        with open(ledger) as fh:
            for row in csv.DictReader(fh):
                f = next((row[k] for k in row if "file" in k.lower()), "")
                names.append(Path(f).stem)
    if len(names) != len(fpf):
        names = [f"acq{k + 1:02d}" for k in range(len(fpf))]

    todo = a.acq or list(range(1, len(fpf) + 1))
    for k in todo:
        s, e = edges[k - 1], edges[k]
        f = out / f"{k:02d}_{names[k - 1]}_registered.tif"
        # one series: pages are streamed from data.bin, never the whole run in memory
        pages = (np.asarray(mov[i]) for i in range(s, e))
        with tifffile.TiffWriter(f, bigtiff=True) as w:
            w.write(pages, shape=(int(e - s), int(Ly), int(Lx)), dtype=np.int16)
        print(f"wrote {f.name}  frames {s}..{e - 1}  ({e - s} x {Ly} x {Lx}, int16)")


if __name__ == "__main__":
    main()
