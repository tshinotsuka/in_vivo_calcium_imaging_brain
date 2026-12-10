"""Check whether each ROI shows the same cell in every acquisition.

For each acquisition, the script averages the registered movie (data.bin,
read in chunks). It then cuts a square patch around every ROI centre and
correlates that patch with the same patch in the reference acquisition.

A stable imaging plane keeps the local pattern of cells and processes, so
the correlation stays high. A change of plane (z drift, swelling) changes
the pattern, so the correlation falls even when brightness alone changes.

Usage:
    python scripts/roi_stability.py <dataset_dir> [<dataset_dir> ...]
        [--run s2p_series] [--half 15] [--threshold 0.7] [--ref 1]

Outputs, per dataset, in <dataset_dir>/work/<run>/:
    roi_stability.csv   one row per ROI, one column per acquisition
    roi_stability.json  summary and settings
"""

import argparse
import json
from pathlib import Path

import numpy as np


def mean_per_acquisition(plane, chunk=500):
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    Ly, Lx, nf = ops["Ly"], ops["Lx"], ops["nframes"]
    mov = np.memmap(plane / "data.bin", dtype=np.int16, mode="r",
                    shape=(nf, Ly, Lx))
    fpf = np.asarray(ops["frames_per_file"], dtype=int)
    if fpf.sum() != nf:
        raise SystemExit(f"frames_per_file sums to {fpf.sum()}, "
                         f"but the movie has {nf} frames")
    edges = np.concatenate([[0], np.cumsum(fpf)])
    means = []
    for a, b in zip(edges[:-1], edges[1:]):
        acc = np.zeros((Ly, Lx), np.float64)
        for c in range(a, b, chunk):
            acc += mov[c:min(c + chunk, b)].astype(np.float64).sum(axis=0)
        means.append(acc / (b - a))
        print(f"  acquisition {len(means)}: frames {a}..{b - 1} averaged")
    return means


def patch_correlation(means, stat, half, ref):
    Ly, Lx = means[0].shape
    r = np.full((len(stat), len(means)), np.nan)
    for i, s in enumerate(stat):
        y, x = int(s["med"][0]), int(s["med"][1])
        if y < half or x < half or y >= Ly - half or x >= Lx - half:
            continue
        sl = (slice(y - half, y + half + 1), slice(x - half, x + half + 1))
        base = means[ref][sl].ravel()
        for k, m in enumerate(means):
            r[i, k] = np.corrcoef(base, m[sl].ravel())[0, 1]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--half", type=int, default=15,
                    help="half-width of the patch in px (15 -> 31 x 31)")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--ref", type=int, default=1,
                    help="reference acquisition, counted from 1")
    a = ap.parse_args()

    for ds in a.datasets:
        out = ds / "work" / a.run
        plane = out / "suite2p" / "plane0"
        print(f"\n== {ds.name}")
        stat = np.load(plane / "stat.npy", allow_pickle=True)
        means = mean_per_acquisition(plane)
        r = patch_correlation(means, stat, a.half, a.ref - 1)
        ok = ~np.isnan(r[:, 0])
        keep = ok & np.all(r >= a.threshold, axis=1)

        print(f"ROIs used {ok.sum()}/{len(stat)} "
              f"(ROIs within {a.half} px of the edge are skipped)")
        print(f"acq  median_r  frac_r>={a.threshold}")
        summary = []
        for k in range(r.shape[1]):
            c = r[ok, k]
            med, frac = float(np.median(c)), float(np.mean(c >= a.threshold))
            summary.append({"acquisition": k + 1, "median_r": med,
                            "frac_above": frac})
            print(f"{k + 1:3d}  {med:8.3f}  {frac:10.2f}")
        print(f"stable in all acquisitions: {keep.sum()}/{ok.sum()}")

        header = "roi," + ",".join(f"r_acq{k + 1}" for k in range(r.shape[1]))
        rows = np.column_stack([np.arange(len(stat)), r])
        np.savetxt(out / "roi_stability.csv", rows, delimiter=",",
                   header=header, comments="", fmt=["%d"] + ["%.4f"] * r.shape[1])
        (out / "roi_stability.json").write_text(json.dumps({
            "settings": {"half_px": a.half, "threshold": a.threshold,
                         "reference_acquisition": a.ref},
            "n_rois": int(len(stat)), "n_used": int(ok.sum()),
            "n_stable_all": int(keep.sum()),
            "per_acquisition": summary,
        }, indent=2))
        print(f"wrote {out / 'roi_stability.csv'} and .json")


if __name__ == "__main__":
    main()
