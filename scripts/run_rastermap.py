"""Rastermap on Suite2p deconvolved activity, following the Rastermap README.

Steps, as in the README example (github.com/MouseLand/rastermap):
    spks = zscore(spks, axis=1)
    model = Rastermap(n_PCs=200, n_clusters=100, locality=0.75, time_lag_window=5).fit(spks)
    isort = model.isort
    X_embedding = zscore(utils.bin1d(spks[isort], bin_size=25, axis=0), axis=1)
    imshow(X_embedding, vmin=0, vmax=1.5, cmap="gray_r")

Departures from the README, all because one mouse has ~100-300 ROIs, not thousands:
    n_PCs       min(200, n_ROIs - 1)   (cannot exceed the number of ROIs)
    n_clusters  None when there are fewer than 200 ROIs (each ROI sorted on its
                own; clustering 100 clusters out of ~150 ROIs is not meaningful),
                otherwise 100 as in the README
    display     every ROI on its own row (--bin-size 1); the README averages
                25 neurons per row, which suits thousands of neurons
    time_bin    10 frames (Rastermap's own parameter): our 30 Hz single-plane
                data is ~10x the rate of the README's ~3 Hz recordings, where
                time_lag_window=5 bins spans ~1.7 s; the display uses the same bins
Every value used is written to rastermap.json.

Input: spks.npy from Suite2p deconvolution (all ROIs, iscell is not applied).

Outputs in <dataset>/results/rastermap/:
    rastermap.png       X_embedding over the whole recording, acquisition boundaries marked
    rastermap_map.png   mean image with ROIs coloured by Rastermap position
    rastermap_sort.csv  roi (0-based), position, embedding, iscell
    rastermap.json      parameters

Usage:
    python scripts/run_rastermap.py <dataset_dir> --spks <plane folder with spks.npy>
        [--run s2p_series] [--bin-size 1]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import zscore


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--spks", type=Path, required=True,
                    help="spks.npy or the plane folder that holds it")
    ap.add_argument("--run", default="s2p_series", help="Suite2p series folder for stat/ops")
    ap.add_argument("--bin-size", type=int, default=1,
                    help="ROIs per row of the display; 1 = every ROI on its own row "
                         "(README uses 25 for thousands of neurons)")
    ap.add_argument("--time-bin", type=int, default=10,
                    help="Rastermap's own time_bin (frames averaged before sorting); 10 at "
                         "30 Hz gives ~3 Hz, the rate of the README's example recordings")
    ap.add_argument("--fs", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from rastermap import Rastermap, utils

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    out = a.out or a.dataset / "results" / "rastermap"
    out.mkdir(parents=True, exist_ok=True)

    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    iscell = np.load(plane / "iscell.npy")[:, 0].astype(bool)
    sp = a.spks / "spks.npy" if a.spks.is_dir() else a.spks
    spks = np.load(sp).astype("float32")
    N, T = spks.shape
    if N != len(stat):
        raise SystemExit(f"{sp}: {N} ROIs, stat.npy has {len(stat)}")
    fs = float(a.fs or ops.get("fs"))
    edges = np.concatenate([[0], np.cumsum(ops["frames_per_file"])])

    names = []
    ledger = s2p / "frame_ledger.csv"
    if ledger.is_file():
        with open(ledger) as fh:
            for row in csv.DictReader(fh):
                f = next((row[k] for k in row if "file" in k.lower()), "")
                c = f.split("_cond-")[1].split("_")[0] if "_cond-" in f else "?"
                r = f.split("_run-")[1][:2] if "_run-" in f else "?"
                names.append(f"{c}-{r}")
    if len(names) != len(edges) - 1:
        names = [f"acq {i + 1}" for i in range(len(edges) - 1)]

    # README steps
    spks = zscore(spks, axis=1)
    spks = np.nan_to_num(spks)                     # an all-zero ROI gives NaN after zscore
    params = dict(n_PCs=int(min(200, N - 1)),
                  n_clusters=None if N < 200 else 100,
                  locality=0.75, time_lag_window=5, time_bin=a.time_bin)
    print(f"{N} ROIs x {T} frames; Rastermap {params}")
    model = Rastermap(**params).fit(spks)
    isort = np.asarray(model.isort)
    emb = np.asarray(model.embedding).ravel()
    bs = max(1, a.bin_size)
    X_embedding = (spks[isort] if bs == 1
                   else zscore(utils.bin1d(spks[isort], bin_size=bs, axis=0), axis=1))
    # display in the same time bins Rastermap sorted on (54000 frames cannot be
    # drawn one per pixel; without this, imshow skips most frames)
    tb = max(1, a.time_bin)
    nt = X_embedding.shape[1] // tb
    X_embedding = X_embedding[:, : nt * tb].reshape(X_embedding.shape[0], nt, tb).mean(axis=2)

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.imshow(X_embedding, vmin=0, vmax=1.5, cmap="gray_r", aspect="auto",
              extent=[0, nt * tb / fs, X_embedding.shape[0], 0], interpolation="antialiased")
    for b in edges[1:-1] / fs:
        ax.axvline(b, color="tab:red", lw=0.8)
    for j, nm in enumerate(names):
        ax.text(0.5 * (edges[j] + edges[j + 1]) / fs, 1.005, nm, ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("ROIs, Rastermap order" if bs == 1 else f"ROI bins ({bs} ROIs each), Rastermap order")
    ax.set_title(f"{a.dataset.name}   {N} ROIs, Suite2p spks, zscore, Rastermap "
                 f"(locality 0.75, time_lag_window 5, time_bin {a.time_bin} = {a.time_bin / fs:.2f} s)", fontsize=10, loc="left", pad=18)
    fig.savefig(out / "rastermap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    pos = np.empty(N)
    pos[isort] = np.arange(N)
    img = ops.get("meanImg")
    Ly, Lx = ops["Ly"], ops["Lx"]
    rgba = np.zeros((Ly, Lx, 4))
    cmap = plt.get_cmap("turbo")
    for i, s in enumerate(stat):
        rgba[s["ypix"], s["xpix"]] = (*cmap(pos[i] / max(N - 1, 1))[:3], 0.75)
    fig, ax = plt.subplots(figsize=(8, 8))
    lo, hi = np.percentile(img, [1, 99.7])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    ax.imshow(rgba)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, N - 1))
    fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02, label="Rastermap position (top = 0)")
    ax.set_axis_off()
    ax.set_title(f"{a.dataset.name}: ROIs coloured by Rastermap order", fontsize=10)
    fig.savefig(out / "rastermap_map.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    with open(out / "rastermap_sort.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["roi", "position", "embedding", "iscell"])
        for i in range(N):
            w.writerow([i, int(pos[i]), f"{emb[i]:.4f}", int(iscell[i])])
    (out / "rastermap.json").write_text(json.dumps({
        "spks": str(sp), "n_rois": N, "n_frames": T, "fs": fs,
        "preprocessing": "scipy.stats.zscore(spks, axis=1)",
        "rastermap": params, "X_embedding_bin_size": bs, "display_time_bin_frames": tb,
    }, indent=2))
    print(f"wrote rastermap.png, rastermap_map.png, rastermap_sort.csv, rastermap.json in {out}")


if __name__ == "__main__":
    main()
