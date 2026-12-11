"""Sort all Suite2p ROIs of one dataset with Rastermap and draw the sorted activity.

Input activity (all ROIs, neuropil not subtracted, as in the main analysis):
    x = (F - m_k) / m_k   for each acquisition k, with m_k the ROI's median F
                          in that acquisition
This removes the brightness offset between acquisitions (which would
otherwise dominate the sort) but keeps changes in transient size. It is a
display normalisation, not the analysis baseline (run_event_auc uses maximin).
Time is averaged into bins (--time-bin frames) before Rastermap.

Outputs in <dataset>/results/rastermap/:
    rastermap.png       sorted activity (top) with acquisition boundaries,
                        significant events in the same order (middle),
                        population mean (bottom)
    rastermap_map.png   mean image with ROIs coloured by their Rastermap position
    rastermap_sort.csv  roi (0-based), position, embedding, iscell
    rastermap.json      settings and Rastermap parameters

With --spks, the deconvolved activity (summed per time bin) is used instead,
and outputs go to results/rastermap_spks/.

Usage:
    python scripts/run_rastermap.py <dataset_dir> [--run s2p_series] [--spks <plane dir>]
        [--time-bin 10] [--locality 0.5] [--time-lag 5] [--n-clusters auto]
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--fs", type=float)
    ap.add_argument("--time-bin", type=int, default=10,
                    help="frames per time bin (10 at 30 Hz = 0.33 s)")
    ap.add_argument("--locality", type=float, default=0.5,
                    help="0 = global sort, 1 = local / sequence finding")
    ap.add_argument("--time-lag", type=int, default=5,
                    help="time_lag_window in bins (cross-correlation lags)")
    ap.add_argument("--n-clusters", default="auto",
                    help="'auto' = none below 200 ROIs (sort single ROIs), else 50")
    ap.add_argument("--spks", type=Path,
                    help="use deconvolved activity instead of F: a spks.npy file or the plane "
                         "folder that holds it (e.g. from run_suite2p_spikes.py)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    from rastermap import Rastermap

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    out = a.out or a.dataset / "results" / ("rastermap_spks" if a.spks else "rastermap")
    out.mkdir(parents=True, exist_ok=True)

    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    F = np.load(plane / "F.npy").astype(np.float32)
    iscell = np.load(plane / "iscell.npy")[:, 0].astype(bool)
    fs = float(a.fs or ops.get("fs"))
    fpf = np.asarray(ops["frames_per_file"])
    edges = np.concatenate([[0], np.cumsum(fpf)])
    N, T = F.shape

    names = []
    ledger = s2p / "frame_ledger.csv"
    if ledger.is_file():
        with open(ledger) as fh:
            for row in csv.DictReader(fh):
                f = next((row[k] for k in row if "file" in k.lower()), "")
                c = f.split("_cond-")[1].split("_")[0] if "_cond-" in f else "?"
                r = f.split("_run-")[1][:2] if "_run-" in f else "?"
                names.append(f"{c}-{r}")
    if len(names) != len(fpf):
        names = [f"acq {i + 1}" for i in range(len(fpf))]

    tb = max(1, a.time_bin)
    nb = T // tb
    if a.spks:
        sp = a.spks / "spks.npy" if a.spks.is_dir() else a.spks
        S = np.load(sp).astype(np.float32)
        if S.shape != F.shape:
            raise SystemExit(f"{sp}: shape {S.shape} does not match F {F.shape}")
        Xb = S[:, : nb * tb].reshape(N, nb, tb).sum(axis=2)   # deconvolved activity per bin
        source = f"deconvolved ({sp})"
    else:
        # per-acquisition median normalisation, then time bins
        X = np.empty_like(F)
        for s, e in zip(edges[:-1], edges[1:]):
            m = np.median(F[:, s:e], axis=1, keepdims=True)
            X[:, s:e] = (F[:, s:e] - m) / np.maximum(m, 1e-3)
        Xb = X[:, : nb * tb].reshape(N, nb, tb).mean(axis=2)
        source = "(F - median per acquisition) / median, neuropil not subtracted"
    t_b = (np.arange(nb) + 0.5) * tb / fs

    if a.n_clusters == "auto":
        n_clusters = None if N < 200 else 50
    else:
        n_clusters = None if a.n_clusters.lower() in ("none", "0") else int(a.n_clusters)
    n_pcs = int(min(200, N - 1, nb - 1))
    params = dict(n_clusters=n_clusters, n_PCs=n_pcs, locality=a.locality,
                  time_lag_window=a.time_lag, grid_upsample=0 if n_clusters is None else 10)
    print(f"{N} ROIs, {nb} time bins of {tb / fs:.2f} s; Rastermap {params}")
    model = Rastermap(**params).fit(Xb)
    isort = np.asarray(model.isort)
    emb = np.asarray(model.embedding).ravel()

    # ---- sorted raster, events, population mean ----
    Z = (Xb - Xb.mean(1, keepdims=True)) / (Xb.std(1, keepdims=True) + 1e-6)
    ev = None
    ev_csv = a.dataset / "results" / "event_auc" / "events.csv"
    if ev_csv.is_file():
        import pandas as pd
        e = pd.read_csv(ev_csv)
        ev = np.zeros((N, nb), np.float32)
        for roi, on, off in zip(e["roi"] - 1, e["onset_frame"] // tb, e["offset_frame"] // tb):
            if 0 <= roi < N:
                ev[roi, on:min(off + 1, nb)] = 1
    rows = 3 if ev is not None else 2
    hr = [5, 5, 1.2][:rows] if ev is not None else [5, 1.2]
    fig, axs = plt.subplots(rows, 1, figsize=(16, 9), sharex=True,
                            gridspec_kw=dict(height_ratios=hr, hspace=0.08))
    ext = [0, t_b[-1], N, 0]
    im = axs[0].imshow(Z[isort], aspect="auto", cmap="gray_r", vmin=0, vmax=2.5,
                       extent=ext, interpolation="nearest")
    axs[0].set_ylabel("ROIs, Rastermap order")
    axs[0].set_title(f"\n{a.dataset.name}   {N} ROIs (all), activity = "
                     f"{'deconvolved (OASIS)' if a.spks else '(F - median per acquisition) / median'}, "
                     f"z-scored per ROI, {tb / fs:.2f} s bins", fontsize=10, loc="left")
    if ev is not None:
        axs[1].imshow(ev[isort], aspect="auto", cmap="Greys", vmin=0, vmax=1,
                      extent=ext, interpolation="nearest")
        axs[1].set_ylabel("significant events")
    axs[-1].plot(t_b, Xb.mean(0) * (1 if a.spks else 100), color="k", lw=0.6)
    axs[-1].set_ylabel("mean (a.u.)" if a.spks else "mean %")
    axs[-1].set_xlabel("time (s)")
    for ax in axs:
        for b in edges[1:-1] / fs:
            ax.axvline(b, color="tab:red", lw=0.8)
    for j, nm in enumerate(names):
        axs[0].text(0.5 * (edges[j] + edges[j + 1]) / fs, 1.005, nm, ha="center", va="bottom",
                    transform=axs[0].get_xaxis_transform(), fontsize=9)
    fig.colorbar(im, ax=axs[0], fraction=0.015, pad=0.005, label="z")
    fig.savefig(out / "rastermap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ---- spatial map coloured by sort position ----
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
        "n_rois": N, "time_bin_frames": tb, "fs": fs, "rastermap": params,
        "activity": source,
    }, indent=2))
    print(f"wrote rastermap.png, rastermap_map.png, rastermap_sort.csv, rastermap.json in {out}")


if __name__ == "__main__":
    main()
