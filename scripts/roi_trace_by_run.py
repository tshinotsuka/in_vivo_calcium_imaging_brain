"""One PNG per ROI: its trace in every acquisition, stacked top to bottom.

Each row is one acquisition (baseline, wi-01, ...), drawn on its own 0..5 min
time axis so transients are readable. All rows share one y range, so a change
in baseline brightness between acquisitions is visible. Next to each row is
the ROI as it looks in that acquisition's mean image, to check that the same
cell is in view.

Rows show F (colour) and Fneu (grey) straight from Suite2p, with significant
events from results/event_auc/events.csv shaded. Nothing is recomputed.

The per-acquisition mean images are computed once from data.bin (read in
chunks) and cached in work/<run>/mean_per_acq.npy.

Usage:
    python scripts/roi_trace_by_run.py <dataset_dir> [--rois 0 1 2 3 4]
        [--run s2p_series] [--out <dir>]   # default: <dataset>/results/roi_by_run
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def mean_per_acq(plane, ops, cache, chunk=500):
    if cache.is_file():
        return np.load(cache)
    Ly, Lx, nf = ops["Ly"], ops["Lx"], ops["nframes"]
    mov = np.memmap(plane / "data.bin", dtype=np.int16, mode="r", shape=(nf, Ly, Lx))
    edges = np.concatenate([[0], np.cumsum(ops["frames_per_file"])])
    means = []
    for a, b in zip(edges[:-1], edges[1:]):
        acc = np.zeros((Ly, Lx))
        for c in range(a, b, chunk):
            acc += mov[c:min(c + chunk, b)].astype(np.float64).sum(0)
        means.append(acc / (b - a))
        print(f"  mean image of acquisition {len(means)} done")
    means = np.stack(means).astype(np.float32)
    np.save(cache, means)
    return means


def acq_names(ledger, n):
    names = []
    if ledger.is_file():
        with open(ledger) as fh:
            for row in csv.DictReader(fh):
                f = next((row[k] for k in row if "file" in k.lower()), "")
                c = f.split("_cond-")[1].split("_")[0] if "_cond-" in f else "?"
                r = f.split("_run-")[1][:2] if "_run-" in f else "?"
                names.append(f"{c}-{r}")
    return names if len(names) == n else [f"acq {i + 1}" for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--rois", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--fs", type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    out = a.out or a.dataset / "results" / "roi_by_run"
    out.mkdir(parents=True, exist_ok=True)

    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    F, Fneu = np.load(plane / "F.npy"), np.load(plane / "Fneu.npy")
    iscell = np.load(plane / "iscell.npy")[:, 0].astype(bool)
    fs = float(a.fs or ops.get("fs"))
    fpf = np.asarray(ops["frames_per_file"])
    edges = np.concatenate([[0], np.cumsum(fpf)])
    names = acq_names(s2p / "frame_ledger.csv", len(fpf))
    means = mean_per_acq(plane, ops, s2p / "mean_per_acq.npy")
    Ly, Lx = ops["Ly"], ops["Lx"]

    ev = None
    ev_csv = a.dataset / "results" / "event_auc" / "events.csv"
    if ev_csv.is_file():
        import pandas as pd
        ev = pd.read_csv(ev_csv)

    half = 20
    lo, hi = np.percentile(means, [1, 99.7])
    for i in a.rois:
        if i >= len(stat):
            print(f"ROI {i}: out of range (0..{len(stat) - 1})")
            continue
        m = np.zeros((Ly, Lx), bool)
        m[stat[i]["ypix"], stat[i]["xpix"]] = True
        y, x = (int(v) for v in stat[i]["med"])
        y0, x0 = max(0, y - half), max(0, x - half)
        ymin = min(F[i].min(), Fneu[i].min())
        ymax = F[i].max()
        pad = 0.05 * (ymax - ymin)

        n = len(fpf)
        fig = plt.figure(figsize=(16, 1.6 * n + 0.8))
        gs = fig.add_gridspec(n, 2, width_ratios=[1, 12], wspace=0.12, hspace=0.3,
                              left=0.08, right=0.99, top=0.94, bottom=0.06)
        for r in range(n):
            s, e = edges[r], edges[r + 1]
            t = np.arange(e - s) / fs
            axc = fig.add_subplot(gs[r, 0])
            axc.imshow(means[r][y0:y + half, x0:x + half], cmap="gray", vmin=lo, vmax=hi)
            axc.contour(m[y0:y + half, x0:x + half], levels=[0.5], colors="tab:orange",
                        linewidths=0.8)
            axc.set_xticks([]); axc.set_yticks([])
            axc.set_ylabel(names[r], rotation=0, ha="right", va="center", fontsize=10)

            ax = fig.add_subplot(gs[r, 1])
            if ev is not None:
                er = ev[(ev["roi"] == i + 1) & (ev["onset_frame"] >= s) & (ev["onset_frame"] < e)]
                for on, off in zip(er["onset_frame"], er["offset_frame"]):
                    ax.axvspan((on - s) / fs, (min(off, e) - s) / fs,
                               color="tab:orange", alpha=0.18, lw=0)
                ax.text(1.0, 1.02, f"{len(er)} events", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=8)
            ax.plot(t, Fneu[i, s:e], color="0.6", lw=0.4)
            ax.plot(t, F[i, s:e], color="tab:blue", lw=0.5)
            ax.set_xlim(0, t[-1])
            ax.set_ylim(ymin - pad, ymax + pad)
            ax.tick_params(labelsize=8)
            if r < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time within acquisition (s)", fontsize=9)
        fig.suptitle(f"{a.dataset.name}   ROI {i}{'' if iscell[i] else '  (not accepted by classifier)'}"
                     "   blue = F, grey = Fneu, shading = significant events, same y range in all rows",
                     x=0.08, ha="left", fontsize=10)
        f = out / f"roi_{i:03d}_by_run.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        print("wrote", f)


if __name__ == "__main__":
    main()
