"""Population dF/F figure panels: a heatmap of all ROIs and stacked example traces.

Two panels, each written as its own file (assembled later in Illustrator):
  <out>_heatmap.png/.pdf   all ROIs x time, dF/F (%), colour scale fixed
                           (default 0..80 %), acquisition boundaries marked
  <out>_traces.png/.pdf    example ROIs stacked, with scale bars
                           (time and dF/F %), drawn at the same time range

Input is the dF/F written by compute_dff.py (dff.npy, percent). The dF/F
itself is not filtered. For display only, frames are averaged into
non-overlapping time bins (--display-bin-s, default 1 s): a 30 min, 30 Hz
recording has 54000 frames, far more than the figure has pixels, and single
30 Hz frames are dominated by shot noise. The bin width is printed on both
panels and written to <out>_panels.json. --display-bin-s 0 draws every frame.

ROI order:
  --sort index       stat.npy order (default)
  --sort rastermap   order from results/rastermap/rastermap_sort.csv

Usage:
    python scripts/fig_dff_heatmap.py <dataset_dir>
        [--dff dff_acquisition_maximin_r0.7] [--run s2p_series]
        [--sort index|rastermap] [--vmax 80]
        [--tmin 0 --tmax 0]            # seconds, 0 = whole recording
        [--traces 50] [--trace-rois 3 17 42 ...]
        [--bar-s 200] [--bar-dff 100]  # scale bar lengths
        [--out <prefix>]               # default <dataset>/results/fig_dff/<dff>
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

CMAP = LinearSegmentedColormap.from_list(
    "dff_teal", ["#ffffff", "#bfe3e4", "#3fa7a8", "#0f6664", "#000000"])
TRACE_COLOR = "#2aa7c9"


def load_order(dataset, n, how):
    if how == "index":
        return np.arange(n)
    f = dataset / "results" / "rastermap" / "rastermap_sort.csv"
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    pos = np.array([int(r["position"]) for r in sorted(rows, key=lambda r: int(r["roi"]))])
    if len(pos) != n:
        raise SystemExit(f"{f}: {len(pos)} ROIs, dF/F has {n}")
    return np.argsort(pos)


def save(fig, prefix, tag):
    for ext in ("png", "pdf"):
        fig.savefig(f"{prefix}_{tag}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {prefix}_{tag}.png and .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--dff", default="dff_acquisition_maximin_r0.7")
    ap.add_argument("--sort", choices=("index", "rastermap"), default="index")
    ap.add_argument("--vmax", type=float, default=80.0)
    ap.add_argument("--tmin", type=float, default=0.0)
    ap.add_argument("--tmax", type=float, default=0.0)
    ap.add_argument("--traces", type=int, default=50, help="number of example ROIs")
    ap.add_argument("--trace-rois", type=int, nargs="+", help="explicit example ROIs (0-based)")
    ap.add_argument("--display-bin-s", type=float, default=1.0,
                    help="average frames into bins of this many seconds for display; 0 = none")
    ap.add_argument("--step-dff", type=float,
                    help="vertical spacing between stacked traces in %% dF/F (default: --bar-dff)")
    ap.add_argument("--bar-s", type=float, default=200.0)
    ap.add_argument("--bar-dff", type=float, default=100.0)
    ap.add_argument("--out")
    a = ap.parse_args()

    s2p = a.dataset / "work" / a.run
    ddir = s2p / a.dff
    dff = np.load(ddir / "dff.npy")
    meta = json.loads((ddir / "dff.json").read_text())
    fs = float(meta["fs"])
    edges = np.asarray(meta["acquisition_edges"]) / fs
    N, T = dff.shape
    order = load_order(a.dataset, N, a.sort)
    k_bin = max(1, int(round(a.display_bin_s * fs))) if a.display_bin_s > 0 else 1
    if k_bin > 1:                                  # display bins, NaN-aware
        nb = T // k_bin
        dff = np.nanmean(dff[:, : nb * k_bin].reshape(N, nb, k_bin), axis=2)
        t = (np.arange(nb) + 0.5) * k_bin / fs
    else:
        t = np.arange(T) / fs
    t0, t1 = a.tmin, (a.tmax if a.tmax > 0 else t[-1])
    sel = (t >= t0) & (t <= t1)
    bin_txt = f"display bins {k_bin / fs:.2f} s" if k_bin > 1 else "every frame"

    prefix = Path(a.out) if a.out else a.dataset / "results" / "fig_dff" / a.dff
    prefix.parent.mkdir(parents=True, exist_ok=True)
    label = (f"{a.dataset.name}  |  {a.dff}  |  {N} ROIs, sort={a.sort}  |  "
             f"neucoeff {meta['neucoeff']:g}, F0 {meta['baseline']} per {meta['scope']}  |  {bin_txt}")

    # ---- heatmap ----
    fig, ax = plt.subplots(figsize=(4.5, 5.5))
    im = ax.imshow(np.nan_to_num(dff[order][:, sel]), aspect="auto", cmap=CMAP,
                   vmin=0, vmax=a.vmax, extent=[t0, t1, N, 0], interpolation="antialiased",
                   rasterized=True)
    for b in edges[1:-1]:
        if t0 < b < t1:
            ax.axvline(b, color="k", lw=0.5, ls=":")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ROI #")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.12)
    cb.set_label("% ΔF/F")
    cb.set_ticks([0, a.vmax])
    ax.set_title(label, fontsize=5, loc="left")
    save(fig, prefix, "heatmap")

    # ---- stacked traces ----
    rois = a.trace_rois if a.trace_rois else list(order[: min(a.traces, N)])
    k = len(rois)
    step = a.step_dff if a.step_dff else a.bar_dff   # spacing between traces
    fig, ax = plt.subplots(figsize=(3.2, max(3.0, 0.11 * k + 1)))
    for j, i in enumerate(rois):
        y = np.nan_to_num(dff[i, sel])
        ax.plot(t[sel], y - j * step, color=TRACE_COLOR, lw=0.4)
    ax.set_xlim(t0, t1)
    ax.set_ylim(-(k - 1) * step - step, step * 1.5)
    ax.set_axis_off()
    # scale bars, bottom left: time (black), dF/F (trace colour)
    yb = -(k - 1) * step - 0.8 * step
    ax.plot([t0, t0 + a.bar_s], [yb, yb], color="k", lw=1.5, solid_capstyle="butt")
    ax.text(t0 + a.bar_s / 2, yb - 0.15 * step, f"{a.bar_s:g} s", ha="center", va="top", fontsize=7)
    xd = t1 - 0.02 * (t1 - t0)
    ax.plot([xd, xd], [yb, yb + a.bar_dff], color=TRACE_COLOR, lw=1.5, solid_capstyle="butt")
    ax.text(xd - 0.01 * (t1 - t0), yb + a.bar_dff / 2, f"{a.bar_dff:g}% ΔF/F",
            ha="right", va="center", fontsize=7)
    ax.set_title(f"{bin_txt}  |  ROIs: {', '.join(str(r) for r in rois[:12])}{' ...' if k > 12 else ''}",
                 fontsize=5, loc="left")
    save(fig, prefix, "traces")

    (Path(f"{prefix}_panels.json")).write_text(json.dumps({
        "dataset": str(a.dataset), "dff": a.dff, "dff_settings": {k_: meta[k_] for k_ in
            ("scope", "baseline", "win_baseline_s", "neucoeff")},
        "sort": a.sort, "vmax_pct": a.vmax, "time_range_s": [t0, t1],
        "trace_rois": [int(r) for r in rois], "scale_bars": {"s": a.bar_s, "dff_pct": a.bar_dff},
        "trace_step_dff_pct": step,
        "filtering": "none on dF/F; display only: mean over non-overlapping bins of "
                     f"{k_bin} frames ({k_bin / fs:.3f} s)" if k_bin > 1 else "none",
    }, indent=2))


if __name__ == "__main__":
    main()
