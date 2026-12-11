"""Draw every Suite2p ROI with its fluorescence trace, a few ROIs per PNG page.

Each page shows:
  left   the mean image with all ROIs faintly outlined; the ROIs of this page
         are drawn in colour with their number, so you can see where they are
  right  one row per ROI: a crop of the mean image around the ROI (outline in
         the same colour), then F (colour) and Fneu (grey) over the whole
         recording, with acquisition boundaries and, if available, the
         significant events from run_event_auc shaded

Nothing is recomputed: F, Fneu, stat and the mean image come straight from
Suite2p, and events come from results/event_auc/events.csv.

Usage:
    python scripts/roi_trace_pages.py <dataset_dir> [--run s2p_series]
        [--per-page 10] [--trace-source raw|denoised]
        [--tmin 0 --tmax 0]   # seconds; 0 = whole recording
        [--out <dir>]         # default: <dataset>/results/roi_pages

    --denoised-tif  optional: also plot the trace taken from a denoised,
                    registered movie (TIFF or folder of TIFFs in run order),
                    averaged inside each ROI, in black under F.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = plt.get_cmap("tab10").colors


def outline(stat_i, Ly, Lx):
    m = np.zeros((Ly, Lx), bool)
    m[stat_i["ypix"], stat_i["xpix"]] = True
    return m


def read_denoised_traces(path, stat, Ly, Lx, chunk=500):
    """Mean of a denoised movie inside each ROI, frame by frame."""
    import tifffile
    p = Path(path)
    files = sorted(p.glob("*.tif")) if p.is_dir() else [p]
    idx = [(s["ypix"] * Lx + s["xpix"]) for s in stat]
    out = []
    for f in files:
        with tifffile.TiffFile(f) as t:
            n = len(t.pages)
            for c in range(0, n, chunk):
                block = np.stack([t.pages[i].asarray() for i in range(c, min(c + chunk, n))])
                block = block.reshape(len(block), -1).astype(np.float32)
                out.append(np.stack([block[:, ix].mean(1) for ix in idx], axis=1))
        print(f"  read {f.name} ({n} frames)")
    return np.concatenate(out).T


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--per-page", type=int, default=10)
    ap.add_argument("--tmin", type=float, default=0.0)
    ap.add_argument("--tmax", type=float, default=0.0)
    ap.add_argument("--fs", type=float, help="frame rate (default: series_run_record.json or ops)")
    ap.add_argument("--denoised-tif", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    out = a.out or a.dataset / "results" / "roi_pages"
    out.mkdir(parents=True, exist_ok=True)

    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    F = np.load(plane / "F.npy")
    Fneu = np.load(plane / "Fneu.npy")
    iscell = np.load(plane / "iscell.npy")[:, 0].astype(bool)
    Ly, Lx = ops["Ly"], ops["Lx"]
    img = ops.get("meanImg")
    fs = a.fs
    rec = s2p / "series_run_record.json"
    if fs is None and rec.is_file():
        r = json.loads(rec.read_text())
        fs = r.get("fs") or r.get("metadata", {}).get("fs")
    fs = float(fs or ops.get("fs"))
    fpf = np.asarray(ops.get("frames_per_file", [F.shape[1]]))
    edges = np.concatenate([[0], np.cumsum(fpf)]) / fs
    names = []
    ledger = s2p / "frame_ledger.csv"
    if ledger.is_file():
        import csv
        with open(ledger) as fh:
            for row in csv.DictReader(fh):
                n = next((row[k] for k in row if "file" in k.lower()), "")
                c = n.split("_cond-")[1].split("_")[0] if "_cond-" in n else ""
                r_ = n.split("_run-")[1][:2] if "_run-" in n else ""
                names.append(f"{c} {r_}".strip())

    events = None
    ev_csv = a.dataset / "results" / "event_auc" / "events.csv"
    if ev_csv.is_file():
        import pandas as pd
        events = pd.read_csv(ev_csv)

    D = read_denoised_traces(a.denoised_tif, stat, Ly, Lx) if a.denoised_tif else None
    if D is not None and D.shape[1] != F.shape[1]:
        print(f"WARNING: denoised movie has {D.shape[1]} frames, F has {F.shape[1]}; "
              "denoised trace drawn up to the shorter length")

    t = np.arange(F.shape[1]) / fs
    t0 = a.tmin
    t1 = a.tmax if a.tmax > 0 else t[-1]
    sel = (t >= t0) & (t <= t1)
    lo, hi = np.percentile(img, [1, 99.7])
    half = 20                                      # crop half-width, px

    # all outlines once
    all_edge = np.zeros((Ly, Lx), bool)
    for s in stat:
        m = outline(s, Ly, Lx)
        all_edge |= m & ~np.pad(m, 1)[2:, 1:-1] | m & ~np.pad(m, 1)[:-2, 1:-1] \
            | m & ~np.pad(m, 1)[1:-1, 2:] | m & ~np.pad(m, 1)[1:-1, :-2]

    n = len(stat)
    pages = range(0, n, a.per_page)
    for p_i, start in enumerate(pages):
        ids = list(range(start, min(start + a.per_page, n)))
        rows = len(ids)
        fig = plt.figure(figsize=(18, 1.25 * rows + 1.2))
        gs = fig.add_gridspec(rows, 3, width_ratios=[6, 1, 11], wspace=0.08, hspace=0.25,
                              left=0.02, right=0.99, top=0.95, bottom=0.05)
        axm = fig.add_subplot(gs[:, 0])
        axm.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ov = np.zeros((Ly, Lx, 4))
        ov[all_edge] = (1, 1, 1, 0.25)
        axm.imshow(ov)
        for k, i in enumerate(ids):
            c = COLORS[k % 10]
            axm.contour(outline(stat[i], Ly, Lx), levels=[0.5], colors=[c], linewidths=1.2)
            y, x = stat[i]["med"]
            axm.text(x + 8, y, str(i), color=c, fontsize=9, fontweight="bold", va="center")
        axm.set_title(f"{a.dataset.name}   ROIs {ids[0]}-{ids[-1]} of {n}  "
                      f"(page {p_i + 1}/{len(pages)})", fontsize=10, loc="left")
        axm.set_axis_off()

        for k, i in enumerate(ids):
            c = COLORS[k % 10]
            y, x = (int(v) for v in stat[i]["med"])
            y0, x0 = max(0, y - half), max(0, x - half)
            crop = img[y0:y + half, x0:x + half]
            axc = fig.add_subplot(gs[k, 1])
            axc.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
            axc.contour(outline(stat[i], Ly, Lx)[y0:y + half, x0:x + half], levels=[0.5],
                        colors=[c], linewidths=1)
            axc.set_xticks([]); axc.set_yticks([])
            axc.set_ylabel(f"{i}{'' if iscell[i] else ' (rej)'}", color=c, fontsize=9,
                           rotation=0, ha="right", va="center")

            ax = fig.add_subplot(gs[k, 2])
            if events is not None:
                e = events[events["roi"] == i + 1]
                for on, off in zip(e["onset_frame"], e["offset_frame"]):
                    if off / fs >= t0 and on / fs <= t1:
                        ax.axvspan(on / fs, off / fs, color=c, alpha=0.15, lw=0)
            ax.plot(t[sel], Fneu[i, sel], color="0.6", lw=0.4)
            ax.plot(t[sel], F[i, sel], color=c, lw=0.5)
            if D is not None:
                m = min(D.shape[1], F.shape[1])
                s2 = sel[:m]
                ax.plot(t[:m][s2], D[i, :m][s2], color="k", lw=0.5)
            for b in edges[1:-1]:
                if t0 <= b <= t1:
                    ax.axvline(b, color="k", lw=0.6, ls=":")
            ax.set_xlim(t0, t1)
            ax.tick_params(labelsize=7)
            if k == 0 and names:
                for j, nm in enumerate(names):
                    mid = 0.5 * (edges[j] + edges[j + 1])
                    if t0 <= mid <= t1:
                        ax.text(mid, 1.02, nm, transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", fontsize=8)
            if k < rows - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("time (s)", fontsize=8)
        legend = "colour = F, grey = Fneu" + (", black = denoised" if D is not None else "") \
            + (", shading = significant events" if events is not None else "") \
            + ", dotted = acquisition boundary, (rej) = not accepted by the classifier"
        fig.text(0.99, 0.005, legend, ha="right", fontsize=8)
        f = out / f"roi_page_{p_i + 1:03d}.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        print("wrote", f)
    print(f"{len(pages)} page(s) in {out}")


if __name__ == "__main__":
    main()
