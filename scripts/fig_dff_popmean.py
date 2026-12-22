#!/usr/bin/env python
"""Population mean dF/F0 over time, one panel per acquisition.

Each panel holds the mean over ROIs of dF/F0 against time within one
acquisition (run). Panels of one session sit side by side, so the runs of a
session are read left to right, and sessions are stacked, so a mouse's two
sessions and different mice are read top to bottom. Rows are ordered by mouse,
which puts a mouse's saline and water sessions next to each other.

The mean is over every ROI (iscell is not applied), matching the rest of the
pipeline. The trace is dF/F0 from compute_dff.py with nothing filtered; for
display only, frames are averaged into bins of --display-bin-s seconds,
because a 30 Hz trace has far more frames than the panel has pixels. The bin
width is written on the figure. A thin line marks each run's own mean.

By default every panel of one session shares a y axis, so the runs of a
session are comparable, and each session gets its own range. --share-y all
puts every session on one range instead; --share-y none lets each panel
choose. The reference run is shaded.

dF/F0 has F0 in its denominator and F0 drifts over a session, so a rising row
can be a falling baseline rather than rising activity: read this next to the
per-run brightness from fig_mean_per_run.py.

Outputs <out>/dff_popmean.png/.pdf and dff_popmean.csv (one row per run with
the mean, its standard error over ROIs, and the number of ROIs).

Example
-------
    python scripts/fig_dff_popmean.py $WS/2026*_sub-*
    python scripts/fig_dff_popmean.py $WS/2026*_sub-* --display-bin-s 5 --share-y all
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COND_COLOR = {"vehicleip": "#2166ac", "wi": "#b2182b", "baseline": "0.4"}


def cond_of(ds: Path) -> str:
    if list(ds.glob("raw/*cond-wi_*")):
        return "wi"
    if list(ds.glob("raw/*cond-vehicleip_*")):
        return "vehicleip"
    return "baseline"


def mouse_of(name: str) -> str:
    m = re.search(r"sub-([^_]+)", name)
    return m.group(1) if m else name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--dff", default="dff_acquisition_maximin_r0.7")
    ap.add_argument("--display-bin-s", type=float, default=1.0,
                    help="average frames into bins of this many seconds; 0 = every frame")
    ap.add_argument("--share-y", choices=("session", "all", "none"), default="session")
    ap.add_argument("--ref-run", type=int, default=1)
    ap.add_argument("--sem", action="store_true",
                    help="shade the standard error over ROIs around the mean")
    ap.add_argument("--out", type=Path, default=Path("results/dff_popmean"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)

    rows, skipped = [], []
    for ds in a.datasets:
        p = ds / "work" / a.run / a.dff
        if not (p / "dff.npy").exists():
            skipped.append(ds.name)
            continue
        meta = json.loads((p / "dff.json").read_text())
        fs = float(meta["fs"])
        edges = np.asarray(meta["acquisition_edges"], dtype=int)
        dff = np.load(p / "dff.npy", mmap_mode="r")
        n_roi = dff.shape[0]
        kb = max(1, int(round(a.display_bin_s * fs))) if a.display_bin_s > 0 else 1
        traces, sems = [], []
        for s, e in zip(edges[:-1], edges[1:]):
            x = np.asarray(dff[:, s:e], dtype=np.float32)
            m = np.nanmean(x, axis=0)                      # mean over ROIs, per frame
            sem = np.nanstd(x, axis=0) / np.sqrt(max(n_roi, 1))
            if kb > 1:
                nb = len(m) // kb
                m = np.nanmean(m[: nb * kb].reshape(nb, kb), axis=1)
                sem = np.nanmean(sem[: nb * kb].reshape(nb, kb), axis=1)
            traces.append(m)
            sems.append(sem)
        rows.append({"name": ds.name, "mouse": mouse_of(ds.name), "cond": cond_of(ds),
                     "traces": traces, "sems": sems, "fs": fs, "kb": kb, "n_roi": n_roi})
    if not rows:
        raise SystemExit("no dataset had dff.npy" + (f"; skipped {skipped}" if skipped else ""))
    if skipped:
        print(f"skipped (no dF/F0 yet): {', '.join(skipped)}")
    rows.sort(key=lambda r: (r["mouse"], r["name"]))

    n_run = max(len(r["traces"]) for r in rows)
    kb = rows[0]["kb"]
    fs = rows[0]["fs"]
    bin_txt = f"display bins {kb / fs:.2f} s" if kb > 1 else "every frame"

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8,
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    fig, axes = plt.subplots(len(rows), n_run, squeeze=False, sharex=True,
                             figsize=(1.9 * n_run + 1.6, 1.25 * len(rows) + 1.0))
    if a.share_y == "all":
        lo = min(float(np.nanmin(t)) for r in rows for t in r["traces"])
        hi = max(float(np.nanmax(t)) for r in rows for t in r["traces"])
    out_rows = []
    for i, r in enumerate(rows):
        c = COND_COLOR[r["cond"]]
        if a.share_y == "session":
            lo = min(float(np.nanmin(t)) for t in r["traces"])
            hi = max(float(np.nanmax(t)) for t in r["traces"])
        for k in range(n_run):
            ax = axes[i, k]
            if k >= len(r["traces"]):
                ax.axis("off")
                continue
            m, sem = r["traces"][k], r["sems"][k]
            t = (np.arange(len(m)) + 0.5) * kb / r["fs"]
            if k == a.ref_run - 1:
                ax.set_facecolor("0.95")
            if a.sem:
                ax.fill_between(t, m - sem, m + sem, color=c, alpha=0.25, lw=0)
            ax.plot(t, m, lw=0.5, color=c)
            ax.axhline(float(np.nanmean(m)), color="k", lw=0.6, zorder=3)
            if a.share_y != "none":
                ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
            ax.tick_params(labelsize=6, labelleft=(k == 0))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(f"run {k + 1}", fontsize=8)
            if k == 0:
                ax.set_ylabel(f"{r['name'].split('_', 1)[1]}\n{r['cond']}  {r['n_roi']} ROIs",
                              fontsize=6.5, rotation=0, ha="right", va="center",
                              labelpad=4, color=c)
            out_rows.append([r["name"], r["cond"], k + 1, r["n_roi"],
                             float(np.nanmean(m)),
                             float(np.nanstd(m) / np.sqrt(max(len(m), 1)))])
    for k in range(n_run):
        axes[-1, k].set_xlabel("time in run (s)", fontsize=7)
    fig.suptitle(f"mean dF/F0 over ROIs, per acquisition   {a.dff}   {bin_txt}   "
                 f"thin line = run mean, shaded panel = run {a.ref_run}, y shared per "
                 f"{a.share_y}\n"
                 "dF/F0 has F0 in its denominator: read next to the per-run brightness "
                 "(fig_mean_per_run.py), because a falling baseline raises dF/F0 on its own",
                 fontsize=7, x=0.01, ha="left")
    fig.subplots_adjust(hspace=0.35, wspace=0.12)
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "dff_popmean.png", dpi=a.dpi, bbox_inches="tight")
    fig.savefig(a.out / "dff_popmean.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(a.out / "dff_popmean.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "cond", "run", "n_rois", "mean_dff0_pct", "sem_over_time"])
        w.writerows(out_rows)
    print(f"{len(rows)} session(s) -> {a.out}/dff_popmean.png/.pdf and dff_popmean.csv")
    hdr = f"{'dataset':30} {'cond':>10} " + " ".join(f"{'r'+str(k+1):>7}" for k in range(n_run))
    print("\n" + hdr)
    for r in rows:
        print(f"{r['name']:30} {r['cond']:>10} " +
              " ".join(f"{np.nanmean(t):7.2f}" for t in r["traces"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
