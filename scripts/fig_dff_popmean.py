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

--f0 chooses the denominator, which decides what a change between runs means:

  per-run  (default) each run keeps the baseline compute_dff.py gave it. The
           baseline follows the session's drift, so a run where the whole image
           dimmed is divided by a smaller number and its dF/F0 rises even when
           the absolute change did not. Right for comparing activity within a
           run; misleading across runs.
  ref-run  every run is divided by each ROI's mean baseline in --ref-run, so
           all runs share one denominator. A row then shows the absolute
           change in units of the starting baseline, and a dimming session
           falls instead of rising. Right for comparing runs; it carries the
           optical drift into the trace, which is the point.

Neither removes the drift: per-run hides it in the denominator, ref-run shows
it. Read either next to the per-run brightness from fig_mean_per_run.py.
Note that --scope series in compute_dff.py does not give a fixed baseline
either, because maximin is a moving 60 s window whichever scope it runs in;
only --f0 ref-run here holds the denominator still.

--zero sets where the resting level sits on the y axis. Suite2p's maximin
baseline is the minimum of the smoothed trace inside a 60 s window, so every
frame lies above it and a resting dF/F0 floats near +10% rather than 0, by a
different amount in each run. --zero run-p10 subtracts, per run, the 10th
percentile over time of that run's population mean, which puts each run's
resting level at 0 and reads as "percent change, 0 = no change". It shifts the
trace only: the size of each rise is untouched, and the run-to-run difference
in resting level is removed, so use --zero none when that difference is what
you are looking at. (compute_dff.py's --baseline prctile does not do this: its
percentile is of the whole trace, so F0 lands near the trace minimum and the
resting level floats higher still, not lower.)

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
    """The session's condition, from metadata.yaml when it is there.

    The raw file names are not reliable for this: the earliest sessions were
    recorded with every run named cond-baseline and the real condition was
    entered afterwards, which is what metadata.yaml's `condition` holds while
    `file_cond` keeps the name on disk. So read `condition`, and fall back to
    the file names only when there is no metadata yet.
    """
    meta = ds / "raw" / "metadata.yaml"
    if meta.exists():
        conds = re.findall(r"^\s+condition:\s*(\S+)\s*$", meta.read_text(errors="replace"),
                           flags=re.M)
        for c in ("wi", "vehicleip", "dexicm", "noinj"):
            if c in conds:
                return c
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
    ap.add_argument("--f0", choices=("per-run", "ref-run"), default="per-run",
                    help="denominator: each run's own baseline, or each ROI's mean "
                         "baseline in --ref-run (one baseline for every run)")
    ap.add_argument("--ref-run", type=int, default=1)
    ap.add_argument("--zero", choices=("none", "run-p10"), default="none",
                    help="run-p10 subtracts each run's 10th percentile over time, "
                         "so resting sits at 0")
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
        f0 = None
        if a.f0 == "ref-run":
            f0 = np.load(p / "f0.npy", mmap_mode="r")
            rs, re_ = edges[a.ref_run - 1], edges[a.ref_run]
            f0_ref = np.nanmean(np.asarray(f0[:, rs:re_], dtype=np.float64), axis=1)
            f0_ref = np.where(f0_ref > 0, f0_ref, np.nan)[:, None]
        kb = max(1, int(round(a.display_bin_s * fs))) if a.display_bin_s > 0 else 1
        traces, sems = [], []
        for s, e in zip(edges[:-1], edges[1:]):
            x = np.asarray(dff[:, s:e], dtype=np.float32)
            if f0 is not None:   # rebuild dF, then divide by the reference run's F0
                x = x / 100.0 * np.asarray(f0[:, s:e], dtype=np.float32)
                x = x / f0_ref * 100.0
            m = np.nanmean(x, axis=0)                      # mean over ROIs, per frame
            sem = np.nanstd(x, axis=0) / np.sqrt(max(n_roi, 1))
            if kb > 1:
                nb = len(m) // kb
                m = np.nanmean(m[: nb * kb].reshape(nb, kb), axis=1)
                sem = np.nanmean(sem[: nb * kb].reshape(nb, kb), axis=1)
            if a.zero == "run-p10":
                m = m - np.nanpercentile(m, 10)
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
    f0_txt = ("baseline per run" if a.f0 == "per-run"
              else f"one baseline for all runs: each ROI's mean F0 in run {a.ref_run}")
    f0_txt += "   zeroed at each run's 10th percentile" if a.zero == "run-p10" else ""
    fig.suptitle(f"mean dF/F0 over ROIs, per acquisition   {a.dff}   {bin_txt}   {f0_txt}   "
                 f"thin line = run mean, shaded panel = run {a.ref_run}, y shared per "
                 f"{a.share_y}\n"
                 "dF/F0 has F0 in its denominator: read next to the per-run brightness "
                 "(fig_mean_per_run.py), because a falling baseline raises dF/F0 on its own",
                 fontsize=7, x=0.01, ha="left")
    fig.subplots_adjust(hspace=0.35, wspace=0.12)
    a.out.mkdir(parents=True, exist_ok=True)
    tag = ("dff_popmean" + ("" if a.f0 == "per-run" else f"_f0ref{a.ref_run}")
           + ("" if a.zero == "none" else "_zero" + a.zero.replace("-", "")))
    fig.savefig(a.out / f"{tag}.png", dpi=a.dpi, bbox_inches="tight")
    fig.savefig(a.out / f"{tag}.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(a.out / f"{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "cond", "run", "n_rois", "mean_dff0_pct", "sem_over_time"])
        w.writerows(out_rows)
    print(f"{len(rows)} session(s) -> {a.out}/{tag}.png/.pdf and {tag}.csv")
    hdr = f"{'dataset':30} {'cond':>10} " + " ".join(f"{'r'+str(k+1):>7}" for k in range(n_run))
    print("\n" + hdr)
    for r in rows:
        print(f"{r['name']:30} {r['cond']:>10} " +
              " ".join(f"{np.nanmean(t):7.2f}" for t in r["traces"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
