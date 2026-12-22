#!/usr/bin/env python
"""Mean dF/F0 per acquisition, one row per session, runs across.

Each row is one session and each column one acquisition (run), so runs of the
same session are read left to right and different sessions, including the two
sessions of one mouse, are read top to bottom. Rows are ordered by mouse, so a
mouse's saline and water sessions sit next to each other.

Per run the figure shows the spread over ROIs of that ROI's mean dF/F0 in that
run: a box (quartiles) with whiskers at the 5th and 95th percentile, and the
median as a line across the row for reference. dF/F0 comes from compute_dff.py
and is not filtered.

--relative divides every ROI by its own value in the reference run, so the row
shows the change rather than the level. Use it to compare sessions whose dF/F0
levels differ; use the default to see the levels themselves.

A caution the figure prints on itself: dF/F0 has F0 in the denominator, and F0
changes over a session (fig_mean_per_run.py measures it). A row that rises may
be a baseline that fell rather than activity that rose, so read this figure
next to the brightness table.

Outputs <out>/dff_per_run.png/.pdf and dff_per_run.csv (session, run, n_rois,
mean, median, q1, q3, p5, p95).

Example
-------
    python scripts/fig_dff_per_run.py $WS/2026*_sub-*
    python scripts/fig_dff_per_run.py $WS/2026*_sub-* --relative --out /tmp/fig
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
    ap.add_argument("--ref-run", type=int, default=1)
    ap.add_argument("--relative", action="store_true",
                    help="divide each ROI by its value in the reference run")
    ap.add_argument("--out", type=Path, default=Path("results/dff_per_run"))
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)

    rows, skipped = [], []
    for ds in a.datasets:
        p = ds / "work" / a.run / a.dff
        if not (p / "dff.npy").exists():
            skipped.append(ds.name)
            continue
        meta = json.loads((p / "dff.json").read_text())
        edges = np.asarray(meta["acquisition_edges"], dtype=int)
        dff = np.load(p / "dff.npy", mmap_mode="r")
        per = np.stack([np.nanmean(np.asarray(dff[:, s:e]), axis=1)
                        for s, e in zip(edges[:-1], edges[1:])], axis=1)   # ROI x run
        if a.relative:
            base = per[:, [a.ref_run - 1]]
            per = np.where(base > 0, per / np.where(base > 0, base, np.nan), np.nan)
        rows.append({"name": ds.name, "mouse": mouse_of(ds.name),
                     "cond": cond_of(ds), "per": per})
    if not rows:
        raise SystemExit("no dataset had dff.npy" + (f"; skipped {skipped}" if skipped else ""))
    if skipped:
        print(f"skipped (no dF/F0 yet): {', '.join(skipped)}")
    rows.sort(key=lambda r: (r["mouse"], r["name"]))

    n_run = max(r["per"].shape[1] for r in rows)
    unit = "x run %d" % a.ref_run if a.relative else "% dF/F0"

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8,
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False,
                             figsize=(1.15 * n_run + 2.2, 1.15 * len(rows) + 0.9))
    axes = axes[:, 0]
    out_rows = []
    for ax, r in zip(axes, rows):
        per, c = r["per"], COND_COLOR[r["cond"]]
        data = [per[:, k][np.isfinite(per[:, k])] for k in range(per.shape[1])]
        bp = ax.boxplot(data, positions=range(1, len(data) + 1), widths=0.6,
                        whis=(5, 95), showfliers=False, patch_artist=True,
                        medianprops=dict(color="k", lw=1.2))
        for box in bp["boxes"]:
            box.set(facecolor=c, alpha=0.35, edgecolor=c, lw=0.8)
        for part in ("whiskers", "caps"):
            for w in bp[part]:
                w.set(color=c, lw=0.8)
        ref = np.nanmedian(per[:, a.ref_run - 1])
        ax.axhline(ref, color="0.6", lw=0.6, ls="--", zorder=0)
        ax.set_ylabel(f"{r['name'].split('_', 1)[1]}\n{r['cond']}", fontsize=6.5, rotation=0,
                      ha="right", va="center", labelpad=4, color=c)
        ax.tick_params(labelsize=6.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for k, col in enumerate(data):
            out_rows.append([r["name"], r["cond"], k + 1, len(col),
                             float(np.mean(col)), float(np.median(col)),
                             *[float(np.percentile(col, q)) for q in (25, 75, 5, 95)]])
        ax.set_xlim(0.4, n_run + 0.6)
    axes[-1].set_xticks(range(1, n_run + 1))
    axes[-1].set_xticks(range(1, n_run + 1))
    axes[-1].set_xticklabels([f"run {k}" for k in range(1, n_run + 1)])
    fig.suptitle(f"mean dF/F0 per acquisition, per ROI   {a.dff}   box = quartiles, "
                 f"whiskers 5-95%, dashed = run {a.ref_run} median   unit: {unit}\n"
                 "dF/F0 has F0 in its denominator: read next to the per-run brightness "
                 "(fig_mean_per_run.py), because a falling baseline raises dF/F0 on its own",
                 fontsize=7, x=0.01, ha="left")
    a.out.mkdir(parents=True, exist_ok=True)
    tag = "dff_per_run" + ("_relative" if a.relative else "")
    fig.savefig(a.out / f"{tag}.png", dpi=a.dpi, bbox_inches="tight")
    fig.savefig(a.out / f"{tag}.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(a.out / f"{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "cond", "run", "n_rois", "mean", "median", "q1", "q3", "p5", "p95"])
        w.writerows(out_rows)
    print(f"{len(rows)} session(s) -> {a.out}/{tag}.png/.pdf and {tag}.csv")
    hdr = f"{'dataset':30} {'cond':>10} " + " ".join(f"{'r'+str(k+1):>7}" for k in range(n_run))
    print("\n" + hdr)
    for r in rows:
        print(f"{r['name']:30} {r['cond']:>10} " +
              " ".join(f"{np.nanmean(r['per'][:, k]):7.2f}" for k in range(r["per"].shape[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
