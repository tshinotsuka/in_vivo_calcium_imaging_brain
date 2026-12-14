#!/usr/bin/env python
"""Each ROI coloured by how much its activity changed from a reference run.

For every ROI and every acquisition (run) the script takes a per-run summary
of activity and divides it by the same summary in the reference run (run 1 by
default, the pre-injection baseline). The ROI is then filled on the mean image
with that ratio: red = higher than in the reference run, blue = lower, white =
unchanged. The colour scale is log2, symmetric, from 1/2x to 2x by default.

Rows of the figure (one per measure that is available):

  mean dF/F     time average of the dF/F written by compute_dff.py, in each run
  mean spks/F0  time average of Suite2p's deconvolved spks, divided by the mean
                F0 of the same ROI in the same run. Suite2p's FAQ suggests
                normalising spks by F0; without it, a run in which the whole
                image is brighter would look more active.
  mean dF       time average of the absolute change, dF/F x F0 (the numerator
                of dF/F, in raw fluorescence units). dF/F falls when F0 rises
                even if dF is unchanged; this row shows dF itself.
  F0            mean F0 (the denominator of dF/F) in each run. Shown so that a
                change in brightness can be told apart from a change in
                activity.
  Fneu          mean neuropil signal (Suite2p Fneu.npy) around each ROI. An
                optical gain change (scattering, excitation) raises Fneu as much
                as F0; a change inside the cells raises F0 more than Fneu.

  event rate    events per second in each run from caiman_events.py (CaImAn
                constrained AR(2) OASIS on dF/F), with --events.

--rows chooses which of these to draw, e.g. --rows "mean dF/F,event rate".

Apart from the event rate, no threshold is applied (Suite2p advises against thresholding spks),
so there is no event rate in Hz here. ROIs whose reference value is <= 0 are
drawn grey. All ROIs are drawn (iscell is not applied), as in the rest of the
pipeline.

Outputs (results/roi_ratio/):
  <tag>_ratio_map.png/.pdf   the maps
  <tag>_ratio.csv            per ROI and run: value and ratio for every measure
  <tag>_ratio.json           settings and per-run summary

Example
-------
    python scripts/fig_roi_ratio_map.py $WS/20261204_sub-sk70_ses-02 \
        --spks $WS/20261204_sub-sk70_ses-02/work/s2p_series/<spks folder>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def per_run_mean(x, edges):
    return np.stack([np.nanmean(x[:, s:e], axis=1) for s, e in zip(edges[:-1], edges[1:])], 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--dff", default="dff_acquisition_maximin_r0.7",
                    help="folder under work/<run>/ written by compute_dff.py")
    ap.add_argument("--spks", type=Path,
                    help="spks.npy or the folder holding it (from run_suite2p_spikes.py); "
                         "omit to skip the spks row")
    ap.add_argument("--events", type=Path,
                    help="caiman_events.py output folder (with rate.npy) for the event-rate row")
    ap.add_argument("--rows", help='comma-separated row names to draw, e.g. "mean dF/F,event rate"')
    ap.add_argument("--ref-run", type=int, default=1, help="reference acquisition (1-based)")
    ap.add_argument("--max-fold", type=float, default=2.0,
                    help="colour scale runs from 1/max-fold to max-fold")
    ap.add_argument("--no-f0", action="store_true", help="omit the dF, F0 and Fneu rows")
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--out", type=Path, help="default <dataset>/results/roi_ratio")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args(argv)

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    ddir = s2p / a.dff
    meta = json.loads((ddir / "dff.json").read_text())
    edges = np.asarray(meta["acquisition_edges"], dtype=int)
    n_run = len(edges) - 1
    ref = a.ref_run - 1
    if not 0 <= ref < n_run:
        raise SystemExit(f"--ref-run {a.ref_run}: dataset has {n_run} acquisitions")

    dff = np.load(ddir / "dff.npy", mmap_mode="r")
    f0 = np.load(ddir / "f0.npy", mmap_mode="r")
    N = dff.shape[0]
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    if len(stat) != N:
        raise SystemExit(f"stat.npy has {len(stat)} ROIs, dff.npy has {N}")
    ops = {}
    for cand in ("ops.npy", "reg_outputs.npy"):
        if (plane / cand).exists():
            ops.update(np.load(plane / cand, allow_pickle=True).item())
    img = np.asarray(ops["meanImg"], dtype=float)
    ly, lx = img.shape

    measures = {"mean dF/F": per_run_mean(dff, edges)}
    f0_run = per_run_mean(f0, edges)
    if a.spks:
        sp = a.spks / "spks.npy" if a.spks.is_dir() else a.spks
        spks = np.load(sp, mmap_mode="r")
        if spks.shape != dff.shape:
            raise SystemExit(f"spks {spks.shape} and dff {dff.shape} differ in shape")
        measures["mean spks/F0"] = per_run_mean(spks, edges) / np.where(f0_run > 0, f0_run, np.nan)
    if not a.no_f0:
        dF = np.stack([np.nanmean(np.asarray(dff[:, s_:e_]) / 100.0 * np.asarray(f0[:, s_:e_]), axis=1)
                       for s_, e_ in zip(edges[:-1], edges[1:])], 1)
        measures["mean dF"] = dF
        measures["F0"] = f0_run
        if (plane / "Fneu.npy").exists():
            measures["Fneu"] = per_run_mean(np.load(plane / "Fneu.npy", mmap_mode="r"), edges)

    if a.events:
        rate = np.load(a.events / "rate.npy")
        if rate.shape != (N, n_run):
            raise SystemExit(f"rate.npy {rate.shape}, expected {(N, n_run)}")
        measures["event rate"] = rate
    if a.rows:
        want = [x.strip() for x in a.rows.split(",")]
        missing = [w for w in want if w not in measures]
        if missing:
            raise SystemExit(f"--rows: {missing} not available; have {list(measures)}")
        measures = {w: measures[w] for w in want}

    ratios = {}
    for name, v in measures.items():
        base = v[:, [ref]]
        ratios[name] = np.where(base > 0, v / np.where(base > 0, base, 1.0), np.nan)

    # --- per-run summary ----------------------------------------------------
    summary = {}
    for name, r in ratios.items():
        rows = []
        print(f"\n{name}: ratio to run {a.ref_run} ({N} ROIs)")
        print(f"{'run':>3} {'median':>8} {'% up':>6} {'% down':>7} {'n valid':>8}")
        for k in range(n_run):
            x = r[:, k][np.isfinite(r[:, k])]
            med = float(np.median(x)) if x.size else float("nan")
            up = float((x > 1).mean() * 100) if x.size else float("nan")
            down = float((x < 1).mean() * 100) if x.size else float("nan")
            rows.append({"run": k + 1, "median_ratio": med, "pct_up": up,
                         "pct_down": down, "n_valid": int(x.size)})
            print(f"{k + 1:>3} {med:8.3f} {up:6.1f} {down:7.1f} {x.size:8d}")
        summary[name] = rows

    # --- ROI pixel lists (overlapping pixels dropped, as in the Suite2p GUI) ---
    pix = []
    for s in stat:
        keep = ~s["overlap"] if "overlap" in s else np.ones(len(s["ypix"]), bool)
        pix.append((s["ypix"][keep], s["xpix"][keep]))

    lo_hi = np.percentile(img, [1, 99.7])
    gray = np.clip((img - lo_hi[0]) / (lo_hi[1] - lo_hi[0]), 0, 1)
    lim = np.log2(a.max_fold)
    norm = Normalize(-lim, lim)
    cmap = plt.get_cmap("RdBu_r")

    def overlay(r):
        rgb = np.repeat(gray[..., None], 3, axis=2) * 0.8
        for (yp, xp), v in zip(pix, r):
            c = np.array([0.6, 0.6, 0.6]) if not np.isfinite(v) or v <= 0 else \
                np.array(cmap(norm(np.log2(v)))[:3])
            rgb[yp, xp] = (1 - a.alpha) * rgb[yp, xp] + a.alpha * c
        return rgb

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8,
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    names = list(ratios)
    cols = [k for k in range(n_run) if k != ref]
    fig, axes = plt.subplots(len(names), len(cols), squeeze=False,
                             figsize=(2.3 * len(cols) + 0.9, 2.45 * len(names) + 0.5))
    for i, name in enumerate(names):
        for j, k in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(overlay(ratios[name][:, k]), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            sm = summary[name][k]
            ax.set_title(f"run {k + 1} / run {a.ref_run}\nmedian x{sm['median_ratio']:.2f}, "
                         f"{sm['pct_up']:.0f}% up / {sm['pct_down']:.0f}% down", fontsize=7)
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
    sm_ = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm_, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01)
    ticks = np.log2([1 / a.max_fold, 1 / np.sqrt(a.max_fold), 1, np.sqrt(a.max_fold), a.max_fold])
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"x{2 ** t:.2g}" for t in ticks])
    cb.set_label(f"ratio to run {a.ref_run} (log scale; grey = reference <= 0)")
    fig.suptitle(f"{a.dataset.name}   {N} ROIs   {a.dff}   reference run {a.ref_run}   "
                 "no threshold, all ROIs", fontsize=8, x=0.01, ha="left")

    out = a.out or (a.dataset / "results" / "roi_ratio")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dff}_ref{a.ref_run}" + ("_" + "-".join(
        m.replace(" ", "").replace("/", "") for m in measures) if a.rows else "")
    fig.savefig(out / f"{tag}_ratio_map.png", dpi=a.dpi, bbox_inches="tight")
    fig.savefig(out / f"{tag}_ratio_map.pdf", bbox_inches="tight")
    plt.close(fig)

    with open(out / f"{tag}_ratio.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["roi", "med_y", "med_x", "run"]
        for name in names:
            hdr += [f"{name} value", f"{name} ratio"]
        w.writerow(hdr)
        for n_, s in enumerate(stat):
            for k in range(n_run):
                row = [n_, int(s["med"][0]), int(s["med"][1]), k + 1]
                for name in names:
                    row += [f"{measures[name][n_, k]:.6g}", f"{ratios[name][n_, k]:.6g}"]
                w.writerow(row)
    (out / f"{tag}_ratio.json").write_text(json.dumps({
        "dataset": str(a.dataset), "dff": a.dff, "dff_meta": {k: meta[k] for k in
            ("scope", "baseline", "neucoeff", "win_baseline_s") if k in meta},
        "spks": str(a.spks) if a.spks else None, "ref_run": a.ref_run,
        "max_fold": a.max_fold, "threshold": "none", "rois": "all (iscell not applied)",
        "summary": summary}, indent=2))
    print(f"\nwrote {out}/{tag}_ratio_map.png/.pdf, _ratio.csv, _ratio.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
