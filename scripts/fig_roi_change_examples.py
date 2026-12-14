#!/usr/bin/env python
"""Traces of representative ROIs whose activity went down, up, or stayed.

Each ROI gets one change score: the mean of a per-run activity measure over
the comparison runs (--post, default every run after the reference) divided
by the same measure in the reference run (--ref-run, default 1), on a log2
scale. Three groups are taken (--select side, the default):

  decreased   among ROIs with ratio < 1, the --k ROIs around the median ratio
  unchanged   the --k ROIs whose ratio is closest to 1
  increased   among ROIs with ratio > 1, the --k ROIs around the median ratio

so "decreased" is a typical ROI that went down and "increased" a typical ROI
that went up, whatever the session-wide shift. If fewer than --k ROIs went
up (or down), only those are drawn and the count is printed. The group is set
by the direction of the ratio alone; no other threshold is used.

--select percentile takes the --k ROIs around the --low and --high
percentiles of all ROIs instead. Those are the lowest and highest ROIs
relative to the rest of the session and are labelled "low" and "high",
because in a session where nearly every ROI went down the high group can
still have ratios below 1.

Representatives are taken near a median or percentile, not at the extremes,
because the most extreme ratios are usually ROIs with a reference value near
zero or a broken trace rather than typical behaviour. The ratio and its
percentile among all ROIs are printed for every ROI drawn.

For each ROI the figure shows:
  left    crop of the mean image with the ROI outlined
  top     dF/F over the whole session (display bins, --display-bin-s), run
          boundaries dotted, reference run shaded, and the run mean as a
          horizontal line inside each run
  bottom  raw F (grey) and F0 (black), so that a change in dF/F can be read
          against a change in its denominator

Measures (--metric):
  dff    mean dF/F per run (compute_dff.py output)         [default]
  dF     mean dF/F x F0 per run (absolute change, raw units)
  spks   mean Suite2p spks / mean F0 per run (needs --spks)
  rate   events per second per run from caiman_events.py (needs --events)

With --events (caiman_events.py output) each ROI also gets:
  - the CaImAn denoised trace c (black) over dF/F,
  - a row with the deconvolved activity s (OASIS, dF/F units) and event onsets,
  - two zoomed windows (--zoom-s seconds, full frame rate, no binning) from
    the reference run and the last comparison run (--zoom-runs), so that the
    fit of c and the events can be checked against single transients,
and the run's event rate is written above the trace, whatever --metric is.

Outputs: <dataset>/results/roi_change_examples/<dff>_<metric>_ref<r>.png/.pdf
and _selected.csv (ROI, group, score, per-run values).

Example
-------
    python scripts/fig_roi_change_examples.py $WS/20261204_sub-sk70_ses-02
    python scripts/fig_roi_change_examples.py $WS/20261204_sub-sk70_ses-02 --metric dF --post 4-6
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


def parse_runs(text, n_run, ref):
    if not text:
        return [k for k in range(n_run) if k != ref]
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a) - 1, int(b)))
        else:
            out.append(int(part) - 1)
    out = [k for k in out if 0 <= k < n_run and k != ref]
    if not out:
        raise SystemExit(f"--post {text}: no valid runs")
    return out


def per_run_mean(x, edges):
    return np.stack([np.nanmean(np.asarray(x[:, s:e]), axis=1)
                     for s, e in zip(edges[:-1], edges[1:])], 1)


def binned(x, k):
    if k <= 1:
        return x
    nb = len(x) // k
    return np.nanmean(x[: nb * k].reshape(nb, k), axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--dff", default="dff_acquisition_maximin_r0.7")
    ap.add_argument("--metric", choices=("dff", "dF", "spks", "rate"), default="dff")
    ap.add_argument("--events", type=Path, help="caiman_events.py output folder")
    ap.add_argument("--zoom-s", type=float, default=60.0, help="length of the zoom windows (s)")
    ap.add_argument("--zoom-runs", help="two runs for the zoom windows, e.g. 1,5 "
                                        "(default: reference and last comparison run)")
    ap.add_argument("--zoom-at", type=float, default=0.5,
                    help="where in the run the zoom window sits, 0 = start, 1 = end")
    ap.add_argument("--spks", type=Path, help="spks.npy or its folder (for --metric spks)")
    ap.add_argument("--ref-run", type=int, default=1)
    ap.add_argument("--post", help="comparison runs, e.g. 2-6 or 4,5,6 (default: all but ref)")
    ap.add_argument("--k", type=int, default=3, help="ROIs per group")
    ap.add_argument("--select", choices=("side", "percentile"), default="side")
    ap.add_argument("--low", type=float, default=10.0, help="percentile for 'low' (--select percentile)")
    ap.add_argument("--high", type=float, default=90.0, help="percentile for 'high' (--select percentile)")
    ap.add_argument("--rois", help="draw these ROIs instead (comma separated); group = 'chosen'")
    ap.add_argument("--display-bin-s", type=float, default=1.0)
    ap.add_argument("--crop-um", type=float, default=40.0, help="side of the image crop")
    ap.add_argument("--um-per-px", type=float, default=0.9954)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args(argv)

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    ddir = s2p / a.dff
    meta = json.loads((ddir / "dff.json").read_text())
    fs = float(meta["fs"])
    edges = np.asarray(meta["acquisition_edges"], dtype=int)
    n_run = len(edges) - 1
    ref = a.ref_run - 1
    post = parse_runs(a.post, n_run, ref)

    dff = np.load(ddir / "dff.npy", mmap_mode="r")
    f0 = np.load(ddir / "f0.npy", mmap_mode="r")
    F = np.load(plane / "F.npy", mmap_mode="r")
    N, T = dff.shape
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    ops = {}
    for cand in ("ops.npy", "reg_outputs.npy"):
        if (plane / cand).exists():
            ops.update(np.load(plane / cand, allow_pickle=True).item())
    img = np.asarray(ops["meanImg"], dtype=float)

    f0_run = per_run_mean(f0, edges)
    rate = ev_by_roi = Cc = Ss = None
    if a.events:
        rate = np.load(a.events / "rate.npy")
        Cc = np.load(a.events / "c.npy", mmap_mode="r")
        Ss = np.load(a.events / "s.npy", mmap_mode="r")
        ev = np.genfromtxt(a.events / "events.csv", delimiter=",", names=True)
        ev_by_roi = {}
        for r_, fr in zip(ev["roi"].astype(int), ev["frame"].astype(int)):
            ev_by_roi.setdefault(r_, []).append(fr)
    dff_run = per_run_mean(dff, edges)
    if a.metric == "dff":
        val = dff_run
        label = "mean dF/F (%)"
    elif a.metric == "dF":
        val = np.stack([np.nanmean(np.asarray(dff[:, s:e]) / 100 * np.asarray(f0[:, s:e]), 1)
                        for s, e in zip(edges[:-1], edges[1:])], 1)
        label = "mean dF (a.u.)"
    elif a.metric == "rate":
        if rate is None:
            raise SystemExit("--metric rate needs --events")
        val = rate
        label = "event rate (Hz)"
    else:
        if not a.spks:
            raise SystemExit("--metric spks needs --spks")
        sp = a.spks / "spks.npy" if a.spks.is_dir() else a.spks
        spks = np.load(sp, mmap_mode="r")
        val = per_run_mean(spks, edges) / np.where(f0_run > 0, f0_run, np.nan)
        label = "mean spks / F0"

    base = val[:, ref]
    comp = np.nanmean(val[:, post], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where((base > 0) & (comp > 0), np.log2(comp / base), np.nan)
    valid = np.flatnonzero(np.isfinite(score))
    order = valid[np.argsort(score[valid])]
    pct_rank = {int(r): 100.0 * i / max(len(order) - 1, 1) for i, r in enumerate(order)}

    def around(seq, p):
        if len(seq) <= a.k:
            return list(seq)
        c = int(round(p / 100 * (len(seq) - 1)))
        lo = max(0, min(c - a.k // 2, len(seq) - a.k))
        return list(seq[lo: lo + a.k])

    near1 = sorted(valid[np.argsort(np.abs(score[valid]))][: a.k], key=lambda r: score[r])
    down = order[score[order] < 0]
    up = order[score[order] > 0]
    if a.rois:
        groups = [("chosen", [int(x) for x in a.rois.split(",")])]
    elif a.select == "side":
        groups = [("decreased", around(down, 50)), ("unchanged", near1),
                  ("increased", around(up, 50))]
    else:
        groups = [("low", around(order, a.low)), ("unchanged", near1),
                  ("high", around(order, a.high))]

    print(f"{N} ROIs, {len(valid)} with a valid score; metric {a.metric}, "
          f"ref run {a.ref_run}, comparison runs {[k + 1 for k in post]}")
    print(f"score = log2(ratio): p{a.low:g} {np.percentile(score[valid], a.low):+.2f}  "
          f"median {np.median(score[valid]):+.2f}  p{a.high:g} {np.percentile(score[valid], a.high):+.2f}")
    print(f"ratio < 1: {len(down)} ROIs ({100 * len(down) / len(valid):.0f}%), "
          f"ratio > 1: {len(up)} ROIs ({100 * len(up) / len(valid):.0f}%)")
    for g, rs in groups:
        if g in ("decreased", "increased") and len(rs) < a.k:
            print(f"NOTE: only {len(rs)} ROI(s) {g}")

    # --- figure -------------------------------------------------------------
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 7,
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    rows = [(g, r) for g, rs in groups for r in rs]
    kb = max(1, int(round(a.display_bin_s * fs))) if a.display_bin_s > 0 else 1
    t = (np.arange(T // kb) + 0.5) * kb / fs if kb > 1 else np.arange(T) / fs
    half = int(round(a.crop_um / a.um_per_px / 2))
    colors = {"decreased": "#2166ac", "low": "#2166ac", "unchanged": "0.35",
              "increased": "#b2182b", "high": "#b2182b", "chosen": "k"}

    zr = ([int(x) - 1 for x in a.zoom_runs.split(",")][:2] if a.zoom_runs
          else [ref, post[-1]])
    zl = int(round(a.zoom_s * fs))
    zwin = []
    for k in zr:
        s0, s1 = edges[k], edges[k + 1]
        st_ = int(s0 + max(0, (s1 - s0 - zl)) * min(max(a.zoom_at, 0), 1))
        zwin.append((k, st_, min(st_ + zl, s1)))
    has_ev = Cc is not None
    ncol = 4 if has_ev else 2
    wr = [1, 7, 2.2, 2.2] if has_ev else [1, 9]
    hr = [2.2, 0.8, 0.9] if has_ev else [2.2, 1]

    fig = plt.figure(figsize=(14 if has_ev else 11, (2.1 if has_ev else 1.75) * len(rows) + 0.6))
    outer = fig.add_gridspec(len(rows), 1, hspace=0.55)
    last_axes = []
    for i, (g, r) in enumerate(rows):
        gs = outer[i].subgridspec(len(hr), ncol, width_ratios=wr, height_ratios=hr,
                                  hspace=0.08, wspace=0.06)
        s = stat[r]
        cy, cx = int(s["med"][0]), int(s["med"][1])
        y0, x0 = max(cy - half, 0), max(cx - half, 0)
        y1, x1 = min(cy + half, img.shape[0]), min(cx + half, img.shape[1])
        axi = fig.add_subplot(gs[:, 0])
        crop = img[y0:y1, x0:x1]
        axi.imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.7))
        m = np.zeros(crop.shape, bool)
        yp, xp = s["ypix"] - y0, s["xpix"] - x0
        ok = (yp >= 0) & (yp < crop.shape[0]) & (xp >= 0) & (xp < crop.shape[1])
        m[yp[ok], xp[ok]] = True
        axi.contour(m, levels=[0.5], colors=[colors[g]], linewidths=0.8)
        axi.set_xticks([]); axi.set_yticks([])
        sc = score[r]
        axi.set_title(f"ROI {r}  {g}\nx{2 ** sc:.2f}"
                      + (f" (p{pct_rank[r]:.0f})" if r in pct_rank else ""),
                      fontsize=7, color=colors[g])

        y_dff = np.asarray(dff[r], float)
        axt = fig.add_subplot(gs[0, 1])
        axt.plot(t, binned(y_dff, kb), lw=0.4, color=colors[g])
        if has_ev:
            axt.plot(t, binned(np.asarray(Cc[r], float) * 100, kb), lw=0.5, color="k", alpha=0.8)
        for k in range(n_run):
            s0, s1 = edges[k] / fs, edges[k + 1] / fs
            if k == ref:
                axt.axvspan(s0, s1, color="0.92", zorder=0)
            axt.hlines(dff_run[r, k], s0, s1, color="k", lw=0.9, zorder=3, ls="--" if has_ev else "-")
            if k:
                axt.axvline(s0, color="0.5", lw=0.5, ls=":")
        for k, a0, a1 in zwin:
            axt.axvspan(a0 / fs, a1 / fs, color="#ffd200", alpha=0.35, zorder=0)
        axt.set_xlim(0, T / fs)
        axt.set_ylabel("dF/F %", fontsize=6)
        txt = "  ".join(f"r{k + 1} {dff_run[r, k]:.0f}%/F0 {f0_run[r, k] / max(f0_run[r, ref], 1e-9):.2f}"
                        + (f"/{rate[r, k]:.2f}Hz" if rate is not None else "")
                        for k in range(n_run))
        axt.set_title(txt, fontsize=6, loc="left")
        axt.tick_params(labelbottom=False, labelsize=6)
        panels = [axt]

        if has_ev:
            y_s = np.asarray(Ss[r], float) * 100
            axs = fig.add_subplot(gs[1, 1], sharex=axt)
            nb = T // kb
            sb = y_s[: nb * kb].reshape(nb, kb).sum(1) if kb > 1 else y_s
            axs.vlines(t, 0, sb, lw=0.5, color=colors[g])
            if r in ev_by_roi:
                axs.plot(np.asarray(ev_by_roi[r]) / fs, np.full(len(ev_by_roi[r]), -0.08 * max(sb.max(), 1e-9)),
                         "|", ms=3, mew=0.4, color="k", clip_on=False)
            for k in range(1, n_run):
                axs.axvline(edges[k] / fs, color="0.5", lw=0.5, ls=":")
            axs.set_ylabel("s (%)", fontsize=6)
            axs.tick_params(labelbottom=False, labelsize=6)
            panels.append(axs)
            frow = 2
        else:
            frow = 1

        axf = fig.add_subplot(gs[frow, 1], sharex=axt)
        axf.plot(t, binned(np.asarray(F[r], float), kb), lw=0.4, color="0.6")
        axf.plot(t, binned(np.asarray(f0[r], float), kb), lw=0.8, color="k")
        for k in range(1, n_run):
            axf.axvline(edges[k] / fs, color="0.5", lw=0.5, ls=":")
        axf.set_ylabel("F, F0", fontsize=6)
        axf.tick_params(labelsize=6, labelbottom=(i == len(rows) - 1))
        panels.append(axf)

        if has_ev:
            zax = []
            for j, (k, a0, a1) in enumerate(zwin):
                tz = np.arange(a0, a1) / fs
                az = fig.add_subplot(gs[0:2, 2 + j])
                yz = y_dff[a0:a1]
                az.plot(tz, yz, lw=0.4, color=colors[g])
                az.plot(tz, np.asarray(Cc[r, a0:a1], float) * 100, lw=0.6, color="k")
                ev = [f for f in ev_by_roi.get(r, []) if a0 <= f < a1]
                lo = np.nanmin(yz) if yz.size else 0
                az.plot(np.asarray(ev) / fs, np.full(len(ev), lo), "|", ms=5, mew=0.6, color="k")
                az.set_title(f"run {k + 1}: {len(ev)} events in {(a1 - a0) / fs:.0f} s", fontsize=6)
                az.tick_params(labelsize=5)
                zax.append(az)
                panels.append(az)
            ymin = min(ax_.get_ylim()[0] for ax_ in zax)
            ymax = max(ax_.get_ylim()[1] for ax_ in zax)
            for ax_ in zax:
                ax_.set_ylim(ymin, ymax)
            zax[1].tick_params(labelleft=False)
        for ax in panels:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        last_axes = [axf]
    last_axes[0].set_xlabel("time (s)")
    fig.suptitle(f"{a.dataset.name}   {a.dff}   change score = {label} in runs "
                 f"{','.join(str(k + 1) for k in post)} / run {a.ref_run}   "
                 + (f"groups: median of ratio<1 ({len(down)} ROIs), closest to 1, median of ratio>1 ({len(up)} ROIs)   "
                    if a.select == "side" else f"groups near p{a.low:g}, ratio 1, p{a.high:g}   ")
                 + f"display bins {kb / fs:.2f} s   "
                 + ("dashed = run mean of dF/F; black = CaImAn c; s = OASIS activity; yellow = zoom;  "
                    if has_ev else "black line = run mean;  ")
                 + "bottom: F grey, F0 black",
                 fontsize=7, x=0.01, ha="left")

    out = a.out or (a.dataset / "results" / "roi_change_examples")
    out.mkdir(parents=True, exist_ok=True)
    tag = (f"{a.dff}_{a.metric}_ref{a.ref_run}" + (f"_post{a.post}" if a.post else "")
           + ("" if a.select == "side" else "_pct"))
    fig.savefig(out / f"{tag}.png", dpi=a.dpi, bbox_inches="tight")
    fig.savefig(out / f"{tag}.pdf", bbox_inches="tight")
    plt.close(fig)
    with open(out / f"{tag}_selected.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["roi", "group", "ratio", "percentile"] +
                   [f"run{k + 1} {a.metric}" for k in range(n_run)] +
                   [f"run{k + 1} F0" for k in range(n_run)])
        for g, r in rows:
            w.writerow([r, g, f"{2 ** score[r]:.4g}", f"{pct_rank.get(r, float('nan')):.1f}"] +
                       [f"{v:.4g}" for v in val[r]] + [f"{v:.4g}" for v in f0_run[r]])
    for g, r in rows:
        print(f"  {g:>9}  ROI {r:4d}  ratio x{2 ** score[r]:.2f}")
    print(f"wrote {out}/{tag}.png/.pdf and _selected.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
