#!/usr/bin/env python
"""Event times and event rate from dF/F with CaImAn's constrained AR(2) OASIS.

Run in the caiman environment. Each ROI's dF/F (compute_dff.py output) is
deconvolved one acquisition (run) at a time with
caiman.source_extraction.cnmf.deconvolution.constrained_foopsi, p=2,
method 'oasis', CaImAn defaults otherwise (noise from the power spectrum,
noise_range 0.25-0.5 of Nyquist, baseline fitted, s_min None). This is the
noise-constrained deconvolution used with CaImAn dF/F in the reference paper.

An event is the first frame of each stretch of consecutive frames with
deconvolved activity s > 0; its amplitude is the sum of s over the stretch
(in dF/F units). The event rate is events per second in each run. With
s_min None, CaImAn applies no amplitude threshold: the sparsity comes from the
noise constraint alone. --s-min passes a threshold through to CaImAn
(negative = multiple of the noise: |s_min| * sn * sqrt(1 - g), CaImAn's own
convention) for a sensitivity check; the setting is written to the output
folder name.

Outputs (work/<run>/<dff>/caiman_oasis_p2[_smin<x>]/):
  s.npy        deconvolved activity, N x T, float32 (dF/F units)
  c.npy        denoised calcium trace, N x T, float32 (dF/F units)
  rate.npy     events per second, N x n_run
  events.csv   roi, run, frame (session frame index), time_s, amplitude
  fit.csv      roi, run, g1, g2, sn, baseline, n_events, rate_hz
  events.json  settings and per-run summary

Example
-------
    conda activate caiman
    python scripts/caiman_events.py $WS/20261204_sub-sk70_ses-02
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


def onsets(s, eps=0.0):
    on = s > eps
    starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    ends = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
    return starts, np.array([s[a:b].sum() for a, b in zip(starts, ends)])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--dff", default="dff_acquisition_maximin_r0.7")
    ap.add_argument("--s-min", type=float, default=None,
                    help="CaImAn s_min (default None = no threshold; negative = x noise)")
    ap.add_argument("--rois", help="only these ROIs (comma separated), for a quick test")
    a = ap.parse_args(argv)

    from caiman.source_extraction.cnmf.deconvolution import constrained_foopsi

    ddir = a.dataset / "work" / a.run / a.dff
    meta = json.loads((ddir / "dff.json").read_text())
    fs = float(meta["fs"])
    edges = np.asarray(meta["acquisition_edges"], dtype=int)
    n_run = len(edges) - 1
    dff = np.load(ddir / "dff.npy", mmap_mode="r")
    N, T = dff.shape
    rois = [int(x) for x in a.rois.split(",")] if a.rois else range(N)

    tag = "caiman_oasis_p2" + ("" if a.s_min is None else f"_smin{a.s_min:g}")
    out = ddir / tag
    out.mkdir(parents=True, exist_ok=True)
    S = np.zeros((N, T), np.float32)
    C = np.zeros((N, T), np.float32)
    rate = np.full((N, n_run), np.nan)
    ev_rows, fit_rows = [], []
    t0 = time.time()
    for i, r in enumerate(rois):
        for k, (s0, s1) in enumerate(zip(edges[:-1], edges[1:])):
            y = np.asarray(dff[r, s0:s1], dtype=np.float64) / 100.0     # percent -> fraction
            if not np.isfinite(y).all():
                y = np.nan_to_num(y, nan=float(np.nanmedian(y)))
            c, bl, c1, g, sn, sp, lam = constrained_foopsi(
                y, p=2, method_deconvolution="oasis", s_min=a.s_min)
            S[r, s0:s1] = sp
            C[r, s0:s1] = c
            st, amp = onsets(sp)
            dur = (s1 - s0) / fs
            rate[r, k] = len(st) / dur
            g = np.atleast_1d(g)
            fit_rows.append([r, k + 1, float(g[0]), float(g[1]) if len(g) > 1 else 0.0,
                             float(sn), float(bl), len(st), len(st) / dur])
            ev_rows += [[r, k + 1, int(s0 + f), (s0 + f) / fs, float(v)] for f, v in zip(st, amp)]
        if (i + 1) % 25 == 0 or i + 1 == len(rois):
            print(f"  {i + 1}/{len(rois)} ROIs, {time.time() - t0:.0f} s")

    np.save(out / "s.npy", S)
    np.save(out / "c.npy", C)
    np.save(out / "rate.npy", rate)
    with open(out / "events.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["roi", "run", "frame", "time_s", "amplitude"]); w.writerows(ev_rows)
    with open(out / "fit.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["roi", "run", "g1", "g2", "sn", "baseline", "n_events", "rate_hz"])
        w.writerows(fit_rows)
    summary = []
    print(f"\n{a.dataset.name}: {len(rois)} ROIs, CaImAn constrained_foopsi p=2 oasis, s_min={a.s_min}")
    print("run   median Hz   mean Hz   median sn (dF/F)")
    fit = np.array([row[:8] for row in fit_rows], float)
    for k in range(n_run):
        rk = rate[list(rois), k]
        snk = fit[fit[:, 1] == k + 1, 4]
        summary.append({"run": k + 1, "median_hz": float(np.nanmedian(rk)),
                        "mean_hz": float(np.nanmean(rk)), "median_sn": float(np.median(snk))})
        print(f"{k + 1:3d}  {summary[-1]['median_hz']:10.3f} {summary[-1]['mean_hz']:9.3f} "
              f"{summary[-1]['median_sn']:12.4f}")
    (out / "events.json").write_text(json.dumps({
        "dataset": str(a.dataset), "dff": a.dff, "fs": fs, "acquisition_edges": edges.tolist(),
        "deconvolution": "caiman.source_extraction.cnmf.deconvolution.constrained_foopsi",
        "p": 2, "method_deconvolution": "oasis", "s_min": a.s_min,
        "input": "dF/F / 100 (fraction), deconvolved per acquisition",
        "event": "onset of each stretch of consecutive frames with s > 0; amplitude = sum of s",
        "n_rois": len(rois), "per_run": summary}, indent=2))
    print(f"wrote {out}/ s.npy c.npy rate.npy events.csv fit.csv events.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
