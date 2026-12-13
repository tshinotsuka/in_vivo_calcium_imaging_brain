"""Compute dF/F for every ROI, with the baseline taken per acquisition or over the series.

The ROIs come from Suite2p run on the whole series (all acquisitions
together), so each ROI is the same cell in every acquisition. Only the
baseline F0 is chosen here:

    --scope acquisition   F0 is estimated inside each acquisition on its own
                          (the baseline window never crosses an acquisition
                          boundary). A brightness change between acquisitions
                          (focus, immersion water, laser) is divided out.
    --scope series        F0 is estimated over the concatenated series, as
                          Suite2p itself does.

F0 is Suite2p's own baseline (suite2p.extraction.dcnv.preprocess), so the
method is exactly the one Suite2p uses before deconvolution:
    maximin   gaussian (sig-baseline frames) -> running min -> running max
              over win-baseline seconds (Suite2p default)
    prctile   a fixed percentile of the trace

    numerator    Fc - F0(Fc),         Fc = F - neucoeff * Fneu
    denominator  F0(F)                (F before neuropil subtraction, so it
                                       stays positive when neucoeff > 0)
    dF/F (%)     100 * numerator / denominator
With --neucoeff 0 (default, "raw" dF/F) both are F0(F).

Outputs in <dataset>/work/<run>/dff_<scope>_<baseline>_r<neucoeff>/:
    dff.npy   (ROIs x frames, percent, float32)
    f0.npy    (ROIs x frames, the denominator)
    dff.json  every setting, the acquisition boundaries and a per-acquisition summary

Usage:
    python scripts/compute_dff.py <dataset_dir> [--scope acquisition|series]
        [--baseline maximin|prctile] [--win-baseline 60] [--sig-baseline 10]
        [--prctile-baseline 8] [--neucoeff 0] [--device cuda|cpu] [--run s2p_series]
"""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np


def baseline(F, a, fs):
    """Suite2p's baseline of each row of F (F minus Suite2p's baseline-corrected F)."""
    from suite2p.extraction import dcnv
    kw = dict(baseline=a.baseline, win_baseline=a.win_baseline, sig_baseline=a.sig_baseline,
              fs=fs, prctile_baseline=a.prctile_baseline)
    if "device" in inspect.signature(dcnv.preprocess).parameters:
        import torch
        kw["device"] = torch.device(a.device)
    F = np.ascontiguousarray(F, dtype=np.float32)
    return F - np.asarray(dcnv.preprocess(F.copy(), **kw), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--scope", choices=("acquisition", "series"), default="acquisition")
    ap.add_argument("--baseline", choices=("maximin", "prctile"), default="maximin")
    ap.add_argument("--win-baseline", type=float, default=60.0, help="seconds (Suite2p default 60)")
    ap.add_argument("--sig-baseline", type=float, default=10.0, help="frames (Suite2p default 10)")
    ap.add_argument("--prctile-baseline", type=float, default=8.0, help="Suite2p default 8")
    ap.add_argument("--neucoeff", type=float, default=0.0)
    ap.add_argument("--fs", type=float)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    s2p = a.dataset / "work" / a.run
    plane = s2p / "suite2p" / "plane0"
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    F = np.load(plane / "F.npy").astype(np.float32)
    Fneu = np.load(plane / "Fneu.npy").astype(np.float32)
    fs = float(a.fs or ops.get("fs"))
    fpf = np.asarray(ops["frames_per_file"], dtype=int)
    edges = np.concatenate([[0], np.cumsum(fpf)])
    if edges[-1] != F.shape[1]:
        raise SystemExit(f"frames_per_file sums to {edges[-1]}, F has {F.shape[1]} frames")
    if a.scope == "acquisition" and a.baseline == "maximin" and fpf.min() < a.win_baseline * fs:
        print(f"WARNING: an acquisition is shorter than the {a.win_baseline:g} s baseline window")

    Fc = F - a.neucoeff * Fneu
    segs = list(zip(edges[:-1], edges[1:])) if a.scope == "acquisition" else [(0, F.shape[1])]
    num = np.empty_like(F)
    den = np.empty_like(F)
    for s, e in segs:
        num[:, s:e] = Fc[:, s:e] - baseline(Fc[:, s:e], a, fs)
        den[:, s:e] = baseline(F[:, s:e], a, fs) if a.neucoeff else Fc[:, s:e] - num[:, s:e]
    bad = den <= 0
    if bad.any():
        print(f"WARNING: {bad.any(1).sum()} ROI(s) have F0 <= 0 somewhere; dF/F set to NaN there")
    dff = np.where(bad, np.nan, 100.0 * num / np.where(bad, 1.0, den)).astype(np.float32)

    tag = f"dff_{a.scope}_{a.baseline}_r{a.neucoeff:g}"
    out = s2p / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dff.npy", dff)
    np.save(out / "f0.npy", den.astype(np.float32))
    summary = []
    print(f"{F.shape[0]} ROIs x {F.shape[1]} frames, scope={a.scope}, baseline={a.baseline}, "
          f"neucoeff={a.neucoeff:g}")
    print("acq   median F0   median dF/F%   p95 dF/F%")
    for k, (s, e) in enumerate(zip(edges[:-1], edges[1:]), 1):
        f0m = float(np.nanmedian(den[:, s:e]))
        d = dff[:, s:e]
        summary.append({"acquisition": k, "frames": [int(s), int(e)], "median_f0": f0m,
                        "median_dff": float(np.nanmedian(d)), "p95_dff": float(np.nanpercentile(d, 95))})
        print(f"{k:3d}  {f0m:10.1f}  {summary[-1]['median_dff']:12.2f}  {summary[-1]['p95_dff']:9.1f}")
    (out / "dff.json").write_text(json.dumps({
        "source": str(plane), "fs": fs, "scope": a.scope, "baseline": a.baseline,
        "win_baseline_s": a.win_baseline, "sig_baseline_frames": a.sig_baseline,
        "prctile_baseline": a.prctile_baseline, "neucoeff": a.neucoeff,
        "f0_method": "suite2p.extraction.dcnv.preprocess (F - preprocess(F))",
        "numerator": "Fc - F0(Fc), Fc = F - neucoeff*Fneu",
        "denominator": "F0(F)" if a.neucoeff else "F0(F) (same as numerator baseline)",
        "acquisition_edges": edges.tolist(), "per_acquisition": summary,
    }, indent=2))
    print(f"wrote {out}/dff.npy, f0.npy, dff.json")


if __name__ == "__main__":
    main()
