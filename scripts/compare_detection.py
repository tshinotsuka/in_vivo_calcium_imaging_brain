#!/usr/bin/env python
"""Compare every detection run under a dataset's work/ directory.

Reads the run record each detection run leaves under ``work/s2p_*/`` --
``series_run_record.json`` from run_suite2p_series.py, or
``roi_run_record.json`` from the older run_roi_suite2p.py -- optionally runs
the feasibility QC for runs that lack it, and prints one table plus a CSV.

ROI size and count are measured from each run's own stat.npy rather than taken
from the record, because the two writers record different fields and only one
of them records ROI size at all. Measuring every run the same way is what makes
the rows comparable.

The column that decides the question is ``diam_px`` against ``soma_px``. A run
whose ROIs are far smaller than a cell body has found neuropil fragments, and
its ROI count is meaningless however large it is. A second check catches the
opposite failure: if the accepted ROIs would cover more of the field than a
plausible cell density allows, the detector is over-segmenting.

Usage:
    python compare_detection.py <dataset_dir> [--soma-um 15] [--qc]
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ivcalc import io  # noqa: E402

# newest writer first; a run directory holds one or the other
RECORDS = ("series_run_record.json", "roi_run_record.json")


def find_record(run_dir: Path):
    for name in RECORDS:
        f = run_dir / name
        if f.exists():
            return f
    return None


def roi_geometry(plane: Path, all_roi: bool):
    """ROI count, median equivalent diameter and median npix, from stat.npy."""
    pl = io.load_plane(plane, all_roi=all_roi)
    npix = np.array([len(st["xpix"]) for st in pl.stat])
    if npix.size == 0:
        return 0, None, None
    diam = 2 * np.sqrt(npix / np.pi)
    return int(npix.size), float(np.median(diam)), int(np.median(npix))


def load_qc(qc_json: Path) -> dict:
    try:
        return json.load(open(qc_json))
    except Exception:  # noqa: BLE001
        return {}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="compare suite2p detection runs")
    p.add_argument("dataset", type=Path)
    p.add_argument("--soma-um", type=float, default=15.0)
    p.add_argument("--qc", action="store_true",
                   help="run qc_feasibility.py for any run that has no QC yet")
    p.add_argument("--qc-script", type=Path,
                   default=Path(__file__).resolve().parent / "qc_feasibility.py")
    p.add_argument("--all-roi", action="store_true",
                   help="count and measure every detected ROI, not only those the "
                        "classifier accepts; passed on to the QC as well")
    args = p.parse_args(argv)

    D = args.dataset.expanduser().resolve()
    work = D / "work"
    runs = sorted(d for d in work.glob("s2p*") if find_record(d) is not None)
    if not runs:
        print(f"no runs with {' or '.join(RECORDS)} under {work}", file=sys.stderr)
        return 2
    roi_set = "all" if args.all_roi else "accepted"

    rows = []
    for r in runs:
        rec = json.load(open(find_record(r)))
        tag = r.name.replace("s2p_", "").replace("s2p", "default")
        qc_dir = work / f"qc_{r.name}{'_all' if args.all_roi else ''}"
        qc_json = qc_dir / "feasibility_summary.json"

        if args.qc and not qc_json.exists():
            plane = r / "suite2p" / "plane0"
            print(f"running QC for {tag} ...")
            cmd = [sys.executable, str(args.qc_script), "--s2p-dir", str(plane),
                   "--dataset", str(D), "--out", str(qc_dir)]
            if args.all_roi:
                cmd.append("--all-roi")
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  QC failed for {tag}:\n{res.stderr[-800:]}", file=sys.stderr)
        q = load_qc(qc_json)

        det = (rec.get("settings") or {}).get("detection", {})
        sp = det.get("sparsery_settings", {})
        cp = det.get("cellpose_settings", {})
        px = rec.get("pixel_size_um")
        ny, nx = rec.get("frame_shape_px", [0, 0])

        n_acc, diam, npix = roi_geometry(r / "suite2p" / "plane0", args.all_roi)
        soma_px = (args.soma_um / px) if px else None
        coverage = (n_acc * npix / (ny * nx)) if (npix and ny and nx) else None

        rows.append({
            "run": tag,
            "algo": det.get("algorithm"),
            "scale": sp.get("spatial_scale") if det.get("algorithm") == "sparsery" else cp.get("img"),
            "diameter_set": rec.get("diameter_px") or (rec.get("settings") or {}).get("diameter"),
            "thresh": det.get("threshold_scaling"),
            "n_detected": rec.get("n_roi_detected"),
            "n_used": n_acc,
            "diam_px": round(diam, 1) if diam else None,
            "npix": npix,
            "coverage": round(coverage, 2) if coverage else None,
            "nu": round((q.get("nu") or {}).get("median", float("nan")), 2) if q else None,
            "pairwise_r": round((q.get("brain_state") or {}).get("median_pairwise_corr", float("nan")), 3) if q else None,
            "peak_over_nu": round((q.get("transients") or {}).get("median_peak_over_nu", float("nan")), 1) if q else None,
        })

    px = rows and json.load(open(find_record(runs[0]))).get("pixel_size_um")
    soma_px = (args.soma_um / px) if px else None
    soma_npix = 3.14159 * (soma_px / 2) ** 2 if soma_px else None

    hdr = ["run", "algo", "scale", "diameter_set", "thresh", "n_detected",
           "n_used", "diam_px", "npix", "coverage", "nu", "pairwise_r", "peak_over_nu"]
    widths = {h: max(len(h), *(len(str(r.get(h))) for r in rows)) for h in hdr}
    print()
    if soma_px:
        print(f"pixel size {px:.3g} um/px -> a {args.soma_um:g} um soma is "
              f"{soma_px:.1f} px across, {soma_npix:.0f} px in area")
        print("diam_px near that value means somata; far below means fragments.")
        print(f"n_used = {roi_set} ROIs; coverage = n_used x npix / frame area; "
              "above ~0.5 is implausible.")
    print()
    print("  ".join(h.ljust(widths[h]) for h in hdr))
    print("  ".join("-" * widths[h] for h in hdr))
    for r in rows:
        print("  ".join(str(r.get(h)).ljust(widths[h]) for h in hdr))

    if soma_px:
        print()
        ok = [r for r in rows
              if r["diam_px"] and 0.6 * soma_px <= r["diam_px"] <= 1.6 * soma_px
              and (r["coverage"] or 0) < 0.5]
        if ok:
            best = max(ok, key=lambda r: r["n_used"])
            print(f"cell-body-sized and plausibly covered: "
                  f"{', '.join(r['run'] for r in ok)}")
            print(f"most ROIs among those: {best['run']} "
                  f"({best['n_used']} {roi_set}, {best['diam_px']} px)")
        else:
            print("No run produced cell-body-sized ROIs at plausible coverage.")
            print("At this pixel size the somata may simply be too small to")
            print("segment; a higher zoom on the next acquisition is the lever.")

    out = work / f"detection_comparison{'_all' if args.all_roi else ''}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
