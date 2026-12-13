"""Show how far each dataset has got through the calcium pipeline.

Checks, for every dataset, one step at a time:
  1. nas_raw     raw TIFFs on the NAS            (NAS raw/*.tif, not qc)
  2. nas_meta    metadata.yaml on the NAS        (NAS raw/metadata.yaml)
  3. pulled      raw copied to the workspace     (same TIFF count, same sizes)
  4. suite2p     Suite2p series finished         (work/s2p_series/series_run_record.json + F.npy)
  5. stability   roi_stability finished          (work/s2p_series/roi_stability.csv)
  6. spks_std    standard deconvolution          (work/s2p_spikes_std/suite2p/plane0/spks.npy)
  7. rastermap   Rastermap figure                (results/rastermap/rastermap.png)
  8. mean_run    per-run mean image check        (results/mean_per_run.csv)
  9. dc_export   registered TIFF per run         (work/registered_tif/*_registered.tif, n of runs)
 10. dc_model    DeepCAD trained                 (work/deepcad/pth/<model>)
 11. dc_denoise  DeepCAD output per run          (work/registered_deepcad/*_deepcad.tif, n of runs)
 12. dff         dF/F from compute_dff.py        (work/s2p_series/dff_*/dff.npy; details list which)
It also lists Python processes of the pipeline that are still running.

Usage:
    python scripts/pipeline_status.py [dataset_id ...]
        [--nas /mnt/nas/tshino/projects/2026_aqp4ko_water_intoxication/2photon]
        [--ws  $WS]
With no dataset ids, every dataset found on the NAS or in the workspace is shown.
"""

import argparse
import os
import subprocess
from pathlib import Path

NAS_DEFAULT = "/mnt/nas/tshino/projects/2026_aqp4ko_water_intoxication/2photon"
WS_DEFAULT = "/media/tshino/DATA/workspace/2026_aqp4ko_water_intoxication/2photon"


def tifs(raw):
    if not raw.is_dir():
        return {}
    return {p.name: p.stat().st_size for p in raw.glob("*.tif") if "_cond-qc_" not in p.name}


def mtime(p):
    import datetime
    return datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M")


def check(ds, nas, ws):
    n_raw, w_raw = tifs(nas / ds / "raw"), tifs(ws / ds / "raw")
    w = ws / ds
    s2p = w / "work/s2p_series"
    steps = [
        ("nas_raw", bool(n_raw), f"{len(n_raw)} tif" if n_raw else "none"),
        ("nas_meta", (nas / ds / "raw/metadata.yaml").is_file(), ""),
    ]
    if not w_raw:
        steps.append(("pulled", False, "not in workspace"))
    else:
        same = n_raw == w_raw if n_raw else None
        note = f"{len(w_raw)} tif" + ("" if same else
               (" (NAS not mounted?)" if same is None else " (differs from NAS)"))
        steps.append(("pulled", bool(same) or same is None, note))
    rec, F = s2p / "series_run_record.json", s2p / "suite2p/plane0/F.npy"
    steps.append(("suite2p", rec.is_file() and F.is_file(),
                  mtime(F) if F.is_file() else ("started, no F.npy" if (s2p / "input").is_dir() else "")))
    st = s2p / "roi_stability.csv"
    steps.append(("stability", st.is_file(), mtime(st) if st.is_file() else ""))
    for name, f in (("spks_std", w / "work/s2p_spikes_std/suite2p/plane0/spks.npy"),
                    ("rastermap", w / "results/rastermap/rastermap.png"),
                    ("mean_run", w / "results/mean_per_run.csv")):
        steps.append((name, f.is_file(), mtime(f) if f.is_file() else ""))
    n_runs = len(w_raw) or len(n_raw)
    ex = sorted((w / "work/registered_tif").glob("*_registered.tif"))
    steps.append(("dc_export", n_runs > 0 and len(ex) >= n_runs, f"{len(ex)}/{n_runs}" if ex else ""))
    pth = w / "work/deepcad/pth"
    models = [d for d in pth.iterdir() if d.is_dir()] if pth.is_dir() else []
    pths = sorted(p for d in models for p in d.glob("*.pth"))
    steps.append(("dc_model", bool(pths), f"{len(pths)} epoch file(s), last {mtime(pths[-1])}" if pths else ""))
    dn = sorted((w / "work/registered_deepcad").glob("*_deepcad.tif"))
    steps.append(("dc_denoise", n_runs > 0 and len(dn) >= n_runs, f"{len(dn)}/{n_runs}" if dn else ""))
    dffs = sorted(d.name for d in s2p.glob("dff_*") if (d / "dff.npy").is_file())
    steps.append(("dff", bool(dffs), ", ".join(dffs)))
    return steps


def running():
    try:
        out = subprocess.run(["pgrep", "-af", "python|rsync"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    keys = ("run_suite2p_series", "run_suite2p_spikes", "run_rastermap", "roi_stability",
            "fig_mean_per_run", "export_registered_tif", "deepcad_run", "roi_trace",
            "make_roi_movie", "generate_metadata", "pull_to_syrah", "rsync", "compute_dff")
    procs = []
    for l in out.splitlines():
        parts = l.split()
        # the command itself must be python (or rsync), not a shell that mentions them
        if len(parts) > 1 and ("python" in Path(parts[1]).name or parts[1].endswith("rsync")) \
                and any(k in l for k in keys):
            procs.append(l)
    return procs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--nas", type=Path, default=Path(NAS_DEFAULT))
    ap.add_argument("--ws", type=Path, default=Path(os.environ.get("WS", WS_DEFAULT)))
    a = ap.parse_args()

    ids = a.datasets or sorted({p.name for root in (a.nas, a.ws) if root.is_dir()
                                for p in root.iterdir() if (p / "raw").is_dir()})
    names = ["nas_raw", "nas_meta", "pulled", "suite2p", "stability", "spks_std",
             "rastermap", "mean_run", "dc_export", "dc_model", "dc_denoise", "dff"]
    print(f"{'dataset':26s} " + " ".join(f"{n[:9]:>9s}" for n in names))
    for ds in ids:
        steps = check(ds, a.nas, a.ws)
        marks = " ".join(f"{('ok' if ok else '--'):>9s}" for _, ok, _ in steps)
        print(f"{ds:26s} {marks}")
    print("\ndetails (time = last write):")
    for ds in ids:
        notes = [f"{n}: {note}" for n, ok, note in check(ds, a.nas, a.ws) if note]
        print(f"  {ds}: " + "; ".join(notes))
    procs = running()
    print("\nstill running:" + ("" if procs else " nothing"))
    for p in procs:
        print("  ", p[:150])


if __name__ == "__main__":
    main()
