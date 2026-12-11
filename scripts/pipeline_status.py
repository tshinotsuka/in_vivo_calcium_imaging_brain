"""Show how far each dataset has got through the calcium pipeline.

Checks, for every dataset, one step at a time:
  1. nas_raw     raw TIFFs on the NAS            (NAS raw/*.tif, not qc)
  2. nas_meta    metadata.yaml on the NAS        (NAS raw/metadata.yaml)
  3. pulled      raw copied to the workspace     (same TIFF count, same sizes)
  4. suite2p     Suite2p series finished         (work/s2p_series/series_run_record.json + F.npy)
  5. event_auc   event AUC finished              (results/event_auc/auc_per_run.csv)
  6. stability   roi_stability finished          (work/s2p_series/roi_stability.csv)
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
    auc = w / "results/event_auc/auc_per_run.csv"
    steps.append(("event_auc", auc.is_file(), mtime(auc) if auc.is_file() else ""))
    st = s2p / "roi_stability.csv"
    steps.append(("stability", st.is_file(), mtime(st) if st.is_file() else ""))
    return steps


def running():
    try:
        out = subprocess.run(["pgrep", "-af", "python"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    keys = ("run_suite2p_series", "run_event_auc", "roi_stability", "generate_metadata",
            "pull_to_syrah", "rsync")
    return [l for l in out.splitlines() if any(k in l for k in keys)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--nas", type=Path, default=Path(NAS_DEFAULT))
    ap.add_argument("--ws", type=Path, default=Path(os.environ.get("WS", WS_DEFAULT)))
    a = ap.parse_args()

    ids = a.datasets or sorted({p.name for root in (a.nas, a.ws) if root.is_dir()
                                for p in root.iterdir() if (p / "raw").is_dir()})
    names = ["nas_raw", "nas_meta", "pulled", "suite2p", "event_auc", "stability"]
    print(f"{'dataset':28s} " + " ".join(f"{n:9s}" for n in names) + " next step")
    for ds in ids:
        steps = check(ds, a.nas, a.ws)
        marks = " ".join(f"{('ok' if ok else '--'):9s}" for _, ok, _ in steps)
        nxt = next((f"{n}  {note}".strip() for n, ok, note in steps if not ok), "all done")
        print(f"{ds:28s} {marks} {nxt}")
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
