"""qc_feasibility.py after moving onto ivcalc: runs end to end on a synthetic
Suite2p plane, draws the ROI set it analyses, and baselines per acquisition."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qc_feasibility as Q  # noqa: E402

FS, LY, LX = 30.0, 64, 64


def make_plane(tmp: Path, n_roi=12, per_run=1800, gains=(1.0, 0.6)):
    rng = np.random.default_rng(0)
    tau = 0.27 * FS
    kern = np.exp(-np.arange(int(6 * tau)) / tau); kern[0] = 0
    n_t = per_run * len(gains)
    F = np.empty((n_roi, n_t), np.float32)
    for i in range(n_roi):
        ev = np.zeros(n_t); ev[rng.choice(n_t, 40, replace=False)] = 1
        act = 400 + 300 * np.convolve(ev, kern, "same")
        g = np.repeat(gains, per_run)              # brightness step between runs
        F[i] = g * act + rng.normal(0, 15, n_t)
    Fneu = (0.5 * F.mean(0) + rng.normal(0, 5, F.shape)).astype(np.float32)

    root = tmp / "work" / "s2p_series"
    plane = root / "suite2p" / "plane0"
    plane.mkdir(parents=True)
    np.save(plane / "F.npy", F)
    np.save(plane / "Fneu.npy", Fneu)
    yy, xx = np.mgrid[:LY, :LX]
    stat = []
    for i in range(n_roi):
        cy, cx = 8 + 12 * (i // 4), 8 + 14 * (i % 4)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= 25
        stat.append({"ypix": yy[m], "xpix": xx[m]})
    np.save(plane / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
    iscell = np.zeros((n_roi, 2)); iscell[:6, 0] = 1     # classifier keeps 6
    np.save(plane / "iscell.npy", iscell)
    np.save(plane / "reg_outputs.npy", {"meanImg": rng.random((LY, LX)), "Ly": LY,
                                        "Lx": LX, "yrange": [0, LY], "xrange": [0, LX]})
    rng.integers(0, 3000, (200, LY, LX), dtype=np.int16).tofile(plane / "data.bin")
    with open(root / "frame_ledger.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_file", "frame_start", "frame_end", "n_frames"])
        for k in range(len(gains)):
            w.writerow([f"run-{k + 1:02d}.tif", k * per_run, (k + 1) * per_run - 1, per_run])
    return plane


def run(tmp, *extra):
    plane = make_plane(tmp)
    out = tmp / "qc"
    rc = Q.main(["--s2p-dir", str(plane), "--fs", str(FS), "--out", str(out), *extra])
    return rc, json.loads((out / "feasibility_summary.json").read_text())


def test_all_roi_draws_the_set_it_analyses(tmp_path):
    rc, res = run(tmp_path, "--all-roi")
    assert rc == 0
    assert res["roi_set"] == "all" and res["rois"]["n_shown"] == 12


def test_accepted_only(tmp_path):
    rc, res = run(tmp_path)
    assert rc == 0
    assert res["roi_set"] == "accepted" and res["rois"]["n_shown"] == 6


def test_baseline_is_per_acquisition(tmp_path):
    rc, res = run(tmp_path, "--all-roi")
    assert res["n_acquisitions"] == 2
    assert "baseline_per_segment" in res["baseline"]
    # a 40 % brightness step between runs must not register as bleaching-free
    # activity: the photostability panel sees it, the dF/F does not drift
    assert res["photostability"]["pct_change_end_vs_start"] < -30
    assert res["detector_range"]["source"] == "binary"
