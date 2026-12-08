"""compare_detection.py reads both run-record formats and measures ROI size
from stat.npy, so a series run and an old CaImAn-route run land in one table."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_detection as C  # noqa: E402

LY = LX = 128


def make_run(work: Path, name: str, record: str, radius: int, n_roi: int, n_acc: int):
    plane = work / name / "suite2p" / "plane0"
    plane.mkdir(parents=True)
    yy, xx = np.mgrid[:LY, :LX]
    stat = []
    for i in range(n_roi):
        cy, cx = 12 + 20 * (i // 5), 12 + 22 * (i % 5)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        stat.append({"ypix": yy[m], "xpix": xx[m]})
    np.save(plane / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
    ic = np.zeros((n_roi, 2)); ic[:n_acc, 0] = 1
    np.save(plane / "iscell.npy", ic)
    np.save(plane / "F.npy", np.zeros((n_roi, 10), np.float32))
    np.save(plane / "Fneu.npy", np.zeros((n_roi, 10), np.float32))
    rec = {"pixel_size_um": 1.0, "frame_shape_px": [LY, LX],
           "settings": {"detection": {"algorithm": "cellpose",
                                      "cellpose_settings": {"img": "meanImg"}},
                        "diameter": [15.0, 15.0]}}
    (work / name / record).write_text(json.dumps(rec))


def table(work):
    with open(work / "detection_comparison.csv") as fh:
        return {r["run"]: r for r in csv.DictReader(fh)}


def test_series_and_legacy_records_both_read(tmp_path):
    work = tmp_path / "work"
    make_run(work, "s2p_series", "series_run_record.json", 7, 20, 8)
    make_run(work, "s2p_legacy", "roi_run_record.json", 3, 15, 15)
    assert C.main([str(tmp_path)]) == 0
    t = table(work)
    assert set(t) == {"series", "legacy"}
    assert int(t["series"]["n_used"]) == 8          # accepted only by default
    assert abs(float(t["series"]["diam_px"]) - 14.0) < 1.0
    assert abs(float(t["legacy"]["diam_px"]) - 6.0) < 1.0


def test_all_roi_counts_every_detected_roi(tmp_path):
    work = tmp_path / "work"
    make_run(work, "s2p_series", "series_run_record.json", 7, 20, 8)
    assert C.main([str(tmp_path), "--all-roi"]) == 0
    with open(work / "detection_comparison_all.csv") as fh:
        row = next(csv.DictReader(fh))
    assert int(row["n_used"]) == 20


def test_no_runs_is_an_error(tmp_path):
    (tmp_path / "work").mkdir()
    assert C.main([str(tmp_path)]) == 2
