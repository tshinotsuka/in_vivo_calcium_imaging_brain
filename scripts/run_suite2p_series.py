#!/usr/bin/env python
"""Register and segment a series of ScanImage acquisitions in one Suite2p run.

Suite2p concatenates every file it is given into a single binary and registers
the whole thing against one reference image, then detects ROIs once on the
result. That is what makes a series comparable: one reference means one
coordinate frame, and one detection pass means one ROI set, so a trace can be
split by acquisition afterwards and the same cell is the same row throughout.
Running Suite2p once per acquisition would produce a different ROI set each
time and the per-acquisition values could not be compared.

Two points that are easy to get wrong:

  file_list  -- the db key that restricts processing to specific files is
                `file_list`. `tiff_list` is not a key; passing it is silently
                ignored and Suite2p processes every tiff in data_path, which
                looks like a working run but concatenates unrelated files.
                The frame-count check at the end catches this.

  nchannels  -- ScanImage writes channels interleaved in one file, and Suite2p
                de-interleaves them itself given `nchannels` and
                `functional_chan` (1-based). Splitting channels beforehand is
                unnecessary.

Example
-------
    python run_suite2p_series.py \
        --dataset <dataset_dir> \
        --pattern 'sub-sk28_ses-01_cond-*_run-*.tif' \
        --functional-chan 1 --torch-device cuda
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import inspect
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

IVWIB_REPO = Path(os.environ.get(
    "IVWIB_REPO", "/media/tshino/DATA/Projects/in_vivo_water_imaging_brain"))
_nd = IVWIB_REPO / "src" / "metadata"
if _nd.is_dir():
    sys.path.insert(0, str(_nd))
try:
    from naming import FILE_RE
except ImportError:
    FILE_RE = None


# Acquisitions that belong before the others, whatever their run numbers say.
# A baseline recorded first is the reference every later acquisition is compared
# against, so it has to sit at the start of the series; the ordering cannot be
# left to the file names alone.
_COND_ORDER = {"baseline": 0, "pre": 0, "ctrl": 0, "control": 0}


def order_key(p: Path):
    """Sort by condition, then run number, then acquisition number.

    Sorting by the trailing acquisition number alone reorders a series whenever
    a run was restarted: a run-01 retaken as _00003 lands after run-05's
    _00001, and the time course silently comes out shuffled. The run number is
    what carries the order, and the condition comes before it so a baseline
    stays first.
    """
    name = p.name
    cond = re.search(r"_cond-([^_]+)", name)
    run = re.search(r"_run-(\d+)", name)
    idx = None
    if FILE_RE is not None:
        m = FILE_RE.match(name)
        if m:
            try:
                idx = int(m.group("idx"))
            except (IndexError, TypeError, ValueError):
                idx = None
    if idx is None:
        nums = re.findall(r"(\d+)", p.stem)
        idx = int(nums[-1]) if nums else 10**9
    c = cond.group(1) if cond else ""
    return (_COND_ORDER.get(c, 1), c, int(run.group(1)) if run else 10**9,
            idx, name)


def apply_overrides(settings: dict, args) -> dict:
    """Overwrite Suite2p's own defaults only where the command line asks to.

    Suite2p's defaults are the single source of truth. Every registration
    argument defaults to None, which means "keep Suite2p's value"; a value is
    written into `settings` only when it was given. The returned dict names
    exactly what was changed, so the run record shows the departures from
    Suite2p and nothing else.

    Holding a second set of defaults here is what broke the December runs:
    this script defaulted to smooth_sigma_time=1.0 and torch_device=cuda while
    Suite2p defaults to 0, and that pair is the one combination Suite2p 1.1.0
    cannot run (see check_device_smoothing).
    """
    reg = settings.setdefault("registration", {})
    nr = reg.get("nonrigid_settings")
    nrt = nr if isinstance(nr, dict) else reg
    over = {}

    def put(target, key, value, name):
        if value is None:
            return
        target[key] = value
        over[name] = value

    put(settings, "torch_device", args.torch_device, "torch_device")
    put(settings, "tau", args.tau, "tau")
    put(reg, "nonrigid", args.nonrigid, "registration.nonrigid")
    put(nrt, "block_size", list(args.block_size) if args.block_size else None,
        "registration.block_size")
    put(nrt, "snr_thresh", args.snr_thresh, "registration.snr_thresh")
    put(nrt, "maxregshiftNR", args.maxregshift_nr, "registration.maxregshiftNR")
    put(reg, "maxregshift", args.maxregshift, "registration.maxregshift")
    put(reg, "smooth_sigma_time", args.smooth_sigma_time,
        "registration.smooth_sigma_time")
    put(reg, "two_step_registration", args.two_step,
        "registration.two_step_registration")
    put(reg, "do_bidiphase", args.do_bidiphase, "registration.do_bidiphase")
    return over


def effective_registration(settings: dict) -> dict:
    """The registration values Suite2p will actually use, after overrides."""
    reg = settings.get("registration", {})
    nr = reg.get("nonrigid_settings")
    nrt = nr if isinstance(nr, dict) else reg
    return {
        "torch_device": settings.get("torch_device"),
        "nonrigid": bool(reg.get("nonrigid", False)),
        "block_size": nrt.get("block_size"),
        "smooth_sigma_time": float(reg.get("smooth_sigma_time", 0) or 0),
        "two_step_registration": bool(reg.get("two_step_registration", False)),
        "do_bidiphase": bool(reg.get("do_bidiphase", False)),
    }


def check_device_smoothing(eff: dict, cuda_available: bool) -> str | None:
    """Return an error message if Suite2p 1.1.0 is certain to fail.

    In suite2p 1.1.0, registration/rigid.py passes the phase-correlation tensor
    to utils.temporal_smooth, which calls scipy's gaussian_filter1d on it. On a
    GPU tensor that raises "can't convert cuda:0 device type tensor to numpy"
    while the reference image is being built. The path is only taken when
    smooth_sigma_time > 0, which is not Suite2p's default.
    """
    if eff["smooth_sigma_time"] <= 0:
        return None
    dev = eff["torch_device"]
    on_gpu = (dev is None and cuda_available) or (dev is not None and "cuda" in str(dev))
    if not on_gpu:
        return None
    return (f"smooth_sigma_time={eff['smooth_sigma_time']:g} on device "
            f"{dev or 'auto (cuda)'} fails in suite2p 1.1.0: temporal_smooth "
            "passes a GPU tensor to scipy.\n  Use --torch-device cpu, or leave "
            "--smooth-sigma-time at Suite2p's default (0).")


def detect_in_movie(args, save_path: Path) -> int:
    """Detect ROIs in a movie that has already been registered.

    Registration is switched off rather than repeated. A denoised movie comes
    out of the same registration as the raw one, so aligning it again would fit
    a second reference and move it relative to the ROI set that every other
    analysis shares.

    With --split-frames the movie is cut into equal pieces and each is detected
    on its own, which is the unpaired route: nothing has to correspond between
    pieces, so a plane that drifted no longer invalidates the comparison. The
    cost is that the populations are different cells, and that detection
    depends on how visible a cell is, so a piece where the preparation was
    dimmer contributes fewer and brighter cells.
    """
    import suite2p
    import tifffile

    src = args.movie.expanduser().resolve()
    if not src.exists():
        print(f"ERROR: no such movie {src}", file=sys.stderr)
        return 2
    with tifffile.TiffFile(src) as tf:
        n_t = len(tf.pages)
        ny, nx = tf.pages[0].shape[:2]
    print(f"movie: {src.name}  {n_t} frames  {ny} x {nx}")

    fs, px = args.fs, args.pixel_size_um
    meta = args.dataset.expanduser().resolve() / "raw" / "metadata.yaml"
    if meta.exists() and (fs is None or px is None):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from run_roi_suite2p import resolve_from_metadata
            info = resolve_from_metadata(meta)
            fs = fs if fs is not None else info.get("fs_hz")
            px = px if px is not None else info.get("pixel_size_um")
        except Exception as e:  # noqa: BLE001
            print(f"metadata unreadable: {e}", file=sys.stderr)
    if fs is None:
        print("ERROR: pass --fs or --dataset", file=sys.stderr)
        return 2

    diameter = args.diameter
    if diameter is None and px:
        diameter = int(round(args.soma_um / px))

    pieces = ([(0, n_t)] if not args.split_frames
              else [(a, min(a + args.split_frames, n_t))
                    for a in range(0, n_t, args.split_frames)
                    if min(a + args.split_frames, n_t) - a >= args.split_frames // 2])
    if len(pieces) > 1:
        print(f"detecting independently in {len(pieces)} piece(s) of "
              f"{args.split_frames} frames")

    params = inspect.signature(suite2p.run_s2p).parameters
    if "settings" not in params:
        print("ERROR: this script targets the suite2p 1.1 API", file=sys.stderr)
        return 2

    mov = tifffile.memmap(str(src))
    ok = 0
    for k, (a, b) in enumerate(pieces, start=1):
        out = save_path if len(pieces) == 1 else save_path / f"piece{k:02d}"
        stage = out / "input"
        stage.mkdir(parents=True, exist_ok=True)
        for old_f in stage.iterdir():
            old_f.unlink()
        chunk = out / "input" / f"{src.stem}_{k:02d}.tif"
        tifffile.imwrite(chunk, np.asarray(mov[a:b]))

        settings = copy.deepcopy(params["settings"].default)
        settings["fs"] = float(fs)
        if args.tau is not None:
            settings["tau"] = args.tau
        if args.torch_device is not None:
            settings["torch_device"] = args.torch_device
        if diameter:
            settings["diameter"] = [float(diameter), float(diameter)]
        run = settings.setdefault("run", {})
        run["do_registration"] = 0          # already registered
        run["do_regmetrics"] = False
        run["do_detection"] = True
        run["do_deconvolution"] = False
        det = settings.setdefault("detection", {})
        det["algorithm"] = args.algorithm
        det["threshold_scaling"] = args.threshold_scaling
        if args.algorithm == "cellpose":
            cp = det.setdefault("cellpose_settings", {})
            cp["img"] = args.cellpose_img
            if args.cellprob_threshold is not None:
                cp["cellprob_threshold"] = args.cellprob_threshold
        else:
            det.setdefault("sparsery_settings", {})["spatial_scale"] = \
                args.spatial_scale
        io_ = settings.setdefault("io", {})
        io_["delete_bin"] = False
        io_["move_bin"] = False

        db = dict(suite2p.default_db())
        db.update(data_path=[str(stage)], file_list=[chunk.name],
                  nplanes=1, nchannels=1, functional_chan=1,
                  save_path0=str(out), keep_movie_raw=False)
        print(f"\n[{k}/{len(pieces)}] frames [{a} .. {b - 1}] -> {out}")
        suite2p.run_s2p(db=db, settings=settings)

        plane = out / "suite2p" / "plane0"
        if not plane.exists():
            cands = sorted(out.glob("**/plane0"))
            if cands:
                plane = cands[0]
        F = np.load(plane / "F.npy")
        iscell = np.load(plane / "iscell.npy")
        print(f"  {F.shape[0]} ROIs, classifier accepts "
              f"{int(iscell[:, 0].sum())}, {F.shape[1]} timepoints")
        if F.shape[1] != b - a:
            print(f"  ERROR: {F.shape[1]} timepoints for {b - a} frames",
                  file=sys.stderr)
            return 2
        with open(out / "frame_ledger.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["source_file", "frame_start", "frame_end", "n_frames"])
            w.writerow([f"{src.stem}_{k:02d}", 0, b - a - 1, b - a])
        chunk.unlink(missing_ok=True)
        ok += 1

    with open(save_path / "movie_detect_record.json", "w") as fh:
        json.dump({"date_run": dt.date.today().isoformat(), "movie": str(src),
                   "n_frames": n_t, "frame_shape_px": [int(ny), int(nx)],
                   "fs_hz": float(fs), "registration": "off (already registered)",
                   "pieces": [[int(a), int(b)] for a, b in pieces],
                   "diameter": diameter, "algorithm": args.algorithm},
                  fh, indent=2)
    print(f"\ndetected in {ok} piece(s); wrote movie_detect_record.json")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="one Suite2p run over a series of acquisitions",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--pattern", default="*.tif", help="glob inside raw/")
    p.add_argument("--movie", type=Path, default=None,
                   help="detect in this TIFF instead of the dataset's raw "
                        "files, with registration switched off. For a movie "
                        "that has already been registered -- a denoised one, "
                        "say -- running registration again would align it to "
                        "a second reference and shift it away from the ROIs "
                        "everything else uses")
    p.add_argument("--split-frames", type=int, default=None,
                   help="with --movie, treat every N frames as a separate "
                        "acquisition and detect in each independently. This is "
                        "the unpaired route: no cell has to correspond between "
                        "acquisitions, so it survives a plane that drifted")
    p.add_argument("--cond", default=None,
                   help="comma-separated conditions to keep, in this order "
                        "(e.g. 'baseline,wi'). Overrides --exclude-cond")
    p.add_argument("--exclude-cond", default="qc",
                   help="comma-separated conditions to drop. Alignment and "
                        "focus checks live under the same subject and match "
                        "the same glob, but they are short, often a different "
                        "frame size, and are not part of the series")
    p.add_argument("--min-frames", type=int, default=100,
                   help="drop acquisitions shorter than this. An aborted "
                        "recording of a few frames has no usable baseline and "
                        "would still become its own acquisition in the ledger")
    p.add_argument("--save-path", type=Path, default=None)
    p.add_argument("--fs", type=float, default=None)
    p.add_argument("--pixel-size-um", type=float, default=None)
    p.add_argument("--nchannels", type=int, default=None,
                   help="channels interleaved in each file (default: from metadata.yaml)")
    p.add_argument("--functional-chan", type=int, default=1,
                   help="1-based channel used for detection")
    p.add_argument("--soma-um", type=float, default=15.0)
    p.add_argument("--diameter", type=int, default=None)
    p.add_argument("--algorithm", default="cellpose",
                   choices=["cellpose", "sparsery", "sourcery"])
    p.add_argument("--cellpose-img", default="meanImg",
                   choices=["meanImg", "max_proj", "max_proj / meanImg"])
    p.add_argument("--cellprob-threshold", type=float, default=None)
    p.add_argument("--spatial-scale", type=int, default=0, choices=[0, 1, 2, 3, 4])
    p.add_argument("--threshold-scaling", type=float, default=1.0)
    p.add_argument("--denoise", action="store_true",
                   help="PCA-denoise the binned movie before detection "
                        "(sparsery only). This affects which ROIs are found and "
                        "nothing else: the extracted traces are still the raw "
                        "weighted pixel sums, so it does not improve event "
                        "detection downstream")
    p.add_argument("--denoise-block-size", type=int, nargs=2, default=None,
                   metavar=("Y", "X"))
    p.add_argument("--nbins", type=int, default=None,
                   help="max binned frames used for detection")
    # Registration arguments default to None = keep Suite2p's own value.
    # See apply_overrides; the run record lists only what was changed.
    p.add_argument("--tau", type=float, default=None,
                   help="stored for provenance; deconvolution is not used "
                        "(default: Suite2p's)")
    p.add_argument("--nonrigid", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="piecewise-rigid pass after the rigid one. Suite2p "
                        "enables it by default; --no-nonrigid gives rigid only")
    p.add_argument("--block-size", type=int, nargs=2, default=None,
                   metavar=("Y", "X"),
                   help="non-rigid block size in pixels. Suite2p's default of "
                        "128 leaves a single block on a 128-pixel field, which "
                        "is just the rigid shift again; 32 or 48 gives a real "
                        "grid. Required for non-rigid on a small field")
    p.add_argument("--snr-thresh", type=float, default=None,
                   help="a block whose correlation peak is weaker than this "
                        "keeps the rigid shift instead of its own. Raise it at "
                        "low signal-to-noise, where a per-block estimate "
                        "follows the noise")
    p.add_argument("--maxregshift-nr", type=float, default=None,
                   help="largest shift a single block may take, in pixels")
    p.add_argument("--nonrigid-min-size", type=int, default=256,
                   help="fields smaller than this need an explicit --block-size "
                        "for non-rigid registration (a check of this script, "
                        "not a Suite2p setting)")
    p.add_argument("--maxregshift", type=float, default=None)
    p.add_argument("--smooth-sigma-time", type=float, default=None,
                   help="temporal smoothing for SHIFT ESTIMATION only; the saved "
                        "data is not smoothed. Helps at low SNR. Values > 0 fail "
                        "on cuda in suite2p 1.1.0")
    p.add_argument("--two-step", action=argparse.BooleanOptionalAction,
                   default=None)
    p.add_argument("--do-bidiphase", action=argparse.BooleanOptionalAction,
                   default=None)
    p.add_argument("--torch-device", default=None,
                   help="cpu or cuda (default: Suite2p's choice)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    ds = args.dataset.expanduser().resolve()
    raw = ds / "raw"
    save_path = (args.save_path or ds / "work" / "s2p_series").expanduser().resolve()

    # --- detect in a movie that is already registered -----------------------
    if args.movie is not None:
        return detect_in_movie(args, save_path)

    files = sorted(raw.glob(args.pattern), key=order_key)
    if not files:
        print(f"ERROR: no files matched {args.pattern!r} under {raw}",
              file=sys.stderr)
        return 2

    # --- keep only the conditions that make up the series -------------------
    # A QC or alignment recording sits in the same folder under the same
    # subject and matches the same glob, but it is not part of the series:
    # including it puts a different field, and often a different frame size,
    # into the shared registration reference.
    def cond_of(f):
        m = re.search(r"_cond-([^_]+)", f.name)
        return m.group(1) if m else ""

    dropped = []
    if args.cond:
        want = [c.strip() for c in args.cond.split(",") if c.strip()]
        rank = {c: i for i, c in enumerate(want)}
        keep = [f for f in files if cond_of(f) in rank]
        dropped += [(f, "condition not in --cond") for f in files
                    if cond_of(f) not in rank]
        files = sorted(keep, key=lambda f: (rank[cond_of(f)], order_key(f)))
    elif args.exclude_cond:
        drop = {c.strip() for c in args.exclude_cond.split(",") if c.strip()}
        dropped += [(f, "excluded condition") for f in files
                    if cond_of(f) in drop]
        files = [f for f in files if cond_of(f) not in drop]
    if not files:
        print("ERROR: every file was excluded by --cond / --exclude-cond",
              file=sys.stderr)
        return 2

    # --- acquisition parameters ---------------------------------------------
    fs, px, nch = args.fs, args.pixel_size_um, args.nchannels
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    meta_path = raw / "metadata.yaml"
    if meta_path.exists():
        try:
            from run_roi_suite2p import resolve_from_metadata
            info = resolve_from_metadata(meta_path)
            fs = fs if fs is not None else info.get("fs_hz")
            px = px if px is not None else info.get("pixel_size_um")
            if nch is None and info.get("n_channels"):
                nch = int(round(float(info["n_channels"])))
            print(f"metadata: fs={fs}  pixel_size_um={px}  n_channels={nch}")
        except Exception as e:  # noqa: BLE001
            print(f"metadata unreadable: {e}", file=sys.stderr)
    if fs is None:
        print("ERROR: frame rate unresolved; pass --fs", file=sys.stderr)
        return 2
    nch = nch or 1
    if not 1 <= args.functional_chan <= nch:
        print(f"ERROR: --functional-chan {args.functional_chan} outside 1..{nch}",
              file=sys.stderr)
        return 2

    # --- inputs and expected frame count ------------------------------------
    import tifffile

    if args.min_frames > 0:
        keep, short = [], []
        for f in files:
            with tifffile.TiffFile(f) as tf:
                pages = len(tf.pages)
            (keep if pages // max(nch, 1) >= args.min_frames
             else short).append(f)
        dropped += [(f, f"fewer than {args.min_frames} frames") for f in short]
        files = keep
        if not files:
            print(f"ERROR: every file is shorter than --min-frames "
                  f"{args.min_frames}", file=sys.stderr)
            return 2

    if dropped:
        print(f"\nexcluded {len(dropped)} file(s):")
        for f, why in sorted(dropped, key=lambda x: x[0].name):
            print(f"  {f.name:54s} {why}")

    ledger, total, shapes = [], 0, set()
    conds = [re.search(r"_cond-([^_]+)", f.name) for f in files]
    conds = [c.group(1) if c else "?" for c in conds]
    if len(set(conds)) > 1:
        print("\nconditions in order: " + " -> ".join(dict.fromkeys(conds)))
    print(f"\ninputs from {raw}")
    for f in files:
        with tifffile.TiffFile(f) as tf:
            pages = len(tf.pages)
            shapes.add(tf.pages[0].shape[:2])
        if pages % nch:
            print(f"ERROR: {f.name}: {pages} pages not divisible by nchannels={nch}",
                  file=sys.stderr)
            return 2
        n = pages // nch
        ledger.append({"source_file": f.name, "frame_start": total,
                       "frame_end": total + n - 1, "n_frames": n})
        print(f"  {f.name:52s} {n:6d} frames  [{total} .. {total + n - 1}]")
        total += n
    if len(shapes) > 1:
        print(f"\nERROR: the selected files are not all the same size: "
              f"{shapes}.\n  One registration reference cannot span two frame "
              "sizes. Narrow the\n  selection with --cond, or widen "
              "--exclude-cond.", file=sys.stderr)
        return 2
    ny, nx = shapes.pop()
    print(f"  total {total} frames = {total / fs / 60:.1f} min at {fs:.4g} Hz, "
          f"{ny} x {nx} px")

    # --- settings: Suite2p's defaults, then only the requested overrides -----
    import suite2p
    params = inspect.signature(suite2p.run_s2p).parameters
    if "settings" not in params:
        print("ERROR: this script targets the suite2p 1.1 API", file=sys.stderr)
        return 2
    settings = copy.deepcopy(params["settings"].default)
    overrides = apply_overrides(settings, args)
    eff = effective_registration(settings)
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        cuda_ok = False
    msg = check_device_smoothing(eff, cuda_ok)
    if msg:
        print(f"\nERROR: {msg}", file=sys.stderr)
        return 2

    nonrigid = eff["nonrigid"]
    block = tuple(args.block_size) if args.block_size else None
    if nonrigid and min(ny, nx) < args.nonrigid_min_size:
        if block is None and not args.force:
            print(f"\nERROR: non-rigid registration on a {ny}x{nx} field needs an "
                  "explicit --block-size.\n  Suite2p's default of 128 leaves one "
                  "block on a field this size, which just\n  repeats the rigid "
                  "shift. Try --block-size 32 32 (a 4x4 grid here) or 48 48.",
                  file=sys.stderr)
            return 2
        if block is not None:
            grid = (ny / block[0], nx / block[1])
            print(f"\nnon-rigid: {block[0]}x{block[1]} blocks, about "
                  f"{grid[0]:.1f}x{grid[1]:.1f} of them across the field")
            if min(grid) < 2:
                print("  fewer than two blocks in a dimension: this is close to "
                      "a rigid shift.\n  Use a smaller --block-size for a real "
                      "grid.", file=sys.stderr)

    diameter = args.diameter
    if diameter is None and px:
        diameter = int(round(args.soma_um / px))
    if px:
        print(f"\nscale: {px:.3g} um/px -> FOV {nx * px:.0f} x {ny * px:.0f} um; "
              f"a {args.soma_um:g} um soma spans {args.soma_um / px:.1f} px")

    print("\nregistration (Suite2p defaults unless marked *):")
    for k, v in eff.items():
        key = k if k == "torch_device" else f"registration.{k}"
        star = " *" if key in overrides else ""
        print(f"  {k:22s} {v}{star}")

    if args.dry_run:
        print(f"\n--dry-run: would write to {save_path}")
        print(f"  registration: {'rigid then non-rigid' if nonrigid else 'rigid'}, one reference "
              f"across all {len(files)} acquisition(s)")
        print(f"  detection: {args.algorithm}, diameter={diameter}")
        return 0

    settings["fs"] = float(fs)
    if diameter:
        settings["diameter"] = [float(diameter), float(diameter)]

    run = settings.setdefault("run", {})
    run["do_registration"] = 1
    run["do_regmetrics"] = total >= 1500   # registration metrics need >=1500 frames
    run["do_detection"] = True
    run["do_deconvolution"] = False        # not part of this pipeline

    # registration settings were already resolved by apply_overrides

    det = settings.setdefault("detection", {})
    det["algorithm"] = args.algorithm
    det["threshold_scaling"] = args.threshold_scaling
    if args.denoise:
        if args.algorithm != "sparsery":
            print("NOTE: denoise applies to sparsery only; ignored for "
                  f"{args.algorithm}", file=sys.stderr)
        det["denoise"] = True
        if args.denoise_block_size:
            det["block_size"] = tuple(args.denoise_block_size)
    if args.nbins:
        det["nbins"] = args.nbins
    if args.algorithm == "cellpose":
        cp = det.setdefault("cellpose_settings", {})
        cp["img"] = args.cellpose_img
        if args.cellprob_threshold is not None:
            cp["cellprob_threshold"] = args.cellprob_threshold
    else:
        det.setdefault("sparsery_settings", {})["spatial_scale"] = args.spatial_scale

    io_ = settings.setdefault("io", {})
    io_["delete_bin"] = False
    io_["move_bin"] = False

    save_path.mkdir(parents=True, exist_ok=True)

    # Stage the chosen files in a directory of their own, as symlinks.
    #
    # `file_list` is the documented way to restrict which files Suite2p reads,
    # and it is not reliable here: a run that selected 24000 frames came back
    # with 28173, having also read the QC recordings that share the folder. A
    # directory containing nothing else cannot be over-read whatever the key
    # does, and the frame-count check at the end still verifies it.
    stage = save_path / "input"
    if stage.exists():
        for old_link in stage.iterdir():
            old_link.unlink()
    stage.mkdir(parents=True, exist_ok=True)
    staged = []
    for f in files:
        link = stage / f.name
        link.symlink_to(f.resolve())
        staged.append(link)
    print(f"staged {len(staged)} file(s) in {stage}")

    db = dict(suite2p.default_db())
    db.update(
        data_path=[str(stage)],
        file_list=[f.name for f in staged],  # belt and braces; the directory
                                             # is what actually guarantees it
        save_path0=str(save_path),
        nplanes=1,
        nchannels=nch,
        functional_chan=args.functional_chan,
        keep_movie_raw=eff["two_step_registration"],
    )

    print(f"\nrunning Suite2p on {eff['torch_device'] or 'auto'}")
    print(f"  {len(files)} file(s), one reference, "
          + ("rigid then non-rigid" if nonrigid else "rigid")
          + (", two-step" if eff["two_step_registration"] else ""))
    print(f"  nchannels={nch}  functional_chan={args.functional_chan}")
    print(f"  detection={args.algorithm}  diameter={settings.get('diameter')}"
          + ("  denoise=True" if det.get("denoise") else ""))
    suite2p.run_s2p(db=db, settings=settings)

    # --- outputs -------------------------------------------------------------
    plane = save_path / "suite2p" / "plane0"
    if not plane.exists():
        cands = sorted(save_path.glob("**/plane0"))
        if cands:
            plane = cands[0]
    F = np.load(plane / "F.npy")
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    iscell = np.load(plane / "iscell.npy")
    print(f"\noutputs in {plane}")
    print(f"detected {len(stat)} ROIs; classifier accepts {int(iscell[:, 0].sum())}")
    print(f"F shape {F.shape}")

    if F.shape[1] != total:
        print(f"\nERROR: {F.shape[1]} timepoints but the selected inputs hold "
              f"{total} frames.\n  Suite2p read {F.shape[1] - total} frames "
              "that were not selected, despite the staged\n  input directory. "
              f"Check what is inside {stage}.", file=sys.stderr)
        return 2

    # registration quality, per acquisition
    regp = plane / "reg_outputs.npy"
    reg_out = np.load(regp, allow_pickle=True).item() if regp.exists() else {}
    if not reg_out and (plane / "ops.npy").exists():
        reg_out = np.load(plane / "ops.npy", allow_pickle=True).item()

    xo, yo = reg_out.get("xoff"), reg_out.get("yoff")
    corr = reg_out.get("corrXY")
    if xo is not None:
        print("\nregistration per acquisition "
              "(shift magnitude and correlation with the shared reference):")
        for row in ledger:
            a, b = row["frame_start"], row["frame_end"] + 1
            mag = float(np.max(np.hypot(np.asarray(xo)[a:b], np.asarray(yo)[a:b])))
            c = float(np.mean(np.asarray(corr)[a:b])) if corr is not None else float("nan")
            row["max_shift_px"] = round(mag, 2)
            row["mean_corrXY"] = round(c, 4)
            print(f"  {row['source_file'][:46]:46s} max |shift| {mag:5.2f} px   "
                  f"corrXY {c:.4f}")
        cs = [r["mean_corrXY"] for r in ledger if "mean_corrXY" in r]
        if cs and (max(cs) - min(cs)) > 0.05:
            print("\n  corrXY differs noticeably between acquisitions: the field moved\n"
                  "  between runs, or drifted axially. Two-dimensional registration\n"
                  "  cannot correct axial movement, so treat a declining corrXY as a\n"
                  "  candidate explanation for any decline in fluorescence.")
    if reg_out.get("bidiphase"):
        print(f"\nbidirectional phase offset: {reg_out['bidiphase']} px")
    if reg_out.get("xrange") is not None:
        print(f"valid region: x {list(reg_out['xrange'])}  y {list(reg_out['yrange'])}")

    with open(save_path / "frame_ledger.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ledger[0].keys()))
        w.writeheader()
        w.writerows(ledger)

    with open(save_path / "series_run_record.json", "w") as fh:
        json.dump({
            "date_run": dt.date.today().isoformat(),
            "dataset": str(ds), "inputs": [f.name for f in files],
            "n_frames": total, "frame_shape_px": [int(ny), int(nx)],
            "fs_hz": float(fs), "pixel_size_um": float(px) if px else None,
            "nchannels": nch, "functional_chan": args.functional_chan,
            "excluded": [{"file": f.name, "reason": w} for f, w in dropped],
            "n_roi_detected": int(len(stat)),
            "n_roi_iscell": int(iscell[:, 0].sum()),
            "ledger": ledger,
            "overrides_of_suite2p_defaults": json.loads(
                json.dumps(overrides, default=str)),
            "settings": json.loads(json.dumps(settings, default=str)),
            "python": sys.version.split()[0],
            "note": "single registration reference and single detection pass across "
                    "all acquisitions; deconvolution disabled.",
        }, fh, indent=2)
    print(f"\nwrote {save_path / 'frame_ledger.csv'} and series_run_record.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
