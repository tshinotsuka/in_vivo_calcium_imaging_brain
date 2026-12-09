"""Play two imaging datasets side by side at the same physical scale and in real time.

Each panel is resampled so that one screen pixel is the same size in um in
both panels. A 128 x 128 galvo field therefore appears smaller than a
512 x 512 resonant field when it covers less tissue. Each panel is also shown
in real time: every output frame shows the newest source frame recorded up
to that moment (sample and hold), so a slower scanner updates visibly less
often.

Inputs are either a Suite2p plane folder (ops.npy + data.bin, registered) or
a raw ScanImage TIFF. Raw TIFFs are read page by page for the clip only.

Usage:
    python scripts/make_scan_compare_movie.py \
        --a <plane0 dir or .tif> --a-um 0.995 --a-label "resonant" \
        --b <plane0 dir or .tif> --b-um 1.99  --b-label "galvo" \
        --start 60 --dur 20 --out compare.mp4

Options:
    --a-fs / --b-fs   frame rate in Hz (default: ops["fs"] or the TIFF header)
    --a-nch / --a-ch  channels in a raw TIFF and the one to show (0-based)
    --fps             output frame rate (default 30)
    --interp          nearest (default; keeps source pixels visible) or bilinear
    --still           also write the first output frame as PNG
    --mean            instead of a movie, one still: the mean image over the same
                      time window (--start, --dur) in both datasets
                      (layout PNG + one PNG per panel at the same um/px)
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------- reading ----------

class Source:
    """One dataset: frames on demand, frame rate, pixel size, label."""

    def __init__(self, path, um, label, fs=None, nch=1, ch=0):
        self.path, self.um, self.label = Path(path), um, label
        if self.path.suffix.lower() in (".tif", ".tiff"):
            import tifffile
            self.tif = tifffile.TiffFile(self.path)
            self.nch, self.ch = nch, ch
            md = self.tif.scanimage_metadata or {}
            hdr_fs = md.get("FrameData", {}).get("SI.hRoiManager.scanFrameRate")
            self.fs = float(fs or hdr_fs or 0)
            self.shape = self.tif.pages[0].shape
            self.mov = None
        else:
            ops = np.load(self.path / "ops.npy", allow_pickle=True).item()
            self.ops = ops
            self.fs = float(fs or ops.get("fs") or 0)
            self.shape = (ops["Ly"], ops["Lx"])
            self.mov = np.memmap(self.path / "data.bin", dtype=np.int16, mode="r",
                                 shape=(ops["nframes"], *self.shape))
            self.tif = None
        if not self.fs:
            raise SystemExit(f"{self.path}: frame rate unknown, pass --a-fs/--b-fs")

    def frames(self, i0, i1):
        if self.mov is not None:
            return np.asarray(self.mov[i0:i1], dtype=np.float32)
        idx = range(i0 * self.nch + self.ch, i1 * self.nch + self.ch, self.nch)
        return np.stack([self.tif.pages[i].asarray() for i in idx]).astype(np.float32)

    def n_frames(self):
        if self.mov is not None:
            return self.mov.shape[0]
        return len(self.tif.pages) // self.nch

    def mean_image(self, i0, i1, chunk=500):
        """Mean of frames i0..i1-1, read in chunks."""
        if i1 > self.n_frames():
            raise SystemExit(f"{self.path}: window needs frame {i1 - 1}, "
                             f"recording has {self.n_frames()}")
        acc = np.zeros(self.shape, np.float64)
        for c in range(i0, i1, chunk):
            acc += self.frames(c, min(c + chunk, i1)).sum(axis=0, dtype=np.float64)
        return (acc / (i1 - i0)).astype(np.float32)


# ---------- drawing ----------

def resample(img, factor, interp):
    h, w = img.shape
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    mode = Image.NEAREST if interp == "nearest" else Image.BILINEAR
    return np.asarray(Image.fromarray(img).resize(size, mode))


def to_uint8(img, lo, hi, gamma=1.0):
    return (np.clip((img - lo) / (hi - lo), 0, 1) ** gamma * 255).astype(np.uint8)


def colorbar(draw, x, y, h, width, lo, hi, gamma, font):
    """Vertical bar: display level 255 at top, 0 at bottom; ticks in data units."""
    for r in range(h):
        draw.line([(x, y + r), (x + width - 1, y + r)], fill=round(255 * (1 - r / (h - 1))))
    draw.rectangle([x, y, x + width - 1, y + h - 1], outline=128)
    for frac in (1.0, 0.5, 0.0):                       # display level as a fraction
        val = lo + (hi - lo) * frac ** (1.0 / gamma)   # data value at that level
        ty = y + round((1 - frac) * (h - 1))
        draw.line([(x + width, ty), (x + width + 4, ty)], fill=255)
        draw.text((x + width + 7, ty), f"{val:.0f}", fill=255, font=font, anchor="lm")


def label_block(src, n_px):
    fov = n_px[1] * src.um, n_px[0] * src.um
    shown = getattr(src, "rate", src.fs)
    rate = f"{src.fs:.1f} Hz"
    if getattr(src, "mean_note", None):
        rate += f" (mean of {src.k} frames, {src.k / src.fs:.0f} s)"
    elif shown < src.fs - 1e-6:
        rate += f" (shown {shown:.1f} Hz)"
    return [src.label,
            f"{rate}   {n_px[1]} x {n_px[0]} px",
            f"{src.um:.2f} um/px   FOV {fov[0]:.0f} x {fov[1]:.0f} um"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("a", "b"):
        ap.add_argument(f"--{k}", required=True)
        ap.add_argument(f"--{k}-um", type=float, required=True, help="um per pixel")
        ap.add_argument(f"--{k}-label", default=k.upper())
        ap.add_argument(f"--{k}-fs", type=float)
        ap.add_argument(f"--{k}-nch", type=int, default=1)
        ap.add_argument(f"--{k}-ch", type=int, default=0)
        ap.add_argument(f"--{k}-range", help="display range 'lo,hi' in data units (default: auto)")
    ap.add_argument("--start", type=float, default=0.0, help="clip start, s")
    ap.add_argument("--dur", type=float, default=20.0, help="clip length, s")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--interp", choices=("nearest", "bilinear"), default="nearest")
    ap.add_argument("--scalebar-um", type=float, default=100.0)
    ap.add_argument("--out", type=Path, default=Path("scan_compare.mp4"))
    ap.add_argument("--still", action="store_true")
    ap.add_argument("--mean", action="store_true",
                    help="write one still of the mean over --start..--start+--dur instead of a movie "
                         "(PNG of the layout plus one PNG per panel)")
    ap.add_argument("--bin", type=int, default=3,
                    help="average every N source frames into one displayed frame (both panels "
                         "use the same N, so noise drops equally and the speed ratio is kept); 1 = off")
    ap.add_argument("--tavg-s", type=float, default=0.0,
                    help="alternative: causal running mean over this many seconds; 0 = off")
    ap.add_argument("--font-size", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=0.5,
                    help="display gamma; 0.5 (square root) evens out shot noise across "
                         "dim and bright regions; 1 = linear")
    ap.add_argument("--sigma-um", type=float, default=0.0,
                    help="spatial Gaussian blur for display, same physical width (um) in "
                         "both panels; 0 = off")
    ap.add_argument("--pct", default="0.5,99.7",
                    help="auto range: low,high percentiles of the displayed frames")
    a = ap.parse_args()
    if a.bin > 1 and a.tavg_s > 0:
        raise SystemExit("use either --bin or --tavg-s, not both")

    srcs = [Source(getattr(a, k), getattr(a, f"{k}_um"), getattr(a, f"{k}_label"),
                   getattr(a, f"{k}_fs"), getattr(a, f"{k}_nch"), getattr(a, f"{k}_ch"))
            for k in ("a", "b")]
    target_um = min(s.um for s in srcs)          # finest pixel sets the screen scale
    t_out = a.start + np.arange(int(round(a.dur * a.fps))) / a.fps
    if a.mean:
        t_out = np.array([a.start])

    # load the clip of each source; display = causal running mean over the same
    # time window in both panels (single frames are shot-noise limited)
    clips, idx_maps, ranges = [], [], []
    p_lo, p_hi = (float(v) for v in a.pct.split(","))
    for key, s in zip(("a", "b"), srcs):
        idx = np.floor(t_out * s.fs + 1e-9).astype(int)   # newest frame recorded by t
        if a.mean:                                     # same time window in both
            i0 = int(round(a.start * s.fs))
            i1 = int(round((a.start + a.dur) * s.fs))
            clip = s.mean_image(i0, i1)[None]
            s.k, s.rate, s.mean_note = i1 - i0, s.fs, f"frames {i0}..{i1 - 1}"
        elif a.bin > 1:                                      # non-overlapping blocks of N frames
            N = a.bin
            b = np.maximum((idx + 1) // N - 1, 0)          # newest block completed by t
            i0, i1 = b.min() * N, (b.max() + 1) * N
            raw = s.frames(i0, i1)
            if len(raw) < i1 - i0:
                raise SystemExit(f"{s.path}: clip runs past the end of the recording")
            blocks = raw.reshape(-1, N, *raw.shape[1:]).mean(axis=1)
            clip = blocks[b - b.min()]
            s.k, s.rate = N, s.fs / N
        else:
          k = max(1, int(round(a.tavg_s * s.fs)))          # frames in the window
          s.k, s.rate = k, s.fs
          i0, i1 = max(0, idx.min() - k + 1), idx.max() + 1
          raw = s.frames(i0, i1)
          if len(raw) < i1 - i0:
              raise SystemExit(f"{s.path}: clip runs past the end of the recording")
          cs = np.cumsum(raw, axis=0, dtype=np.float64)
          cs = np.concatenate([np.zeros((1, *raw.shape[1:])), cs])
          j = idx - i0                                       # index of newest frame in raw
          lo_j = np.maximum(j - k + 1, 0)
          clip = ((cs[j + 1] - cs[lo_j]) / (j + 1 - lo_j)[:, None, None]).astype(np.float32)
        if a.sigma_um > 0:                             # same blur in um, so in px it differs
            from scipy.ndimage import gaussian_filter
            sp = a.sigma_um / s.um
            clip = gaussian_filter(clip, sigma=(0, sp, sp))
        clips.append(clip)
        idx_maps.append(np.arange(len(t_out)))
        user = getattr(a, f"{key}_range")
        if user:
            lo, hi = (float(v) for v in user.split(","))
        else:                                          # each panel on its own scale
            sample = clip[:: max(1, len(clip) // 50)]
            lo, hi = np.percentile(sample, [p_lo, p_hi])
        ranges.append((lo, hi))
        what = (f"mean image of {s.k} frames" if a.mean
                else f"display: mean of {s.k} frame(s), updates at {s.rate:.1f} Hz")
        print(f"{s.label}: {s.fs:.2f} Hz, frames {i0}..{i1 - 1}, {what}, "
              f"scale x{s.um / target_um:.3f}, range {lo:.0f}..{hi:.0f}")

    # layout: panels side by side, bottom-aligned, text above
    sizes = [(round(s.shape[0] * s.um / target_um), round(s.shape[1] * s.um / target_um))
             for s in srcs]
    fsz = a.font_size
    gap, text_h, pad = 40, 3 * (fsz + 6) + 10, 20
    top = fsz + 14
    H = max(h for h, _ in sizes) + text_h + 2 * pad + top
    H = -(-H // 16) * 16                                # H.264 likes multiples of 16
    try:
        font = ImageFont.load_default(size=fsz)
    except TypeError:                                   # Pillow < 10.1
        font = ImageFont.load_default()
    try:
        small = ImageFont.load_default(size=round(fsz * 0.8))
    except TypeError:
        small = font
    bar_px = round(a.scalebar_um / target_um)
    cb_gap, cb_w = 8, 14
    tick_w = [int(max(small.getlength(f"{v:.0f}") for v in r)) + 12 for r in ranges]
    # each slot: image + colorbar + tick labels, or the longest label line if wider
    slots = [max(w + cb_gap + cb_w + tw,
                 int(max(font.getlength(l) for l in label_block(s, s.shape))) + 4)
             for s, (_, w), tw in zip(srcs, sizes, tick_w)]
    W = sum(slots) + gap + 2 * pad
    W = -(-W // 16) * 16

    import imageio.v2 as imageio
    try:
        import imageio_ffmpeg  # noqa: F401  (without it imageio silently picks another writer)
    except ImportError:
        raise SystemExit("imageio-ffmpeg is missing: pip install imageio-ffmpeg")
    writer = None if a.mean else imageio.get_writer(
        a.out, format="FFMPEG", fps=a.fps, codec="libx264", quality=None,
        macro_block_size=1, ffmpeg_params=["-preset", "veryfast", "-crf", "18"])
    for n, t in enumerate(t_out):
        canvas = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(canvas)
        x = pad
        for s, clip, im, (lo, hi), (h, w), slot in zip(srcs, clips, idx_maps, ranges, sizes, slots):
            frame = resample(to_uint8(clip[im[n]], lo, hi, a.gamma), s.um / target_um, a.interp)
            y = H - pad - h
            canvas.paste(Image.fromarray(frame), (x, y))
            if a.mean and n == 0:                      # one file per panel, same um/px
                tag = "".join(ch if ch.isalnum() else "_" for ch in s.label).strip("_")
                Image.fromarray(frame).save(a.out.with_name(f"{a.out.stem}_{tag}.png"))
            for k, line in enumerate(label_block(s, s.shape)):
                draw.text((x, y - text_h + 4 + (fsz + 6) * k), line, fill=255, font=font)
            draw.rectangle([x + w - bar_px - 10, y + h - 16, x + w - 10, y + h - 12], fill=255)
            draw.text((x + w - 10 - bar_px / 2, y + h - 20), f"{a.scalebar_um:.0f} um",
                      fill=255, font=small, anchor="mb")
            colorbar(draw, x + w + cb_gap, y, h, cb_w, lo, hi, a.gamma, small)
            x += slot + gap
        if a.mean:
            note = f"   mean image of {a.dur:g} s (from t = {a.start:g} s)"
        elif a.bin > 1:
            note = f"   display: mean of every {a.bin} frames"
        elif a.tavg_s > 0:
            note = f"   display: {a.tavg_s * 1000:.0f} ms running mean"
        else:
            note = ""
        note += f", gamma {a.gamma:g}" if a.gamma != 1 else ""
        note += f", blur {a.sigma_um:g} um" if a.sigma_um > 0 else ""
        note += "   |   colorbar: F (a.u.), own scale"
        head = "" if a.mean else f"t = {t - a.start:5.2f} s  (real time)"
        draw.text((pad, 6), f"{head}{note}".strip(), fill=255, font=font)
        if a.mean:
            canvas.save(a.out.with_suffix(".png"))
            print(f"wrote {a.out.with_suffix('.png')} and one PNG per panel ({W} x {H} px)")
            for s, (lo, hi) in zip(srcs, ranges):
                print(f"  {s.label}: {s.mean_note}, display range {lo:.0f}..{hi:.0f}, gamma {a.gamma:g}")
            return
        rgb = np.repeat(np.asarray(canvas)[..., None], 3, axis=2)
        writer.append_data(rgb)
        if n == 0 and a.still:
            canvas.save(a.out.with_suffix(".png"))
    writer.close()
    print(f"wrote {a.out}  ({W} x {H} px, {len(t_out)} frames at {a.fps:g} fps)")


if __name__ == "__main__":
    main()
