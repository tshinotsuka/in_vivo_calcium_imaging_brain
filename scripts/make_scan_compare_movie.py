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


# ---------- drawing ----------

def resample(img, factor, interp):
    h, w = img.shape
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    mode = Image.NEAREST if interp == "nearest" else Image.BILINEAR
    return np.asarray(Image.fromarray(img).resize(size, mode))


def to_uint8(img, lo, hi):
    return (np.clip((img - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def label_block(src, n_px):
    fov = n_px[1] * src.um, n_px[0] * src.um
    return [src.label,
            f"{src.fs:.1f} Hz   {n_px[1]} x {n_px[0]} px",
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
    ap.add_argument("--start", type=float, default=0.0, help="clip start, s")
    ap.add_argument("--dur", type=float, default=20.0, help="clip length, s")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--interp", choices=("nearest", "bilinear"), default="nearest")
    ap.add_argument("--scalebar-um", type=float, default=100.0)
    ap.add_argument("--out", type=Path, default=Path("scan_compare.mp4"))
    ap.add_argument("--still", action="store_true")
    a = ap.parse_args()

    srcs = [Source(getattr(a, k), getattr(a, f"{k}_um"), getattr(a, f"{k}_label"),
                   getattr(a, f"{k}_fs"), getattr(a, f"{k}_nch"), getattr(a, f"{k}_ch"))
            for k in ("a", "b")]
    target_um = min(s.um for s in srcs)          # finest pixel sets the screen scale
    t_out = a.start + np.arange(int(round(a.dur * a.fps))) / a.fps

    # load the clip of each source, contrast from its clip mean
    clips, idx_maps, ranges = [], [], []
    for s in srcs:
        idx = np.floor(t_out * s.fs + 1e-9).astype(int)   # newest frame recorded by t
        i0, i1 = idx.min(), idx.max() + 1
        clip = s.frames(i0, i1)
        if len(clip) < i1 - i0:
            raise SystemExit(f"{s.path}: clip runs past the end of the recording")
        clips.append(clip)
        idx_maps.append(idx - i0)
        lo, hi = np.percentile(clip.mean(0), [1, 99.7])
        ranges.append((lo, hi))
        print(f"{s.label}: {s.fs:.2f} Hz, frames {i0}..{i1 - 1} "
              f"({i1 - i0} source frames for {len(t_out)} output frames), "
              f"scale x{s.um / target_um:.3f}")

    # layout: panels side by side, bottom-aligned, text above
    sizes = [(round(s.shape[0] * s.um / target_um), round(s.shape[1] * s.um / target_um))
             for s in srcs]
    gap, text_h, pad = 40, 70, 20
    H = max(h for h, _ in sizes) + text_h + 2 * pad
    W = sum(w for _, w in sizes) + gap + 2 * pad
    H, W = -(-H // 16) * 16, -(-W // 16) * 16          # H.264 likes multiples of 16
    font = ImageFont.load_default()
    bar_px = round(a.scalebar_um / target_um)

    import imageio.v2 as imageio
    try:
        import imageio_ffmpeg  # noqa: F401  (without it imageio silently picks another writer)
    except ImportError:
        raise SystemExit("imageio-ffmpeg is missing: pip install imageio-ffmpeg")
    writer = imageio.get_writer(a.out, format="FFMPEG", fps=a.fps, codec="libx264", quality=None,
                                macro_block_size=1,
                                ffmpeg_params=["-preset", "veryfast", "-crf", "18"])
    for n, t in enumerate(t_out):
        canvas = Image.new("L", (W, H), 0)
        draw = ImageDraw.Draw(canvas)
        x = pad
        for s, clip, im, (lo, hi), (h, w) in zip(srcs, clips, idx_maps, ranges, sizes):
            frame = resample(to_uint8(clip[im[n]], lo, hi), s.um / target_um, a.interp)
            y = H - pad - h
            canvas.paste(Image.fromarray(frame), (x, y))
            for k, line in enumerate(label_block(s, s.shape)):
                draw.text((x, y - text_h + 4 + 18 * k), line, fill=255, font=font)
            draw.rectangle([x + w - bar_px - 10, y + h - 16, x + w - 10, y + h - 12], fill=255)
            x += w + gap
        draw.text((pad, 4), f"t = {t - a.start:5.2f} s   (real time)", fill=255, font=font)
        draw.text((W - pad - 140, 4), f"bar = {a.scalebar_um:.0f} um", fill=255, font=font)
        rgb = np.repeat(np.asarray(canvas)[..., None], 3, axis=2)
        writer.append_data(rgb)
        if n == 0 and a.still:
            canvas.save(a.out.with_suffix(".png"))
    writer.close()
    print(f"wrote {a.out}  ({W} x {H} px, {len(t_out)} frames at {a.fps:g} fps)")


if __name__ == "__main__":
    main()
