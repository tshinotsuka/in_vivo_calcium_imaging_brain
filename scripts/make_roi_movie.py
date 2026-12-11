"""Play the registered movie with every Suite2p ROI outlined and numbered.

Optionally a denoised movie (for example DeepCAD output, already registered)
is shown next to it with the same outlines, so the two can be compared frame
by frame. ROI numbers match roi_trace_pages.py and stat.npy (0-based).

Usage:
    python scripts/make_roi_movie.py <dataset_dir> [--run s2p_series]
        [--denoised <tif or folder of tifs, in run order>]
        [--start 60] [--dur 20] [--bin 1] [--speed 1] [--scale 2]
        [--out <file.mp4>]   # default: <dataset>/results/roi_movie_<start>s.mp4

    --bin    average every N frames into one shown frame (noise down, rate down)
    --speed  playback speed; 1 = real time, 4 = four times faster
    --scale  enlarge the image (nearest neighbour) so outlines and numbers are readable
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
          (140, 86, 75), (227, 119, 194), (188, 189, 34), (23, 190, 207), (255, 255, 255)]


class Movie:
    def __init__(self, path, shape=None, nframes=None):
        self.path = Path(path)
        if self.path.is_dir() and (self.path / "data.bin").is_file():
            self.mm = np.memmap(self.path / "data.bin", dtype=np.int16, mode="r",
                                shape=(nframes, *shape))
            self.files = None
        else:
            import tifffile
            files = sorted(self.path.glob("*.tif")) if self.path.is_dir() else [self.path]
            self.files = [tifffile.TiffFile(f) for f in files]
            self.counts = np.cumsum([0] + [len(t.pages) for t in self.files])
            self.mm = None

    def __len__(self):
        return self.mm.shape[0] if self.mm is not None else int(self.counts[-1])

    def frames(self, i0, i1):
        if self.mm is not None:
            return np.asarray(self.mm[i0:i1], np.float32)
        out = []
        for i in range(i0, i1):
            f = np.searchsorted(self.counts, i, side="right") - 1
            out.append(self.files[f].pages[i - self.counts[f]].asarray())
        return np.stack(out).astype(np.float32)


def overlay(stat, Ly, Lx, scale, font):
    """RGBA layer with every ROI edge and number, drawn once."""
    H, W = Ly * scale, Lx * scale
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i, s in enumerate(stat):
        m = np.zeros((Ly, Lx), bool)
        m[s["ypix"], s["xpix"]] = True
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        ys, xs = np.nonzero(np.kron(edge, np.ones((scale, scale), bool)))
        c = COLORS[i % 10]
        px = layer.load()
        for y, x in zip(ys, xs):
            px[int(x), int(y)] = (*c, 230)
        y, x = s["med"]
        r = np.sqrt(len(s["ypix"]) / np.pi)            # ROI radius, px
        d.text(((x + r + 2) * scale, y * scale), str(i), fill=(*c, 255), font=font,
               anchor="lm", stroke_width=2, stroke_fill=(0, 0, 0, 255))
    return layer


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--run", default="s2p_series")
    ap.add_argument("--denoised", type=Path)
    ap.add_argument("--fs", type=float)
    ap.add_argument("--start", type=float, default=60.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--bin", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    plane = a.dataset / "work" / a.run / "suite2p" / "plane0"
    ops = np.load(plane / "ops.npy", allow_pickle=True).item()
    stat = np.load(plane / "stat.npy", allow_pickle=True)
    Ly, Lx, nf = ops["Ly"], ops["Lx"], ops["nframes"]
    fs = float(a.fs or ops.get("fs"))
    movies = [("registered", Movie(plane, (Ly, Lx), nf))]
    if a.denoised:
        movies.append(("denoised", Movie(a.denoised)))
        if len(movies[1][1]) != nf:
            print(f"WARNING: denoised has {len(movies[1][1])} frames, registered has {nf}")

    try:
        font = ImageFont.load_default(size=8 * a.scale)
        big = ImageFont.load_default(size=10 * a.scale)
    except TypeError:
        font = big = ImageFont.load_default()
    layer = overlay(stat, Ly, Lx, a.scale, font)

    # output frame k shows the newest bin of source frames recorded by time t
    n_out = int(round(a.dur / a.speed * a.fps))
    t_src = a.start + np.arange(n_out) / a.fps * a.speed
    idx = np.floor(t_src * fs).astype(int)
    b = np.maximum((idx + 1) // a.bin - 1, 0)
    i0, i1 = b.min() * a.bin, (b.max() + 1) * a.bin
    if i1 > nf:
        raise SystemExit(f"window ends at frame {i1}, recording has {nf}")

    panels = []
    for name, mv in movies:
        raw = mv.frames(i0, i1)
        blocks = raw.reshape(-1, a.bin, Ly, Lx).mean(axis=1)
        lo, hi = np.percentile(blocks[:: max(1, len(blocks) // 50)], [0.5, 99.7])
        u8 = (np.clip((blocks - lo) / (hi - lo), 0, 1) ** a.gamma * 255).astype(np.uint8)
        panels.append((name, u8, lo, hi))
        print(f"{name}: frames {i0}..{i1 - 1}, range {lo:.0f}..{hi:.0f}")

    H, W = Ly * a.scale, Lx * a.scale
    head = 26 * a.scale
    gap = 10
    CW = W * len(panels) + gap * (len(panels) - 1)
    CH = H + head
    CW, CH = -(-CW // 16) * 16, -(-CH // 16) * 16
    out = a.out or a.dataset / "results" / f"roi_movie_{a.start:g}s.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    import imageio.v2 as imageio
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        raise SystemExit("imageio-ffmpeg is missing: pip install imageio-ffmpeg")
    w = imageio.get_writer(out, format="FFMPEG", fps=a.fps, codec="libx264", quality=None,
                           macro_block_size=1, ffmpeg_params=["-preset", "veryfast", "-crf", "18"])
    for k in range(n_out):
        canvas = Image.new("RGB", (CW, CH), (0, 0, 0))
        d = ImageDraw.Draw(canvas)
        for p, (name, u8, lo, hi) in enumerate(panels):
            fr = Image.fromarray(u8[b[k] - b.min()]).resize((W, H), Image.NEAREST).convert("RGBA")
            fr.alpha_composite(layer)
            x = p * (W + gap)
            canvas.paste(fr.convert("RGB"), (x, head))
            d.text((x + 4, 2), name, fill=(255, 255, 255), font=big)
        d.text((4, 2 + 12 * a.scale), f"t = {t_src[k]:.2f} s"
               + (f"   mean of {a.bin} frames" if a.bin > 1 else "")
               + (f"   x{a.speed:g}" if a.speed != 1 else ""), fill=(255, 255, 255), font=big)
        w.append_data(np.asarray(canvas))
    w.close()
    print(f"wrote {out}  ({n_out} frames, {CW} x {CH} px)")


if __name__ == "__main__":
    main()
