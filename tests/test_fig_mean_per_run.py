"""fig_mean_per_run.mean_of_frames gives the same mean image as the old
whole-run float64 mean, on a synthetic int16 movie."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fig_mean_per_run import mean_of_frames  # noqa: E402


def _movie(n=1234, ly=40, lx=48, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(-2000, 32000, size=(n, ly, lx), dtype=np.int16)


def old_mean(mov, a, b, crop):
    (y0, y1), (x0, x1) = crop
    return np.asarray(mov[a:b, y0:y1, x0:x1], np.float64).mean(axis=0)


def test_matches_old_mean_for_any_chunking():
    mov = _movie()
    crop = ((2, 38), (6, 42))
    for a, b in [(0, 1234), (100, 700), (5, 6)]:
        ref = old_mean(mov, a, b, crop)
        for chunk in (1, 7, 500, 5000):
            got = mean_of_frames(mov, a, b, crop, chunk=chunk)
            assert got.shape == ref.shape
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


def test_exact_against_integer_sum():
    mov = _movie(n=300)
    crop = ((0, 40), (0, 48))
    exact = mov.astype(np.int64).sum(axis=0) / 300.0
    np.testing.assert_array_equal(mean_of_frames(mov, 0, 300, crop, chunk=64), exact)


def test_works_on_memmap(tmp_path):
    mov = _movie(n=600)
    f = tmp_path / "data.bin"
    mov.tofile(f)
    mm = np.memmap(f, dtype=np.int16, mode="r", shape=mov.shape)
    crop = ((1, 39), (3, 45))
    np.testing.assert_allclose(mean_of_frames(mm, 50, 550, crop),
                               old_mean(mov, 50, 550, crop), rtol=0, atol=1e-9)
