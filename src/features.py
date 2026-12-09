"""Window -> feature vector. Deterministic, no learned components.

Features are computed from the PPG window alone. The accelerometer is deliberately
excluded: motion correlates with heart rate at rho = +0.75 in this dataset, so a model
given the accelerometer would read the label off the wearer's movement rather than off
the waveform, and the uplink question this study asks would become meaningless. The
accelerometer is used only to explain the mechanism, never to predict.

Because the codec operates on the waveform, every feature here is a function of the
*decoded* window, so a degraded window yields degraded features exactly as it would on a
real receiver.
"""

from __future__ import annotations

import zlib

import numpy as np

import config as C

_BANDS = ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5),
          (2.5, 3.0), (3.0, 4.0), (4.0, 6.0), (6.0, 10.0))

FEATURE_NAMES = (
    [f"bp{lo}_{hi}" for lo, hi in _BANDS]
    + ["dom_hz", "dom_frac", "harm_ratio", "spec_entropy", "spec_centroid",
       "ac_peak", "ac_bpm", "std", "iqr", "skew", "kurt", "zcr", "mad"]
)


def extract(bvp: np.ndarray, fs: float = C.FS_BVP, nfft: int = 1024) -> np.ndarray:
    """(n, L) windows -> (n, F) features. `fs` may differ from the native rate when the
    codec has decimated the signal."""
    x = np.asarray(bvp, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    n, L = x.shape

    w = np.hanning(L)[None, :]
    p = np.abs(np.fft.rfft(x * w, n=nfft, axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    tot = p.sum(axis=1) + 1e-30

    feats = [np.log10(p[:, (f >= lo) & (f < hi)].sum(axis=1) + 1e-12) for lo, hi in _BANDS]

    band = (f >= C.HR_RANGE_BPM[0] / 60.0) & (f <= C.HR_RANGE_BPM[1] / 60.0)
    fb, pb = f[band], p[:, band]
    di = pb.argmax(axis=1)
    dom = fb[di]
    feats.append(dom)
    feats.append(pb[np.arange(n), di] / tot)

    # Energy at twice the dominant frequency, relative to the fundamental: a real pulse
    # has harmonic structure, broadband artifact does not.
    hi2 = np.clip(np.searchsorted(f, 2.0 * dom), 0, len(f) - 1)
    feats.append(np.log10(p[np.arange(n), hi2] / (pb[np.arange(n), di] + 1e-30) + 1e-12))

    pn = p / tot[:, None]
    feats.append(-(pn * np.log2(pn + 1e-30)).sum(axis=1))
    feats.append((pn * f[None, :]).sum(axis=1))

    nf = 1 << int(np.ceil(np.log2(2 * L)))
    F = np.fft.rfft(x, n=nf, axis=1)
    ac = np.fft.irfft(np.abs(F) ** 2, n=nf, axis=1)[:, :L]
    ac = ac / np.where(ac[:, :1] < 1e-30, np.nan, ac[:, :1])
    lo = max(int(np.floor(fs * 60.0 / C.HR_RANGE_BPM[1])), 1)
    hi = min(int(np.ceil(fs * 60.0 / C.HR_RANGE_BPM[0])), L - 1)
    seg = ac[:, lo:hi + 1]
    li = np.nanargmax(seg, axis=1)
    feats.append(np.nan_to_num(seg[np.arange(n), li]))
    feats.append(60.0 * fs / (li + lo))

    s = x.std(axis=1)
    sd = np.where(s < 1e-12, np.nan, s)
    feats.append(np.log10(s + 1e-12))
    feats.append(np.subtract(*np.percentile(x, [75, 25], axis=1)))
    feats.append(np.nan_to_num(np.mean((x / sd[:, None]) ** 3, axis=1)))
    feats.append(np.nan_to_num(np.mean((x / sd[:, None]) ** 4, axis=1)))
    feats.append((np.diff(np.signbit(x), axis=1) != 0).mean(axis=1))
    feats.append(np.abs(np.diff(x, axis=1)).mean(axis=1))

    out = np.column_stack(feats).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def split_seed(seed: int, client: str) -> int:
    """Deterministic per-client split seed.

    Built from a CRC of the client name rather than `hash()`, because Python salts string
    hashing per process: `hash()` here would silently change the train/test split from one
    run to the next and quietly break reproducibility.
    """
    return int(seed) * 100_003 + (zlib.crc32(str(client).encode()) % 100_003)


def block_split(n: int, seed: int, n_blocks: int = 10, test_frac: float = C.TEST_FRACTION):
    """Contiguous-block train/test split over a subject's timeline.

    Windows overlap by 75% (8 s window, 2 s shift), so a random split would leak almost
    perfectly between train and test. Splitting on contiguous blocks confines leakage to
    the handful of windows straddling a block boundary.
    """
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    order = rng.permutation(n_blocks)
    n_test = max(1, int(round(test_frac * n_blocks)))
    test_blocks = set(order[:n_test].tolist())
    is_test = np.zeros(n, dtype=bool)
    for b in test_blocks:
        is_test[edges[b]:edges[b + 1]] = True
    return ~is_test, is_test
