"""Classical signal-quality indices for PPG windows.

Deliberately no machine learning: an SQI that needed a trained model would not be
credible as something a battery-powered device computes before deciding what to send.
All three are standard in the PPG literature, all are O(n log n) or cheaper, and all are
computed on the wrist channel alone -- never on the reference channel the label comes
from.

Each returns one scalar per window, higher = better quality.
"""

from __future__ import annotations

import numpy as np

import config as C


def _zero_mean(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=1, keepdims=True)


def skew_sqi(bvp: np.ndarray) -> np.ndarray:
    """Skewness SQI (Krishnan et al.). A clean pulsatile PPG window is positively
    skewed by its systolic upstrokes; motion artifact symmetrises the distribution."""
    x = _zero_mean(bvp.astype(np.float64))
    s = x.std(axis=1)
    s = np.where(s < 1e-12, np.nan, s)
    return np.nanmean((x / s[:, None]) ** 3, axis=1)


def relpow_sqi(bvp: np.ndarray, fs: float = C.FS_BVP) -> np.ndarray:
    """Relative power SQI: fraction of spectral energy inside the cardiac band.
    Motion pushes energy into low frequencies and broadband noise."""
    x = _zero_mean(bvp.astype(np.float64))
    n = x.shape[1]
    w = np.hanning(n)[None, :]
    p = np.abs(np.fft.rfft(x * w, axis=1)) ** 2
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (f >= C.SQI_BAND_HZ[0]) & (f <= C.SQI_BAND_HZ[1])
    total = (f >= C.SQI_TOTAL_BAND_HZ[0]) & (f <= C.SQI_TOTAL_BAND_HZ[1])
    num = p[:, band].sum(axis=1)
    den = p[:, total].sum(axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)


def acorr_sqi(bvp: np.ndarray, fs: float = C.FS_BVP) -> np.ndarray:
    """Periodicity SQI: peak of the normalised autocorrelation at a lag consistent with
    a plausible pulse rate. A periodic beat-to-beat structure survives; artifact does
    not."""
    x = _zero_mean(bvp.astype(np.float64))
    n = x.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, n=nfft, axis=1)
    ac = np.fft.irfft(np.abs(f) ** 2, n=nfft, axis=1)[:, :n]
    zero = ac[:, :1]
    ac = np.divide(ac, np.where(zero < 1e-30, np.nan, zero))
    lo = int(np.floor(fs * 60.0 / C.HR_RANGE_BPM[1]))
    hi = int(np.ceil(fs * 60.0 / C.HR_RANGE_BPM[0]))
    hi = min(hi, n - 1)
    return np.nanmax(ac[:, lo : hi + 1], axis=1)


def all_sqi(bvp: np.ndarray) -> dict[str, np.ndarray]:
    return {"skew": skew_sqi(bvp), "relpow": relpow_sqi(bvp), "acorr": acorr_sqi(bvp)}


def _clean(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if np.all(np.isfinite(v)):
        return v
    fill = np.nanmin(v[np.isfinite(v)]) if np.any(np.isfinite(v)) else 0.0
    return np.where(np.isfinite(v), v, fill)


def build_reference(sqis: dict[str, np.ndarray], n_quantiles: int = 1001) -> dict[str, np.ndarray]:
    """Calibration reference: the fleet-wide quantiles of each raw SQI.

    This stands in for the manufacturer calibrating the quality scale once, in the lab,
    and shipping a single fixed threshold to every device. It depends only on signal
    statistics -- never on the label -- so it leaks nothing about the outcome.
    """
    qs = np.linspace(0.0, 1.0, n_quantiles)
    return {name: np.quantile(_clean(sqis[name]), qs) for name in C.SQI_NAMES}


def composite(sqis: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> np.ndarray:
    """The single scalar the admission gate thresholds: the mean of the three SQIs'
    percentile ranks *against the shipped calibration reference*.

    Rank-averaging is what makes the three indices comparable, since they live on
    incomparable scales. The reference is global rather than per-device on purpose: one
    fixed threshold applied to devices whose wearers move differently is exactly what
    produces the heterogeneous per-client censoring rates that C3 is about.
    """
    ranks = []
    for name in C.SQI_NAMES:
        grid = ref[name]
        pos = np.searchsorted(grid, _clean(sqis[name]), side="left")
        ranks.append(pos / max(len(grid) - 1, 1))
    return np.mean(ranks, axis=0)


def accel_magnitude(acc: np.ndarray) -> np.ndarray:
    """Per-window mean absolute deviation of the accelerometer magnitude: how much the
    wrist actually moved. Used to *explain* the mechanism, never as a model feature."""
    mag = np.linalg.norm(acc.astype(np.float64), axis=2)
    return np.abs(mag - mag.mean(axis=1, keepdims=True)).mean(axis=1)
