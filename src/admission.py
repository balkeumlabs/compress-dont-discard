"""The "drop windows" axis: quality-gated admission control, plus the counters that make
it correctable.

A device applies one fleet-calibrated quality threshold and sends only what clears it.
The only extra thing it reports is, per motion stratum, how many windows it saw and how
many it sent. Those counters:

  * never contain the label, or any waveform,
  * cost tens of bytes per client per round,
  * and are pure sums, so they pass through secure aggregation unchanged.

Motion strata come from the accelerometer, which the device already has. That is the
whole trick: motion is observable on-device and is what drives both the quality drop and
the physiological state, so conditioning on it is enough to undo most of the damage.
"""

from __future__ import annotations

import numpy as np

import config as C

N_STRATA = 4
COUNTER_DTYPE = np.uint32


def stratum_edges(accel: np.ndarray, n: int = N_STRATA) -> np.ndarray:
    """Fleet-wide motion-stratum boundaries, shipped with the device."""
    return np.quantile(accel, np.linspace(0, 1, n + 1)[1:-1])


def assign_strata(accel: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, accel, side="right").astype(np.int8)


def admit(sqi: np.ndarray, tau: float) -> np.ndarray:
    return sqi >= tau


def censoring_counts(strata: np.ndarray, admitted: np.ndarray,
                     n_strata: int = N_STRATA) -> tuple[np.ndarray, np.ndarray]:
    """What the device reports: (seen, sent) per stratum. Label-free by construction."""
    seen = np.bincount(strata, minlength=n_strata).astype(COUNTER_DTYPE)
    sent = np.bincount(strata[admitted], minlength=n_strata).astype(COUNTER_DTYPE)
    return seen, sent


def counter_bytes(n_strata: int = N_STRATA) -> int:
    """Uplink cost of the fix, measured the same way as the waveform cost."""
    return 2 * n_strata * np.dtype(COUNTER_DTYPE).itemsize


def tau_for_rate(sqi: np.ndarray, rate: float) -> float:
    return -np.inf if rate <= 0 else float(np.quantile(sqi, rate))
