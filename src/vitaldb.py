"""VitalDB preparation: the clinical external-validity dataset.

Structure deliberately mirrors PPG-DaLiA so the same policies apply unchanged:

    PLETH (finger pulse oximetry) = the transmitted waveform, the thing censored and
                                    compressed;
    ART   (invasive arterial line) = the independent reference channel the label comes
                                    from (mean arterial pressure).

The label therefore never derives from the channel under study, exactly as the chest ECG
plays that role for the wrist PPG in DaLiA.

The physiological coupling here is arguably cleaner than the motion story: hypotension
means poor peripheral perfusion, poor perfusion means a weak and noisy plethysmogram, and
a weak noisy plethysmogram is what a quality gate discards. The same censoring mechanism
arises from circulatory failure rather than from movement.

Raw files carry a `Time` column populated only in the first rows; everything after is an
implicit 500 Hz grid.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.signal import decimate

import config as C

FS_RAW = 500.0
DECIM = 10
FS = FS_RAW / DECIM          # 50 Hz
WIN = int(C.WINDOW_S * FS)   # 400 samples, a multiple of 8 so the codec bit-packs exactly
HOP = int(C.SHIFT_S * FS)    # 100 samples
WIN_RAW = int(C.WINDOW_S * FS_RAW)
HOP_RAW = int(C.SHIFT_S * FS_RAW)

MAP_VALID = (20.0, 200.0)    # outside this an arterial trace is not a live measurement
MIN_VALID_FRAC = 0.99


def _pulse_rate(x, fs, nfft=8192):
    """Spectral-peak pulse rate in the plausible physiological band."""
    w = np.hanning(x.shape[1])[None, :]
    p = np.abs(np.fft.rfft(x * w, n=nfft, axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (f >= C.HR_RANGE_BPM[0] / 60.0) & (f <= C.HR_RANGE_BPM[1] / 60.0)
    return f[band][p[:, band].argmax(axis=1)] * 60.0


def _read(path):
    v = pd.read_csv(path, usecols=[1], dtype=np.float32, na_values=[""]).iloc[:, 0]
    return v.to_numpy()


def case_ids() -> list[int]:
    ids = sorted({int(p.name.split("_")[0]) for p in C.VITALDB_RAW.glob("*_PLETH.csv.gz")})
    return [c for c in ids if (C.VITALDB_RAW / f"{c}_ART.csv.gz").exists()]


def prepare_case(cid: int):
    pleth = _read(C.VITALDB_RAW / f"{cid}_PLETH.csv.gz")
    art = _read(C.VITALDB_RAW / f"{cid}_ART.csv.gz")
    n = min(len(pleth), len(art))
    pleth, art = pleth[:n], art[:n]

    ok_p = np.isfinite(pleth)
    ok_a = np.isfinite(art) & (art > MAP_VALID[0]) & (art < MAP_VALID[1])

    # Decimate for the model's view of the waveform. NaNs are zero-filled before
    # filtering and the affected windows are rejected afterwards via the validity mask,
    # so no interpolated sample ever reaches a retained window.
    p_filled = np.where(ok_p, pleth, 0.0).astype(np.float64)
    p_ds = decimate(p_filled, DECIM, ftype="fir", zero_phase=True)

    n_win = min((len(p_ds) - WIN) // HOP + 1, (n - WIN_RAW) // HOP_RAW + 1)
    if n_win < 50:
        return None

    wi = np.arange(n_win)[:, None] * HOP + np.arange(WIN)[None, :]
    ri = np.arange(n_win)[:, None] * HOP_RAW + np.arange(WIN_RAW)[None, :]

    valid_p = ok_p[ri].mean(axis=1)
    valid_a = ok_a[ri].mean(axis=1)
    keep = (valid_p >= MIN_VALID_FRAC) & (valid_a >= MIN_VALID_FRAC)
    if keep.sum() < 50:
        return None

    art_w = np.where(ok_a, art, np.nan)[ri[keep]]
    mapv = np.nanmean(art_w, axis=1)
    # Pulse rate read off the arterial line: an independent quality criterion for the
    # plethysmogram, playing exactly the role the chest ECG plays for the wrist PPG.
    hr_art = _pulse_rate(np.nan_to_num(art_w - np.nanmean(art_w, axis=1, keepdims=True)),
                         FS_RAW)

    windows = p_ds[wi[keep]].astype(np.float32)
    # A flatlined plethysmogram is a disconnected sensor, not a low-quality signal.
    alive = windows.std(axis=1) > 1e-6
    windows, mapv, hr_art = windows[alive], mapv[alive], hr_art[alive]
    if len(windows) < 50:
        return None

    meta = pd.DataFrame({
        "case": cid,
        "win": np.arange(len(windows), dtype=np.int32),
        "map": mapv.astype(np.float32),
        "hr_art": hr_art.astype(np.float32),
        "t_s": (np.flatnonzero(keep)[alive] * C.SHIFT_S).astype(np.float32),
    })
    np.save(C.VITALDB_PROC / f"{cid}_pleth.npy", windows)
    meta.to_parquet(C.VITALDB_PROC / f"{cid}_meta.parquet", index=False)
    return meta


def main() -> None:
    ids = case_ids()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(ids)
    rows, skipped = [], 0
    for i, cid in enumerate(ids[:limit], 1):
        if (C.VITALDB_PROC / f"{cid}_meta.parquet").exists():
            rows.append(pd.read_parquet(C.VITALDB_PROC / f"{cid}_meta.parquet"))
            continue
        try:
            m = prepare_case(cid)
        except Exception as e:
            print(f"  case {cid}: FAILED {type(e).__name__}: {e}", flush=True)
            skipped += 1
            continue
        if m is None:
            skipped += 1
            continue
        rows.append(m)
        if i % 10 == 0:
            tot = sum(len(r) for r in rows)
            print(f"  {i}/{limit} cases, {tot} windows, {skipped} skipped", flush=True)
    allm = pd.concat(rows, ignore_index=True)
    allm.to_parquet(C.VITALDB_PROC / "meta_all.parquet", index=False)
    print(f"\n{len(allm)} windows over {allm.case.nunique()} cases ({skipped} skipped)")
    print(f"MAP: median {allm['map'].median():.1f} mmHg, "
          f"hypotension prevalence (MAP<{C.MAP_THRESHOLD_MMHG:.0f}) "
          f"{(allm['map'] < C.MAP_THRESHOLD_MMHG).mean():.4f}")


if __name__ == "__main__":
    main()
