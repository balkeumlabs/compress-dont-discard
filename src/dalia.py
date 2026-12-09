"""Turn the PPG-DaLiA pickles into a compact per-window cache.

Each subject pickle is ~1.4 GB, so we load exactly one at a time, slice it onto DaLiA's
own label grid (8 s window, 2 s shift), and write float32 arrays we can reload in
milliseconds for the rest of the study.

Outputs per subject, in ``data/proc/dalia/``:
    S{n}_bvp.npy   (n_win, 512)     float32  wrist PPG   -- the transmitted waveform
    S{n}_acc.npy   (n_win, 256, 3)  float32  wrist ACC   -- the artifact cause
    S{n}_meta.parquet                        hr, activity, subject, win

The heart-rate label comes from the chest ECG and is therefore independent of the wrist
channel that admission control censors.
"""

from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

import config as C


def load_subject(subject: str) -> dict:
    path = C.DALIA_RAW / subject / f"{subject}.pkl"
    with open(path, "rb") as fh:
        return pickle.load(fh, encoding="latin1")  # Python-2 era pickles


def window_subject(subject: str) -> pd.DataFrame:
    d = load_subject(subject)

    bvp = np.asarray(d["signal"]["wrist"]["BVP"], dtype=np.float32).reshape(-1)
    acc = np.asarray(d["signal"]["wrist"]["ACC"], dtype=np.float32).reshape(-1, 3)
    act = np.asarray(d["activity"], dtype=np.int16).reshape(-1)
    hr = np.asarray(d["label"], dtype=np.float32).reshape(-1)

    # The number of windows the three channels can each support, on DaLiA's own grid.
    n = min(
        len(hr),
        (len(bvp) - C.BVP_WIN) // C.BVP_HOP + 1,
        (len(acc) - C.ACC_WIN) // C.ACC_HOP + 1,
        (len(act) - C.ACT_WIN) // C.ACT_HOP + 1,
    )

    bi = np.arange(n)[:, None] * C.BVP_HOP + np.arange(C.BVP_WIN)[None, :]
    ai = np.arange(n)[:, None] * C.ACC_HOP + np.arange(C.ACC_WIN)[None, :]
    ti = np.arange(n)[:, None] * C.ACT_HOP + np.arange(C.ACT_WIN)[None, :]

    bvp_w = bvp[bi]
    acc_w = acc[ai]
    # One activity code per window: the majority annotation over the 8 s span.
    act_w = np.array([np.bincount(r, minlength=9).argmax() for r in act[ti]], dtype=np.int16)

    np.save(C.DALIA_PROC / f"{subject}_bvp.npy", bvp_w)
    np.save(C.DALIA_PROC / f"{subject}_acc.npy", acc_w)

    meta = pd.DataFrame(
        {
            "subject": subject,
            "win": np.arange(n, dtype=np.int32),
            "hr": hr[:n].astype(np.float32),
            "activity": act_w,
        }
    )
    meta.to_parquet(C.DALIA_PROC / f"{subject}_meta.parquet", index=False)
    return meta


def load_windows(subject: str):
    """Reload the cache: (bvp (n,512), acc (n,256,3), meta DataFrame)."""
    bvp = np.load(C.DALIA_PROC / f"{subject}_bvp.npy")
    acc = np.load(C.DALIA_PROC / f"{subject}_acc.npy")
    meta = pd.read_parquet(C.DALIA_PROC / f"{subject}_meta.parquet")
    return bvp, acc, meta


def main() -> None:
    subjects = sys.argv[1:] or C.DALIA_SUBJECTS
    rows = []
    for s in subjects:
        if (C.DALIA_PROC / f"{s}_meta.parquet").exists():
            m = pd.read_parquet(C.DALIA_PROC / f"{s}_meta.parquet")
            print(f"{s}: cached, {len(m)} windows", flush=True)
        else:
            m = window_subject(s)
            print(f"{s}: {len(m)} windows, HR {m.hr.min():.0f}-{m.hr.max():.0f} bpm", flush=True)
        rows.append(m)
    allm = pd.concat(rows, ignore_index=True)
    allm.to_parquet(C.DALIA_PROC / "meta_all.parquet", index=False)
    print(f"TOTAL {len(allm)} windows over {allm.subject.nunique()} subjects")


if __name__ == "__main__":
    main()
