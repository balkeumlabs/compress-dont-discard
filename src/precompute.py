"""Precompute, for every codec setting, what the receiver would actually get.

For each (decimation, bit depth) we store the feature matrix extracted from the *decoded*
waveform and the measured uplink cost of every window. Experiments then become cheap
lookups, so 10-seed sweeps over the whole policy space stay affordable on one desktop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import codec
import config as C
import dalia
import features as F

OUT = C.DALIA_PROC / "codec_grid.npz"


def main() -> None:
    meta = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
    store: dict[str, np.ndarray] = {}

    for decim in C.DECIMATION_FACTORS:
        for bits in C.BIT_DEPTHS:
            fs = codec.decoded_fs(decim)
            feats, nbytes = [], []
            for subj in C.DALIA_SUBJECTS:
                bvp, _, _ = dalia.load_windows(subj)
                dec, nb = codec.roundtrip_batch(bvp, decim, bits)
                feats.append(F.extract(dec, fs=fs))
                nbytes.append(nb)
            key = f"d{decim}_b{bits}"
            store[f"X_{key}"] = np.vstack(feats).astype(np.float32)
            store[f"B_{key}"] = np.concatenate(nbytes).astype(np.int32)
            tot = store[f"B_{key}"].sum()
            print(f"{key}: {tot / 1e6:.1f} MB total, "
                  f"{store[f'B_{key}'].mean():.0f} B/window", flush=True)

    assert all(len(v) == len(meta) for v in store.values())
    np.savez_compressed(OUT, **store)
    print(f"\nwrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
