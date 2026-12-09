"""E16 -- does "drop bits, not windows" survive a codec worth shipping?

The main study's codec is uniform quantisation plus zlib, which is the simplest thing
that could work. A recommendation to spend the uplink budget on precision rather than on
admission is only worth making if it holds against a compressor a signal-processing
engineer would actually choose. Two standard families are added here, both measured the
same way as everything else:

  delta  predictive coding of the quantised codes -- distortion identical to uniform at
         the same depth, so it moves the rate axis alone;
  dct    transform coding, keeping the largest coefficients -- the principle behind the
         wavelet/SPIHT codecs used for biosignal telemetry.

The comparison that matters is not codec against codec. It is: at the byte budget where
admission control has to discard most of the data, what does the best codec buy? If a
stronger codec widens the margin, the paper's claim gets stronger, not weaker.
"""

from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import codec
import config as C
import dalia
import experiments as E
import features as F

os.environ.setdefault("OMP_NUM_THREADS", "1")

CACHE = C.DALIA_PROC / "codec_baselines.npz"
DCT_KEEP = (8, 16, 32, 64, 128, 256)
DCT_BITS = 10


def build() -> dict:
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}

    store: dict[str, np.ndarray] = {}
    for bits in C.BIT_DEPTHS:
        nb = [codec.roundtrip_delta_batch(dalia.load_windows(s)[0], bits)
              for s in C.DALIA_SUBJECTS]
        store[f"B_delta_b{bits}"] = np.concatenate(nb).astype(np.int32)
        print(f"delta b{bits}: {store[f'B_delta_b{bits}'].sum() / 1e6:.1f} MB", flush=True)

    for keep in DCT_KEEP:
        feats, nbs = [], []
        for s in C.DALIA_SUBJECTS:
            bvp, _, _ = dalia.load_windows(s)
            dec, nb = codec.roundtrip_dct_batch(bvp, keep, DCT_BITS)
            feats.append(F.extract(dec, fs=C.FS_BVP))
            nbs.append(nb)
        store[f"X_dct_k{keep}"] = np.vstack(feats).astype(np.float32)
        store[f"B_dct_k{keep}"] = np.concatenate(nbs).astype(np.int32)
        print(f"dct keep={keep}: {store[f'B_dct_k{keep}'].sum() / 1e6:.1f} MB", flush=True)

    np.savez_compressed(CACHE, **store)
    return store


BASE = build()
# Splice the baseline codecs into the shared grid the policy runner reads. delta reuses
# the uniform feature matrix by construction; only its byte counts differ.
# The runner builds its lookup key as f"d{decim}_b{bits}", so the synthetic `decim`
# label has to be spliced in at exactly that spelling.
for _b in C.BIT_DEPTHS:
    E.GRID[f"X_ddelta{_b}_b16"] = E.GRID[f"X_d1_b{_b}"]
    E.GRID[f"B_ddelta{_b}_b16"] = BASE[f"B_delta_b{_b}"]
for _k in DCT_KEEP:
    E.GRID[f"X_ddct{_k}_b16"] = BASE[f"X_dct_k{_k}"]
    E.GRID[f"B_ddct{_k}_b16"] = BASE[f"B_dct_k{_k}"]


def _task(t):
    try:
        r = E.run_policy(**t)
        if r is not None:
            r["codec"] = t["decim"]
        return r
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", **t}


def main() -> None:
    tasks = []
    for seed in C.SEEDS:
        # Every codec at full admission: the pure rate-quality curve.
        for b in C.BIT_DEPTHS:
            tasks.append(dict(rate=0.0, decim=1, bits=b, seed=seed))
            tasks.append(dict(rate=0.0, decim=f"delta{b}", bits=16, seed=seed))
        for k in DCT_KEEP:
            tasks.append(dict(rate=0.0, decim=f"dct{k}", bits=16, seed=seed))
        # Admission control at the same budgets, for the equal-byte comparison.
        for r in C.CENSOR_RATES:
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed))
    print(f"{len(tasks)} codec-baseline runs", flush=True)
    with Pool(min(10, os.cpu_count())) as p:
        rows = p.map(_task, tasks, chunksize=2)
    df = pd.DataFrame([r for r in rows if r is not None])
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    if n_err:
        print(df["error"].value_counts().head().to_string())
        return

    def fam(row):
        d = str(row["codec"])
        if d.startswith("delta"):
            return "delta", int(d[5:])
        if d.startswith("dct"):
            return "dct", int(d[3:])
        return "uniform", int(row["bits"])

    df[["family", "setting"]] = df.apply(lambda r: pd.Series(fam(r)), axis=1)
    df.loc[df.rate > 0, "family"] = "selective"
    df.loc[df.rate > 0, "setting"] = (df.loc[df.rate > 0, "rate"] * 100).astype(int)
    df.to_csv(C.RESULTS / "e16_codec_raw.csv", index=False)

    g = df.groupby(["family", "setting"]).agg(
        mb=("bytes", lambda s: s.mean() / 1e6), auroc=("auroc", "mean"),
        sd=("auroc", "std"), n=("auroc", "size"))
    g["ci"] = C.CI_Z * g["sd"] / np.sqrt(g["n"])
    g = g.drop(columns=["sd", "n"]).sort_values("mb")
    g.to_csv(C.RESULTS / "e16_codec_baselines.csv")
    print("\n=== rate-quality by codec family (rate 0 unless 'selective') ===")
    print(g.to_string(float_format="%.4f"))

    # Equal-budget: at each selective operating point, the best codec at no more bytes.
    rows = []
    sel = g.loc["selective"].reset_index()
    for _, s in sel.iterrows():
        cand = g.drop(index="selective").reset_index()
        cand = cand[cand.mb <= s.mb]
        if cand.empty:
            continue
        best = cand.loc[cand.auroc.idxmax()]
        rows.append({"discard_rate": s.setting / 100, "budget_MB": s.mb,
                     "selective": s.auroc, "best_codec": f"{best.family}/{best.setting}",
                     "codec_MB": best.mb, "codec": best.auroc,
                     "advantage": best.auroc - s.auroc})
    eb = pd.DataFrame(rows)
    eb.to_csv(C.RESULTS / "e16_equal_budget.csv", index=False)
    print("\n=== equal-budget: best available codec vs admission control ===")
    print(eb.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
