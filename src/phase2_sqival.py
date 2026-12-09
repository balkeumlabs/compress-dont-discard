"""Validate the signal-quality indices against an objective criterion.

The first gate run assumed the textbook sign of each SQI. That assumption failed: on this
sensor the skewness SQI *rises* with motion, because the device ships a band-pass filtered
AC-coupled BVP in which a clean resting window is near-symmetric and motion adds
asymmetric spikes.

Rather than hand-pick the indices that behave, we define quality by what a device-side
SQI actually exists to do: decide whether this window supports an accurate on-device
measurement. The objective criterion is therefore the error of the PPG-derived heart rate
against the simultaneous chest-ECG ground truth.

Each SQI's direction is then *fitted* to that criterion instead of assumed, and the
composite is built only from indices that demonstrably track it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
import dalia

pd.set_option("display.width", 200)


def ppg_hr(bvp: np.ndarray, fs: float = C.FS_BVP, nfft: int = 4096) -> np.ndarray:
    """On-device heart-rate estimate: spectral peak in the plausible pulse band.
    This is the measurement the wearable is trying to make."""
    x = bvp.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    w = np.hanning(x.shape[1])[None, :]
    p = np.abs(np.fft.rfft(x * w, n=nfft, axis=1)) ** 2
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (f >= C.HR_RANGE_BPM[0] / 60.0) & (f <= C.HR_RANGE_BPM[1] / 60.0)
    idx = p[:, band].argmax(axis=1)
    return f[band][idx] * 60.0


def main() -> None:
    df = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
    # This script writes its outputs back into the table it reads, so a warm re-run would
    # otherwise collide on the merge and produce hr_ppg_x / hr_ppg_y. Drop what we are
    # about to recompute and the script becomes idempotent.
    df = df.drop(columns=[c for c in ("hr_ppg", "hr_err", "sqi_v") if c in df.columns])

    # ---- the objective quality criterion -------------------------------------------
    errs = []
    for subj in C.DALIA_SUBJECTS:
        bvp, _, meta = dalia.load_windows(subj)
        errs.append(pd.DataFrame({"subject": subj, "win": meta["win"],
                                  "hr_ppg": ppg_hr(bvp)}))
    df = df.merge(pd.concat(errs, ignore_index=True), on=["subject", "win"], how="left")
    df["hr_err"] = np.abs(df["hr_ppg"] - df["hr"])
    df.to_parquet(C.DALIA_PROC / "windows_sqi.parquet", index=False)

    print("On-device HR estimation error (|PPG spectral peak - ECG truth|):")
    print(f"  median {df.hr_err.median():.2f} bpm, mean {df.hr_err.mean():.2f} bpm, "
          f"P(err<=5 bpm) = {(df.hr_err <= 5).mean():.3f}\n")

    # ---- which SQIs actually predict measurement quality? --------------------------
    print("SQI vs |HR error| -- within-subject Spearman (negative = higher SQI, "
          "lower error = a real quality index)")
    rows = []
    for s in C.SQI_NAMES:
        rhos = [spearmanr(g[s], g["hr_err"])[0] for _, g in df.groupby("subject")]
        rows.append({"sqi": s, "mean_rho": np.mean(rhos),
                     "n_negative": int(sum(r < 0 for r in rhos)),
                     "min": np.min(rhos), "max": np.max(rhos)})
    val = pd.DataFrame(rows)
    print(val.to_string(index=False, float_format="%.4f"))

    # Orientation is fitted, not assumed: +1 if higher raw value means better quality.
    signs = {r.sqi: (-1.0 if r.mean_rho > 0 else 1.0) for r in val.itertuples()}
    keep = [r.sqi for r in val.itertuples() if max(r.n_negative, 15 - r.n_negative) >= 13]
    print(f"\noriented signs: {signs}")
    print(f"retained (consistent in >=13/15 subjects): {keep}")

    # ---- rebuild the composite from validated indices ------------------------------
    qs = np.linspace(0.0, 1.0, 1001)
    ranks = []
    for s in keep:
        v = signs[s] * df[s].to_numpy(dtype=np.float64)
        grid = np.quantile(v, qs)
        ranks.append(np.searchsorted(grid, v, side="left") / (len(grid) - 1))
    df["sqi_v"] = np.mean(ranks, axis=0)

    rho_err = [spearmanr(g["sqi_v"], g["hr_err"])[0] for _, g in df.groupby("subject")]
    rho_acc = [spearmanr(g["sqi_v"], g["accel"])[0] for _, g in df.groupby("subject")]
    rho_hr = [spearmanr(g["sqi_v"], g["hr"])[0] for _, g in df.groupby("subject")]
    print(f"\nvalidated composite 'sqi_v', within-subject mean rho:")
    print(f"  vs |HR error| {np.mean(rho_err):+.4f}  (negative in {sum(r<0 for r in rho_err)}/15)")
    print(f"  vs motion     {np.mean(rho_acc):+.4f}  (negative in {sum(r<0 for r in rho_acc)}/15)")
    print(f"  vs true HR    {np.mean(rho_hr):+.4f}  (negative in {sum(r<0 for r in rho_hr)}/15)")

    df.to_parquet(C.DALIA_PROC / "windows_sqi.parquet", index=False)

    # ---- re-run the censoring measurement with the validated SQI -------------------
    print("\n" + "=" * 78)
    print("CENSORING WITH THE VALIDATED SQI")
    q = df["sqi_v"].to_numpy()
    res = []
    for thr in C.HR_THRESHOLD_GRID:
        y = (df["hr"].to_numpy() >= thr).astype(np.int8)
        for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
            tau = float(np.quantile(q, rate))
            adm = q >= tau
            cp = (~adm & (y == 1)).sum() / max(y.sum(), 1)
            cn = (~adm & (y == 0)).sum() / max((1 - y).sum(), 1)
            cons = 0
            for _, g in df.groupby("subject"):
                gy = (g["hr"].to_numpy() >= thr).astype(np.int8)
                ga = g["sqi_v"].to_numpy() >= tau
                if gy.sum() and (1 - gy).sum():
                    cons += ((~ga & (gy == 1)).sum() / gy.sum()) > (
                        (~ga & (gy == 0)).sum() / (1 - gy).sum())
            res.append({"hr_thr": thr, "rate": rate, "censor_pos": cp, "censor_neg": cn,
                        "ratio": cp / max(cn, 1e-9), "prev_true": y.mean(),
                        "prev_obs": y[adm].mean(), "consistent": cons})
    r = pd.DataFrame(res)
    print(r.to_string(index=False, float_format="%.4f"))
    r.to_csv(C.RESULTS / "phase2_validated_censoring.csv", index=False)

    with open(C.RESULTS / "phase2_sqi_validation.json", "w") as fh:
        json.dump({"signs": signs, "retained": keep,
                   "validation": val.to_dict("records"),
                   "composite_rho_hr_err": float(np.mean(rho_err)),
                   "composite_rho_accel": float(np.mean(rho_acc)),
                   "composite_rho_hr": float(np.mean(rho_hr)),
                   "hr_err_median": float(df.hr_err.median())}, fh, indent=2)


if __name__ == "__main__":
    main()
