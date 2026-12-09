"""PHASE 2 -- THE MECHANISM GATE.

Tests claim C1 on real data before a single line of the harness is written:

    quality-gated admission control at the edge preferentially deletes the positive
    class, because the same motion that corrupts the waveform also raises the heart
    rate.

If this coupling is not present and consistent across subjects, the paper does not
exist and we pivot rather than debug.

Everything is descriptive. No model is trained here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C
import dalia
import sqi as S


def build_table() -> pd.DataFrame:
    """One row per window: quality, motion, heart rate, activity, subject."""
    cache = C.DALIA_PROC / "windows_sqi.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    parts = []
    for subj in C.DALIA_SUBJECTS:
        bvp, acc, meta = dalia.load_windows(subj)
        d = S.all_sqi(bvp)
        meta = meta.copy()
        for k, v in d.items():
            meta[k] = v
        meta["accel"] = S.accel_magnitude(acc)
        parts.append(meta)
        print(f"  sqi {subj}: {len(meta)} windows", flush=True)

    df = pd.concat(parts, ignore_index=True)
    ref = S.build_reference({k: df[k].to_numpy() for k in C.SQI_NAMES})
    df[C.SQI_COMPOSITE] = S.composite({k: df[k].to_numpy() for k in C.SQI_NAMES}, ref)
    np.savez(C.DALIA_PROC / "sqi_reference.npz", **ref)
    df.to_parquet(cache, index=False)
    return df


def coupling_report(df: pd.DataFrame) -> dict:
    """The chain the paper claims: motion -> bad quality, and motion -> high HR,
    therefore bad quality -> high HR. Reported with Spearman correlations so no
    linearity is assumed."""
    from scipy.stats import spearmanr

    out = {}
    for a, b in (("accel", C.SQI_COMPOSITE), ("accel", "hr"), (C.SQI_COMPOSITE, "hr")):
        rho, p = spearmanr(df[a], df[b])
        out[f"{a}_vs_{b}"] = {"spearman_rho": float(rho), "p": float(p)}

    per_subject = {}
    for subj, g in df.groupby("subject"):
        rho, _ = spearmanr(g[C.SQI_COMPOSITE], g["hr"])
        per_subject[subj] = float(rho)
    out["sqi_vs_hr_per_subject"] = per_subject
    out["sqi_vs_hr_subjects_negative"] = int(sum(v < 0 for v in per_subject.values()))
    return out


def censoring_report(df: pd.DataFrame, hr_threshold: float) -> pd.DataFrame:
    """The gate's core measurement.

    A single fleet-wide threshold tau is set to censor a target fraction of all windows.
    We then ask what that threshold does to the positive class specifically.
    """
    y = (df["hr"].to_numpy() >= hr_threshold).astype(np.int8)
    q = df[C.SQI_COMPOSITE].to_numpy()

    rows = []
    for rate in C.CENSOR_RATES:
        tau = -np.inf if rate == 0.0 else float(np.quantile(q, rate))
        admitted = q >= tau

        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        cens_pos = float((~admitted & (y == 1)).sum() / max(n_pos, 1))
        cens_neg = float((~admitted & (y == 0)).sum() / max(n_neg, 1))

        prev_true = float(y.mean())
        prev_obs = float(y[admitted].mean()) if admitted.any() else np.nan

        # Per-client heterogeneity: the spread of censoring rates a single fixed
        # threshold produces across devices. This is what C3 rests on.
        per_client = df.assign(cens=~admitted).groupby("subject")["cens"].mean()

        # Mutual information between "was this window admitted" and the label, in bits.
        mi = 0.0
        for a in (0, 1):
            for c in (0, 1):
                p_ac = float(((admitted == bool(a)) & (y == c)).mean())
                p_a = float((admitted == bool(a)).mean())
                p_c = float((y == c).mean())
                if p_ac > 0 and p_a > 0 and p_c > 0:
                    mi += p_ac * np.log2(p_ac / (p_a * p_c))

        rows.append(
            {
                "target_rate": rate,
                "tau": tau,
                "actual_rate": float((~admitted).mean()),
                "censor_pos": cens_pos,
                "censor_neg": cens_neg,
                "censor_ratio": cens_pos / max(cens_neg, 1e-9),
                "prev_true": prev_true,
                "prev_observed": prev_obs,
                "prev_drop_rel": (prev_true - prev_obs) / max(prev_true, 1e-9),
                "mi_bits": float(mi),
                "client_rate_min": float(per_client.min()),
                "client_rate_max": float(per_client.max()),
                "client_rate_std": float(per_client.std()),
                "n_pos": n_pos,
                "n_neg": n_neg,
            }
        )
    return pd.DataFrame(rows)


def per_subject_gate(df: pd.DataFrame, hr_threshold: float, rate: float = 0.3) -> pd.DataFrame:
    """The consistency test: the effect must hold subject by subject, not just pooled.
    The threshold is fleet-wide (as shipped); the measurement is per device."""
    q = df[C.SQI_COMPOSITE].to_numpy()
    tau = float(np.quantile(q, rate))
    rows = []
    for subj, g in df.groupby("subject"):
        y = (g["hr"].to_numpy() >= hr_threshold).astype(np.int8)
        adm = g[C.SQI_COMPOSITE].to_numpy() >= tau
        if y.sum() == 0 or (1 - y).sum() == 0:
            rows.append({"subject": subj, "n_pos": int(y.sum()), "censor_pos": np.nan,
                         "censor_neg": np.nan, "censor_ratio": np.nan,
                         "rate": float((~adm).mean())})
            continue
        cp = float((~adm & (y == 1)).sum() / y.sum())
        cn = float((~adm & (y == 0)).sum() / (1 - y).sum())
        rows.append({"subject": subj, "n_pos": int(y.sum()), "censor_pos": cp,
                     "censor_neg": cn, "censor_ratio": cp / max(cn, 1e-9),
                     "rate": float((~adm).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    print("Building per-window SQI table...", flush=True)
    df = build_table()
    print(f"{len(df)} windows, {df.subject.nunique()} subjects\n", flush=True)

    print("HR distribution:")
    print(df["hr"].describe().to_string(), flush=True)
    for t in C.HR_THRESHOLD_GRID:
        print(f"  prevalence HR>={t:.0f}: {(df.hr >= t).mean():.4f}", flush=True)
    print()

    coup = coupling_report(df)
    print("Coupling (Spearman):")
    for k in ("accel_vs_sqi", "accel_vs_hr", "sqi_vs_hr"):
        print(f"  {k:16s} rho={coup[k]['spearman_rho']:+.4f}", flush=True)
    print(f"  subjects with negative SQI-HR rho: {coup['sqi_vs_hr_subjects_negative']}/15\n")

    tables = {}
    for t in C.HR_THRESHOLD_GRID:
        tab = censoring_report(df, t)
        tables[t] = tab
        tab.to_csv(C.RESULTS / f"phase2_censoring_hr{int(t)}.csv", index=False)

    main_tab = tables[C.HR_THRESHOLD_BPM]
    print(f"Censoring vs label at HR>={C.HR_THRESHOLD_BPM:.0f}:")
    print(main_tab[["target_rate", "censor_pos", "censor_neg", "censor_ratio",
                    "prev_true", "prev_observed", "mi_bits",
                    "client_rate_min", "client_rate_max"]].to_string(index=False,
                                                                     float_format="%.4f"))
    print()

    ps = per_subject_gate(df, C.HR_THRESHOLD_BPM)
    ps.to_csv(C.RESULTS / "phase2_per_subject.csv", index=False)
    print("Per-subject at 30% fleet censoring:")
    print(ps.to_string(index=False, float_format="%.4f"))
    print()

    # ---------------- verdict ----------------
    row = main_tab[main_tab.target_rate == 0.3].iloc[0]
    valid = ps.dropna(subset=["censor_ratio"])
    n_consistent = int((valid.censor_ratio > 1.0).sum())
    verdict = {
        "hr_threshold": C.HR_THRESHOLD_BPM,
        "at_rate": 0.3,
        "censor_pos": float(row.censor_pos),
        "censor_neg": float(row.censor_neg),
        "censor_ratio": float(row.censor_ratio),
        "prevalence_true": float(row.prev_true),
        "prevalence_observed": float(row.prev_observed),
        "prevalence_drop_relative": float(row.prev_drop_rel),
        "mi_bits": float(row.mi_bits),
        "client_rate_spread": [float(row.client_rate_min), float(row.client_rate_max)],
        "subjects_consistent": n_consistent,
        "subjects_evaluated": int(len(valid)),
        "coupling": coup,
        "GO": bool(row.censor_ratio > 1.15 and n_consistent >= 12),
    }
    with open(C.RESULTS / "phase2_verdict.json", "w") as fh:
        json.dump(verdict, fh, indent=2)

    print("=" * 70)
    print(f"VERDICT: {'GO' if verdict['GO'] else 'NO-GO'}")
    print(f"  positive-class censoring {row.censor_pos:.3f} vs negative {row.censor_neg:.3f} "
          f"(ratio {row.censor_ratio:.3f})")
    print(f"  prevalence {row.prev_true:.4f} -> {row.prev_observed:.4f} "
          f"({row.prev_drop_rel * 100:+.1f}% relative)")
    print(f"  consistent in {n_consistent}/{len(valid)} subjects")
    print("=" * 70)


if __name__ == "__main__":
    main()
