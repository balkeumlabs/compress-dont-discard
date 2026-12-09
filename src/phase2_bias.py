"""The gate's real question: does quality-gated admission control cost model quality?

The censoring *ratio* is a weak summary of a monotone but noisy relationship. What the
paper actually claims is downstream: a model trained only on windows the device chose to
send is systematically worse on the population it will be deployed over.

Protocol, held fixed for every policy:
  * train on the admitted subset of the training blocks,
  * evaluate on the FULL, uncensored test blocks -- the deployment distribution,
  * and equalise training-set size, so that any gap is bias and not merely less data.

That last control is the one that matters. Without it, "censoring hurts" would be the
uninteresting observation that throwing away data hurts.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

import config as C
import dalia
import features as F


def build_cache():
    """Feature matrix for every window, cached."""
    path = C.DALIA_PROC / "features.npz"
    meta = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
    if path.exists():
        return np.load(path)["X"], meta
    parts = []
    for subj in C.DALIA_SUBJECTS:
        bvp, _, m = dalia.load_windows(subj)
        parts.append(F.extract(bvp))
        print(f"  features {subj}", flush=True)
    X = np.vstack(parts)
    assert len(X) == len(meta)
    np.savez_compressed(path, X=X)
    return X, meta


def fit_eval(Xtr, ytr, Xte, yte, seed):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return np.nan, np.nan
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(sc.transform(Xtr), ytr)
    s = clf.decision_function(sc.transform(Xte))
    return roc_auc_score(yte, s), average_precision_score(yte, s)


def main() -> None:
    X, meta = build_cache()
    y = (meta["hr"].to_numpy() >= C.HR_THRESHOLD_BPM).astype(np.int8)
    q = meta["sqi_v"].to_numpy()
    subj = meta["subject"].to_numpy()

    rows = []
    for seed in C.SEEDS:
        tr = np.zeros(len(meta), dtype=bool)
        for s in C.DALIA_SUBJECTS:
            idx = np.flatnonzero(subj == s)
            a, _ = F.block_split(len(idx), seed=F.split_seed(seed, s))
            tr[idx[a]] = True
        te = ~tr
        rng = np.random.default_rng(seed)

        for rate in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            tau = -np.inf if rate == 0 else float(np.quantile(q[tr], rate))
            adm = tr & (q >= tau)
            n_keep = int(adm.sum())

            auc_s, ap_s = fit_eval(X[adm], y[adm], X[te], y[te], seed)

            # The control: the same number of training windows, chosen at random rather
            # than by quality. Isolates bias from sample-size loss.
            pool = np.flatnonzero(tr)
            rnd = np.zeros(len(meta), dtype=bool)
            rnd[rng.choice(pool, size=n_keep, replace=False)] = True
            auc_r, ap_r = fit_eval(X[rnd], y[rnd], X[te], y[te], seed)

            rows.append({"seed": seed, "rate": rate, "n_train": n_keep,
                         "auroc_selective": auc_s, "auprc_selective": ap_s,
                         "auroc_random": auc_r, "auprc_random": ap_r,
                         "prev_train": float(y[adm].mean()),
                         "prev_test": float(y[te].mean())})
        print(f"  seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "phase2_bias_raw.csv", index=False)

    g = df.groupby("rate").agg(["mean", "std", "count"])
    summ = pd.DataFrame({
        "rate": g.index,
        "n_train": g[("n_train", "mean")].values,
        "auroc_selective": g[("auroc_selective", "mean")].values,
        "ci_sel": C.CI_Z * g[("auroc_selective", "std")].values / np.sqrt(len(C.SEEDS)),
        "auroc_random": g[("auroc_random", "mean")].values,
        "ci_rnd": C.CI_Z * g[("auroc_random", "std")].values / np.sqrt(len(C.SEEDS)),
    })
    summ["gap"] = summ.auroc_random - summ.auroc_selective
    # Paired over seeds: the two policies share the split, so the paired CI is the
    # honest one.
    paired = df.assign(d=df.auroc_random - df.auroc_selective).groupby("rate")["d"]
    summ["gap_ci"] = (C.CI_Z * paired.std() / np.sqrt(len(C.SEEDS))).values
    summ["prev_train"] = df.groupby("rate")["prev_train"].mean().values
    summ.to_csv(C.RESULTS / "phase2_bias_summary.csv", index=False)

    print("\n" + "=" * 84)
    print("SELECTIVE (quality-gated) vs RANDOM at IDENTICAL training-set size")
    print("evaluated on the full uncensored test set; 10 seeds, +/-95% CI")
    print(summ.to_string(index=False, float_format="%.4f"))

    sig = summ[(summ.rate > 0) & (summ.gap - summ.gap_ci > 0)]
    verdict = {
        "gate": "phase2_bias",
        "significant_rates": sig.rate.tolist(),
        "max_gap": float(summ.gap.max()),
        "max_gap_rate": float(summ.loc[summ.gap.idxmax(), "rate"]),
        "GO": bool(len(sig) >= 3),
    }
    with open(C.RESULTS / "phase2_bias_verdict.json", "w") as fh:
        json.dump(verdict, fh, indent=2)
    print("=" * 84)
    print(f"gap significant at rates {sig.rate.tolist()}  |  max gap "
          f"{summ.gap.max():.4f} AUROC at rate {verdict['max_gap_rate']}")
    print(f"VERDICT: {'GO' if verdict['GO'] else 'NO-GO'}")


if __name__ == "__main__":
    sys.exit(main())
