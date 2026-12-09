"""E11-E15: the experiments a first round of review asked for.

Each answers a specific objection to the main study, and each is designed so that it can
come back against us:

  E11  Does the censoring gap survive outside the data-saturated regime? At full size a
       random subsample of 30% of the training windows costs no measurable AUROC, so
       variance is zero by construction and only bias can show. We thin the training pool
       until random subsampling *does* cost accuracy, and read off both terms there.
  E12  Is the harm just feature incompleteness? The gate is a deterministic function of
       the window; the model sees a 21-number summary of that same window. So transmit
       the gate variable -- two bytes -- and see how much of the gap closes. If most of it
       does, the paper's recommendation should change.
  E14  Does the gap grow with clients, or merely with smaller clients? DaLiA's 120 clients
       are session shards of 15 subjects, so client count and samples-per-client move
       together. We hold samples-per-client fixed and vary the count.
  E15  Is the failure of the correction a fact about IPW, or about the crude stratum
       estimator we tried? We fit P(A=1 | X) properly, device-side, and compare.

Everything writes to its own results file; the main sweep is untouched.
"""

from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C
import experiments as E

os.environ.setdefault("OMP_NUM_THREADS", "1")

POOL_FRACS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01)
GAP_RATES = (0.0, 0.3, 0.5, 0.7)
EXTRAS = ((), ("sqi",), ("stratum",), ("sqi", "stratum"))
PER_CLIENT = 250          # windows per client, held fixed across the client sweep


def build_tasks():
    tasks = []
    for seed in C.SEEDS:
        # E11 -- the sample-size axis. Both arms at every pool size, so the bias term
        # (selective vs random) and the variance term (random vs full pool) are read off
        # the same runs.
        for pf in POOL_FRACS:
            for r in GAP_RATES:
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, pool_frac=pf))
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, pool_frac=pf,
                                  control=True))

        # E12 -- ship the gate variable instead of hiding it.
        for ex in EXTRAS:
            for r in GAP_RATES:
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, extra=ex))
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, extra=ex,
                                  control=True))
        # and at a tight budget, where the policy choice actually bites
        for ex in EXTRAS:
            for r in (0.5, 0.7):
                tasks.append(dict(rate=r, decim=1, bits=4, seed=seed, extra=ex))

        # E14 -- client count with samples-per-client pinned.
        for nc in C.N_CLIENTS_GRID:
            for r in (0.0, 0.5):
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, n_clients=nc,
                                  per_client=PER_CLIENT))
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, n_clients=nc,
                                  per_client=PER_CLIENT, control=True))

        # E15 -- propensity-model IPW against the stratum-counter version, same rates.
        for r in (0.5, 0.7, 0.8):
            for cl in (10.0, 100.0, 1e9):
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed,
                                  correction="prop", clip=cl))
    return tasks


def _task(t):
    try:
        return E.run_policy(**t)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", **t}


def main() -> None:
    tasks = build_tasks()
    print(f"{len(tasks)} review-round runs on {min(10, os.cpu_count())} workers",
          flush=True)
    with Pool(min(10, os.cpu_count())) as p:
        rows = p.map(_task, tasks, chunksize=4)
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(C.RESULTS / "review_raw.csv", index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    print(f"{len(df) - n_err} ok, {n_err} failed")
    if n_err:
        print(df["error"].value_counts().head().to_string())
        return

    def gap(sub, by):
        """Paired selective-vs-random gap: random AUROC minus selective AUROC."""
        p = sub.pivot_table(index=by + ["seed"], columns="control", values="auroc")
        if True not in p.columns or False not in p.columns:
            return pd.DataFrame()
        p["gap"] = p[True] - p[False]
        g = p.groupby(by)["gap"].agg(["mean", "std", "size"])
        g["ci"] = C.CI_Z * g["std"] / np.sqrt(g["size"])
        return (p.groupby(by).agg(selective=(False, "mean"), random=(True, "mean"))
                .join(g[["mean", "ci"]]).rename(columns={"mean": "gap"}))

    ok = df[df.get("error").isna()] if "error" in df else df
    # Some tasks are generated by more than one arm of `build_tasks` -- the pool_frac=1.0
    # point of E11 is the same run as the extra=() point of E12. They are identical, so
    # the means are unaffected, but leaving both in would halve every confidence interval
    # by inflating n. Deduplicate on the full configuration.
    CONFIG = ["rate", "decim", "bits", "correction", "seed", "n_rounds", "n_clients",
              "mode", "control", "n_strata", "clip", "pool_frac", "extra", "per_client"]
    n_before = len(ok)
    ok = ok.drop_duplicates(subset=[c for c in CONFIG if c in ok.columns])
    if len(ok) != n_before:
        print(f"dropped {n_before - len(ok)} duplicate configurations")
    base = ok[(ok.extra == "") & (ok.per_client == 0) & (ok.correction == "none")
              & (ok.bits == 16)]

    # ---- E11 -----------------------------------------------------------------------
    e11 = gap(base[base.rate.isin(GAP_RATES)], ["pool_frac", "rate"])
    npool = base.groupby("pool_frac")["n_pool"].mean().rename("n_pool")
    e11 = e11.join(npool, on="pool_frac")
    e11.to_csv(C.RESULTS / "e11_sample_size.csv")
    print("\n=== E11 censoring gap vs training-pool size ===")
    print(e11.to_string(float_format="%.4f"))

    # ---- E12 -----------------------------------------------------------------------
    e12src = ok[(ok.pool_frac == 1.0) & (ok.per_client == 0) & (ok.correction == "none")
                & (ok.bits == 16)]
    e12 = gap(e12src, ["extra", "rate"])
    e12.to_csv(C.RESULTS / "e12_ship_the_gate.csv")
    print("\n=== E12 gap when the gate variable is transmitted ===")
    print(e12.to_string(float_format="%.4f"))

    tight = ok[(ok.bits == 4) & (ok.correction == "none") & (~ok.control.astype(bool))]
    t12 = tight.groupby(["extra", "rate"]).agg(auroc=("auroc", "mean"),
                                               mb=("bytes", lambda s: s.mean() / 1e6))
    t12.to_csv(C.RESULTS / "e12_tight_budget.csv")
    print("\n=== E12 at a tight budget (4-bit codec) ===")
    print(t12.to_string(float_format="%.4f"))

    # ---- E14 -----------------------------------------------------------------------
    e14 = gap(ok[(ok.per_client == PER_CLIENT) & (ok.rate == 0.5)], ["n_clients"])
    e14.to_csv(C.RESULTS / "e14_clients_fixed_size.csv")
    print(f"\n=== E14 gap vs client count, {PER_CLIENT} windows per client ===")
    print(e14.to_string(float_format="%.4f"))

    # ---- E15 -----------------------------------------------------------------------
    prop = ok[ok.correction == "prop"]
    uncorr = ok[(ok.correction == "none") & (ok.pool_frac == 1.0) & (ok.extra == "")
                & (ok.per_client == 0) & (ok.bits == 16) & (~ok.control.astype(bool))]
    ref = uncorr.set_index(["rate", "seed"])["auroc"]
    j = prop.set_index(["rate", "seed"]).join(ref.rename("base"), how="inner").reset_index()
    j["gain"] = j["auroc"] - j["base"]
    e15 = j.groupby(["rate", "clip"])["gain"].agg(["mean", "std", "size"])
    e15["ci"] = C.CI_Z * e15["std"] / np.sqrt(e15["size"])
    e15.to_csv(C.RESULTS / "e15_propensity.csv")
    print("\n=== E15 propensity-model IPW: AUROC gain over uncorrected ===")
    print(e15.to_string(float_format="%.4f"))

    # ---- M1: the gated-inference counterfactual --------------------------------------
    if "auroc_gated" in ok.columns:
        full = base[base.pool_frac == 1.0]
        m1 = (full[~full.control.astype(bool)]
              .groupby("rate").agg(uncensored_test=("auroc", "mean"),
                                   gated_test=("auroc_gated", "mean")))
        # The gated test set is an easier population, so its absolute AUROC is not
        # comparable to the uncensored one. What *is* comparable is the paired gap:
        # both arms are scored on the same admitted windows, so this asks whether
        # censored training still hurts a model that will only ever be asked about
        # windows the gate let through.
        pg = full.pivot_table(index=["rate", "seed"], columns="control",
                              values="auroc_gated")
        pg["gap"] = pg[True] - pg[False]
        g = pg.groupby("rate")["gap"].agg(["mean", "std", "size"])
        g["ci"] = C.CI_Z * g["std"] / np.sqrt(g["size"])
        m1 = m1.join(g[["mean", "ci"]].rename(columns={"mean": "gap_on_gated_test"}))
        m1.to_csv(C.RESULTS / "m1_test_population.csv")
        print("\n=== Test-population sensitivity ===")
        print(m1.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
