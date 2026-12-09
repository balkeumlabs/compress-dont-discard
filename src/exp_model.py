"""E13 -- how does the censoring penalty depend on model capacity?

The main results use logistic regression. If quality-gated censoring only hurt linear
models the finding would be a modelling artifact, so the first version of this experiment
simply compared logistic regression against boosted trees and observed that the penalty
survived.

That comparison undersold what the numbers say, and a reviewer was right to press on it.
The gate is a deterministic function of the transmitted window, and the model sees a
21-number summary of that same window, so admission is *nearly* X-measurable. Under
gating on an X-measurable quantity a correctly specified conditional model is harmed only
through extrapolation into the emptied region and through finite-sample effects; a
misspecified one is harmed through reweighting as well, because the fit it settles on
depends on where the design mass sits. A capacity ladder separates the two: the part of
the penalty that vanishes as capacity rises is the misspecification component, and
whatever remains at high capacity is the extrapolation floor that no model choice fixes.

Centralised rather than federated on purpose: boosted trees do not average like weight
vectors, and the question here is about the data, not about aggregation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import config as C
import features as F

META = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
Y = (META["hr"].to_numpy() >= C.HR_THRESHOLD_BPM).astype(np.int8)
SQI = META["sqi_v"].to_numpy()
SUBJ = META["subject"].to_numpy()
X = np.load(C.DALIA_PROC / "codec_grid.npz")["X_d1_b16"]

RATES = (0.0, 0.3, 0.5, 0.7)

# Ordered by effective capacity. The two logistic entries share an inductive bias and
# differ only in specification, which is what isolates the misspecification component
# from the general "bigger model" effect.
LADDER = [
    ("1 logreg", lambda s: LogisticRegression(max_iter=2000, random_state=s)),
    ("2 logreg_quad", lambda s: make_pipeline(
        PolynomialFeatures(2, interaction_only=False, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=3000, random_state=s))),
    ("3 gbm_tiny", lambda s: HistGradientBoostingClassifier(
        max_leaf_nodes=4, max_iter=100, random_state=s)),
    ("4 gbm_small", lambda s: HistGradientBoostingClassifier(
        max_leaf_nodes=8, max_iter=200, random_state=s)),
    ("5 gbm_default", lambda s: HistGradientBoostingClassifier(
        max_iter=200, random_state=s)),
    ("6 gbm_large", lambda s: HistGradientBoostingClassifier(
        max_leaf_nodes=63, max_iter=400, random_state=s)),
]


def main() -> None:
    rows = []
    for seed in C.SEEDS[:5]:          # 5 seeds: trees are far costlier than logistic
        tr = np.zeros(len(META), dtype=bool)
        for s in C.DALIA_SUBJECTS:
            idx = np.flatnonzero(SUBJ == s)
            a, _ = F.block_split(len(idx), seed=F.split_seed(seed, s))
            tr[idx[a]] = True
        te = ~tr
        rng = np.random.default_rng(seed)
        sc = StandardScaler().fit(X[tr])
        Xs, Xte = sc.transform(X), sc.transform(X[te])

        for rate in RATES:
            tau = -np.inf if rate == 0 else float(np.quantile(SQI[tr], rate))
            sel = tr & (SQI >= tau)
            pool = np.flatnonzero(tr)
            ctl = np.zeros(len(META), dtype=bool)
            ctl[rng.choice(pool, size=int(sel.sum()), replace=False)] = True

            for name, mk in LADDER:
                for arm, mask in (("selective", sel), ("random", ctl)):
                    m = mk(seed)
                    m.fit(Xs[mask], Y[mask])
                    s = m.predict_proba(Xte)[:, 1]
                    rows.append({"seed": seed, "rate": rate, "model": name, "arm": arm,
                                 "auroc": roc_auc_score(Y[te], s),
                                 "n_train": int(mask.sum())})
            print(f"  seed {seed} rate {rate} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "model_independence_raw.csv", index=False)

    p = df.pivot_table(index=["model", "rate", "seed"], columns="arm", values="auroc")
    p["gap"] = p["random"] - p["selective"]
    g = p.groupby(["model", "rate"])["gap"].agg(["mean", "std", "size"])
    g["ci"] = C.CI_Z * g["std"] / np.sqrt(g["size"])
    summ = p.groupby(["model", "rate"]).agg(selective=("selective", "mean"),
                                            random=("random", "mean")).join(g[["mean", "ci"]])
    summ = summ.rename(columns={"mean": "gap"})
    summ.to_csv(C.RESULTS / "model_independence.csv")
    print("\nSelective vs random at identical training-set size, by model capacity")
    print(summ.to_string(float_format="%.4f"))

    # The trend the reviewer asked for, stated as a single line per capacity at the
    # rate where the effect is largest.
    tail = summ.xs(0.7, level="rate")[["random", "gap"]]
    tail["gap_frac_of_logreg"] = tail["gap"] / tail["gap"].iloc[0]
    tail.to_csv(C.RESULTS / "e13_capacity_trend.csv")
    print("\nAt a 70% discard rate, capacity vs penalty")
    print(tail.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
