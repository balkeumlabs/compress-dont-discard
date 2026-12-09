"""Horvitz-Thompson inverse-inclusion reweighting from the reported censoring counts.

A window that survived a gate admitting only one in five of its stratum stands in for
five windows, so it is weighted accordingly. The weights are estimated from counts alone
-- no labels, no waveforms -- which is what keeps the fix compatible with secure
aggregation.

Two guards, both necessary and both stated in the paper:
  * weights are clipped, since an inclusion probability near zero would otherwise hand a
    single surviving window unbounded influence and trade bias for ruinous variance;
  * strata with too few observed windows fall back to weight 1 rather than extrapolating
    from noise.
"""

from __future__ import annotations

import numpy as np

import config as C
from admission import N_STRATA


def inclusion_probs(seen: np.ndarray, sent: np.ndarray,
                    min_count: int = C.HT_MIN_STRATUM_COUNT) -> np.ndarray:
    seen = np.asarray(seen, dtype=np.float64)
    sent = np.asarray(sent, dtype=np.float64)
    pi = np.ones(len(seen), dtype=np.float64)
    ok = (seen >= min_count) & (sent >= min_count)
    pi[ok] = sent[ok] / seen[ok]
    return np.clip(pi, 1e-6, 1.0)


def ht_weights(strata: np.ndarray, seen: np.ndarray, sent: np.ndarray,
               clip: float = C.HT_WEIGHT_CLIP) -> np.ndarray:
    """Per-sample weights for the admitted windows of one client."""
    pi = inclusion_probs(seen, sent)
    w = np.clip(1.0 / pi, 1.0, clip)
    w = w / w.mean() if w.mean() > 0 else w      # keep the effective sample size stable
    return w[strata]


def propensity_weights(X_all: np.ndarray, admitted: np.ndarray, X_sent: np.ndarray,
                       clip: float = C.HT_WEIGHT_CLIP, seed: int = 0) -> np.ndarray:
    """Inverse-propensity weights from a fitted model of P(A=1 | X), not from strata.

    The coarse stratum estimator conditions on four motion buckets of one auxiliary
    channel; this conditions on the whole feature vector. It is still device-computable:
    the device holds every window it captured, admitted or not, so it can fit the model
    locally and transmit only the resulting weight.

    The estimator is the standard one, and it is the *positivity* assumption behind it
    that we expect to break. The gate is a deterministic function of the window, so where
    the features carry enough of the window to predict admission, the fitted propensity
    approaches zero on exactly the region the gate emptied, and the inverse is bounded
    only by the clip. That is the mechanism to look for in the result, not a defect of
    the implementation.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    a = np.asarray(admitted).astype(np.int8)
    if a.min() == a.max() or len(X_all) < 50:
        return np.ones(len(X_sent))
    sc = StandardScaler().fit(X_all)
    m = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    m.fit(sc.transform(X_all), a)
    pi = np.clip(m.predict_proba(sc.transform(X_sent))[:, 1], 1e-6, 1.0)
    w = np.clip(1.0 / pi, 1.0, clip)
    return w / w.mean() if w.mean() > 0 else w


def aggregate_counts(per_client: list[tuple[np.ndarray, np.ndarray]]):
    """What the server sees under secure aggregation: only the fleet-wide sums."""
    seen = np.zeros(N_STRATA, dtype=np.float64)
    sent = np.zeros(N_STRATA, dtype=np.float64)
    for s, t in per_client:
        seen += s
        sent += t
    return seen, sent


def selftest() -> None:
    """The estimator must recover a known mean under synthetic MNAR censoring."""
    rng = np.random.default_rng(0)
    n = 200_000
    s = rng.integers(0, N_STRATA, n)
    y = (rng.random(n) < np.array([0.1, 0.2, 0.4, 0.7])[s]).astype(float)  # label ~ stratum
    keep_p = np.array([0.9, 0.6, 0.3, 0.1])[s]                            # censoring ~ stratum
    adm = rng.random(n) < keep_p

    seen, sent = np.bincount(s, minlength=N_STRATA), np.bincount(s[adm], minlength=N_STRATA)
    w = ht_weights(s[adm], seen, sent, clip=100.0)

    true, naive = y.mean(), y[adm].mean()
    corrected = np.average(y[adm], weights=w)
    print(f"true {true:.4f} | naive(censored) {naive:.4f} | HT-corrected {corrected:.4f}")
    assert abs(corrected - true) < 0.01, "HT failed to recover the population mean"
    assert abs(naive - true) > 0.05, "toy problem was not actually biased"
    print("correct.py selftest OK: HT recovers the population mean under MNAR censoring")


if __name__ == "__main__":
    selftest()
