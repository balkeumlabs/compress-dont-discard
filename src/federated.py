"""FedAvg over weighted logistic regression, in plain numpy.

Written by hand rather than pulled from a framework for three reasons: it is exactly
reproducible from a seed, it accepts the Horvitz-Thompson sample weights the correction
needs, and it makes the aggregation weights explicit -- which matters, because C3 is a
claim about those weights being wrong.

The server averages client models by their *reported* sample counts. Under censoring
those counts are the number of windows a client actually sent, so a heavily-censored
client is quietly down-weighted on top of having sent a biased sample. That double
penalty is the thing C3 names.
"""

from __future__ import annotations

import numpy as np

import config as C


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class Standardizer:
    """Fitted from the pooled *received* training data -- i.e. from sums a server can
    obtain under secure aggregation, not from data it is not allowed to see."""

    def fit(self, X, w=None):
        w = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
        sw = w.sum()
        self.mu = (X * w[:, None]).sum(axis=0) / sw
        var = (w[:, None] * (X - self.mu) ** 2).sum(axis=0) / sw
        self.sd = np.sqrt(np.maximum(var, 1e-12))
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mu) / self.sd


def _local_sgd(w, X, y, sw, epochs, lr, l2, rng):
    n, d = X.shape
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, 64):
            idx = order[start:start + 64]
            xb, yb, wb = X[idx], y[idx], sw[idx]
            p = _sigmoid(xb @ w[:d] + w[d])
            g = (p - yb) * wb
            denom = max(wb.sum(), 1e-12)
            w[:d] -= lr * ((xb * g[:, None]).sum(axis=0) / denom + l2 * w[:d])
            w[d] -= lr * (g.sum() / denom)
    return w


def fedavg(clients, n_rounds=C.N_ROUNDS, epochs=C.LOCAL_EPOCHS, lr=0.5, l2=1e-4,
           seed=0, agg="counts"):
    """clients: list of (X, y, sample_weight). Returns the global weight vector.

    agg="counts"  -- FedAvg as deployed: weight each client by the samples it sent.
    agg="uniform" -- equal weight per client, the ablation for C3.
    agg="true_n"  -- weight by the samples the client *observed*, an oracle a real
                     server cannot have without the counters C5 proposes.
    """
    d = clients[0][0].shape[1]
    w = np.zeros(d + 1)
    rng = np.random.default_rng(seed)

    if agg == "uniform":
        alpha = np.ones(len(clients))
    elif agg == "true_n":
        alpha = np.array([c[3] for c in clients], dtype=np.float64)
    else:
        alpha = np.array([len(c[0]) for c in clients], dtype=np.float64)
    alpha = alpha / alpha.sum()

    for r in range(n_rounds):
        step = lr / (1.0 + 0.05 * r)
        new = np.zeros_like(w)
        for a, c in zip(alpha, clients):
            X, y, sw = c[0], c[1], c[2]
            if len(X) < 2 or len(np.unique(y)) < 2:
                new += a * w
                continue
            new += a * _local_sgd(w.copy(), X, y, sw, epochs, step, l2, rng)
        w = new
    return w


def predict(w, X):
    d = X.shape[1]
    return X @ w[:d] + w[d]


def centralized(X, y, sw=None, epochs=C.N_ROUNDS, lr=0.5, l2=1e-4, seed=0):
    """Same optimiser, one client. Keeps federated/pooled comparisons honest by removing
    the optimiser as a source of difference."""
    sw = np.ones(len(X)) if sw is None else sw
    w = np.zeros(X.shape[1] + 1)
    rng = np.random.default_rng(seed)
    for r in range(epochs):
        w = _local_sgd(w, X, y, sw, 1, lr / (1.0 + 0.05 * r), l2, rng)
    return w
