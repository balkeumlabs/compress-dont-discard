"""E1-E9 on PPG-DaLiA.

One policy point is: censor at rate r using the validated SQI, encode what survives at
(decimation, bit depth), optionally correct with Horvitz-Thompson weights from the
reported counters, train FedAvg on what arrived, and evaluate on the *full, uncensored*
test blocks -- the population the model is actually deployed over.

Every point also carries a random-subsample control at identical training-set size. Phase
2 established that this control is not optional: without it, "censoring hurts" collapses
into the uninteresting observation that less data hurts.

Two test-time fidelities are reported for every run:
  auroc     -- the model is evaluated at the fidelity it was trained on (server-side
               inference over the same uplink; the realistic operating point),
  auroc_ff  -- the model is evaluated on full-fidelity features (on-device inference).
A conclusion is only claimed where it holds under both.
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import admission as A
import config as C
import correct as CR
import features as F
import federated as FL
import measure as M

os.environ.setdefault("OMP_NUM_THREADS", "1")

# ------------------------------------------------------------------ shared, read-only
META = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
Y = (META["hr"].to_numpy() >= C.HR_THRESHOLD_BPM).astype(np.float64)
SQI = META["sqi_v"].to_numpy()
ACCEL = META["accel"].to_numpy()
SUBJ = META["subject"].to_numpy()
HRERR = META["hr_err"].to_numpy()
EDGES = A.stratum_edges(ACCEL)
STRATA = A.assign_strata(ACCEL, EDGES)

_G = np.load(C.DALIA_PROC / "codec_grid.npz")
GRID = {k: _G[k] for k in _G.files}
REF = "d1_b16"          # full-fidelity reference

POOL_CHUNKS = 20        # granularity of the training-pool thinning in `split`

# A device that already computes the gate variable can also transmit it. Both channels are
# on-device quantities, so shipping either is a real option rather than an oracle: `sqi`
# is the gate's own input, `stratum` the motion bucket the counters already use. Two bytes
# per window covers a uint16 SQI and a uint8 stratum, and that cost is charged to the
# uplink below so the comparison stays at equal bytes.
EXTRA_BYTES = {"sqi": 2, "stratum": 1}

# A fitted propensity weight has to ride along with the window it belongs to, unlike the
# per-stratum counters, which is most of why it is the more expensive correction.
PROP_WEIGHT_BYTES = 2


def extra_columns(names) -> np.ndarray:
    cols = []
    for n in names:
        if n == "sqi":
            cols.append(SQI)
        elif n == "stratum":
            cols.append(STRATA.astype(np.float64))
        else:
            raise KeyError(n)
    return np.column_stack(cols)


def split(seed: int, pool_frac: float = 1.0):
    """Train/test masks. `pool_frac` < 1 thins the *training pool* before any policy runs,
    which is how we leave the data-saturated regime: at full size a random subsample of
    30% of the windows costs no measurable AUROC, so variance is zero by construction and
    only bias can show. Thinning is by contiguous chunk rather than by window, because
    windows overlap 75% and a random thin barely reduces the effective sample size.
    Chunks are drawn from across each subject's timeline so the activity mix is preserved.
    """
    tr = np.zeros(len(META), dtype=bool)
    te = np.zeros(len(META), dtype=bool)
    for s in C.DALIA_SUBJECTS:
        idx = np.flatnonzero(SUBJ == s)
        a, b = F.block_split(len(idx), seed=F.split_seed(seed, s))
        te[idx[b]] = True
        keep = idx[a]
        if pool_frac < 1.0:
            rng = np.random.default_rng(F.split_seed(seed, s) + 977)
            chunks = np.array_split(keep, POOL_CHUNKS)
            n_keep = max(1, int(round(pool_frac * POOL_CHUNKS)))
            keep = np.concatenate([chunks[i] for i in
                                   sorted(rng.permutation(POOL_CHUNKS)[:n_keep])])
        tr[keep] = True
    # The test blocks are the same blocks at every pool_frac, so curves across the
    # sample-size axis are comparable: only the training pool shrinks.
    return tr, te


_STRATA_CACHE = {A.N_STRATA: STRATA}


def strata_for(n_strata: int) -> np.ndarray:
    if n_strata not in _STRATA_CACHE:
        e = A.stratum_edges(ACCEL, n_strata)
        _STRATA_CACHE[n_strata] = A.assign_strata(ACCEL, e)
    return _STRATA_CACHE[n_strata]


def _eval(w, sc, Xte_matched, Xte_ff, yte):
    out = {}
    for name, Xte in (("auroc", Xte_matched), ("auroc_ff", Xte_ff)):
        s = FL.predict(w, sc.transform(Xte))
        out[name] = roc_auc_score(yte, s)
        if name == "auroc":
            out["auprc"] = average_precision_score(yte, s)
            # Discrimination and calibration are separated deliberately: reweighting can
            # repair the estimand without repairing the decision boundary, and only the
            # calibration metrics would show it.
            p = np.clip(0.5 * (1.0 + np.tanh(0.5 * s)), 1e-7, 1 - 1e-7)
            out["brier"] = float(np.mean((p - yte) ** 2))
            out["logloss"] = float(-np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p)))
            out["pred_prev"] = float(p.mean())
            # AUROC is a whole-curve summary and does not tell an engineer what a policy
            # costs at the operating point a device would actually be shipped at. This is
            # sensitivity at a fixed 90% specificity -- how many elevated-heart-rate
            # windows the model catches when it is allowed to be wrong one time in ten.
            fpr, tpr, _ = roc_curve(yte, s)
            out["sens_at_sp90"] = float(np.interp(0.10, fpr, tpr))
    return out


def run_policy(rate, decim, bits, correction="none", seed=0, n_rounds=C.N_ROUNDS,
               n_clients=15, agg="counts", mode="federated", control=False,
               n_strata=A.N_STRATA, clip=C.HT_WEIGHT_CLIP, pool_frac=1.0,
               extra=(), per_client=0):
    key = f"d{decim}_b{bits}"
    X, B = GRID[f"X_{key}"], GRID[f"B_{key}"]
    Xff = GRID[f"X_{REF}"]
    if extra:
        E = extra_columns(extra)
        X, Xff = np.column_stack([X, E]), np.column_stack([Xff, E])
        B = B + sum(EXTRA_BYTES[n] for n in extra)
    tr, te = split(seed, pool_frac)
    rng = np.random.default_rng(seed * 7919 + 13)

    strata = strata_for(n_strata)
    tau = A.tau_for_rate(SQI[tr], rate)
    adm = tr & (SQI >= tau)

    if control:
        # Same number of training windows, chosen at random instead of by quality.
        pool = np.flatnonzero(tr)
        pick = rng.choice(pool, size=int(adm.sum()), replace=False)
        adm = np.zeros(len(META), dtype=bool)
        adm[pick] = True

    # ---- clients ---------------------------------------------------------------
    subs = list(C.DALIA_SUBJECTS)
    if n_clients <= 15:
        subs = subs[:n_clients]
        shards = 1
    else:
        shards = n_clients // 15

    clients, seen_t, sent_t, byte_t = [], [], [], 0
    for s in subs:
        s_idx = np.flatnonzero((SUBJ == s) & tr)
        s_adm = np.flatnonzero((SUBJ == s) & adm)
        if len(s_idx) == 0:
            continue
        seen, sent = A.censoring_counts(strata[s_idx], np.isin(s_idx, s_adm), n_strata)
        seen_t.append(seen)
        sent_t.append(sent)
        byte_t += int(B[s_adm].sum())

        for sh in np.array_split(s_adm, shards):
            if per_client and len(sh) > per_client:
                # Holding samples-per-client fixed separates "more clients" from "smaller
                # clients": without this, raising the shard count also shrinks every
                # client, and local overfitting under FedAvg would masquerade as a
                # censoring effect.
                sh = rng.choice(sh, size=per_client, replace=False)
                sh.sort()
            if len(sh) < 10:
                continue
            if correction == "ht":
                sw = CR.ht_weights(strata[sh], seen, sent, clip=clip)
            elif correction == "prop":
                # A propensity model the *device* can fit: it sees every window it
                # captured, admitted or not, so P(A=1 | X) is estimable locally from the
                # same features it would have transmitted. Only the resulting weight
                # rides the uplink.
                sw = CR.propensity_weights(X[s_idx], np.isin(s_idx, s_adm), X[sh],
                                           clip=clip, seed=seed)
            else:
                sw = np.ones(len(sh))
            clients.append((X[sh], Y[sh], sw, int(len(s_idx) / shards)))

    if not clients:
        return None
    n_sent = sum(len(c[0]) for c in clients)
    if correction == "ht":
        byte_t += A.counter_bytes(n_strata) * len(subs)
    elif correction == "prop":
        byte_t += PROP_WEIGHT_BYTES * n_sent

    # ---- fit --------------------------------------------------------------------
    Xall = np.vstack([c[0] for c in clients])
    wall = np.concatenate([c[2] for c in clients])
    sc = FL.Standardizer().fit(Xall, wall)
    clients = [(sc.transform(c[0]), c[1], c[2], c[3]) for c in clients]

    timing = {}
    with M.measured(timing):
        if mode == "pooled":
            yall = np.concatenate([c[1] for c in clients])
            w = FL.centralized(np.vstack([c[0] for c in clients]), yall, wall,
                               epochs=n_rounds, seed=seed)
        else:
            w = FL.fedavg(clients, n_rounds=n_rounds, seed=seed, agg=agg)

    res = _eval(w, sc, X[te], Xff[te], Y[te])

    # The gate is a training-time filter here: inference needs no uplink, so a deployed
    # model meets every window. `auroc_gated` is the counterfactual in which the same gate
    # also runs at inference and the model is only ever asked about admitted windows --
    # reported so the choice of test population is visible rather than assumed.
    gated = te & (SQI >= tau)
    if gated.sum() > 100 and len(np.unique(Y[gated])) > 1:
        res["auroc_gated"] = roc_auc_score(Y[gated], FL.predict(w, sc.transform(X[gated])))
        res["n_test_gated"] = int(gated.sum())

    res.update(
        rate=rate, decim=decim, bits=bits, correction=correction, seed=seed,
        n_rounds=n_rounds, n_clients=len(clients), agg=agg, mode=mode,
        control=control, bytes=byte_t, n_train=int(adm.sum()), n_sent=n_sent,
        n_pool=int(tr.sum()), pool_frac=pool_frac,
        extra="+".join(extra), per_client=per_client,
        n_strata=n_strata, clip=clip,
        counter_bytes=(A.counter_bytes(n_strata) * len(subs)) if correction == "ht" else 0,
        prev_train=float(Y[adm].mean()), prev_test=float(Y[te].mean()),
        actual_rate=float(1 - adm.sum() / tr.sum()),
        hr_err_admitted=float(HRERR[adm].mean()),
        **timing,
    )
    return res


def _task(t):
    try:
        return run_policy(**t)
    except Exception as e:  # a single policy point must not sink the sweep
        return {"error": f"{type(e).__name__}: {e}", **t}


def build_tasks():
    tasks = []
    for seed in C.SEEDS:
        # E1/E2/E8 -- selective sweep at full fidelity, plus its control
        for r in C.CENSOR_RATES:
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed))
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, control=True))
            # E5 -- the counter-based correction
            if r > 0:
                tasks.append(dict(rate=r, decim=1, bits=16, correction="ht", seed=seed))
            # E7 -- federation penalty: same censoring, pooled instead of federated
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, mode="pooled"))
        # E3 -- lossy sweep, nothing censored
        for d in C.DECIMATION_FACTORS:
            for b in C.BIT_DEPTHS:
                tasks.append(dict(rate=0.0, decim=d, bits=b, seed=seed))
        # E4 -- hybrids, to fill the interior of the budget plane
        for r in (0.2, 0.4):
            for d, b in ((1, 8), (2, 12), (2, 8), (4, 8)):
                tasks.append(dict(rate=r, decim=d, bits=b, seed=seed))
                tasks.append(dict(rate=r, decim=d, bits=b, correction="ht", seed=seed))
        # E5b -- give the correction every chance before concluding anything about it:
        # finer strata carry more information, and a looser clip lets the estimator act.
        for ns in (4, 8, 16):
            for cl in (10.0, 100.0, 1e9):
                for r in (0.5, 0.7, 0.8):
                    tasks.append(dict(rate=r, decim=1, bits=16, correction="ht",
                                      seed=seed, n_strata=ns, clip=cl))
        # E6 -- is the gap structural? vary clients and rounds at a fixed policy
        for nc in C.N_CLIENTS_GRID:
            for r in (0.0, 0.5):
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, n_clients=nc))
        for nr in C.ROUNDS_GRID:
            for r in (0.0, 0.5):
                tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, n_rounds=nr))
    return tasks


def main() -> None:
    tasks = build_tasks()
    print(f"{len(tasks)} policy runs on {min(10, os.cpu_count())} workers", flush=True)
    t = {}
    with M.measured(t):
        with Pool(min(10, os.cpu_count())) as p:
            rows = p.map(_task, tasks, chunksize=4)
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(C.RESULTS / "experiments_raw.csv", index=False)

    errs = df[df.get("error").notna()] if "error" in df else df.iloc[:0]
    print(f"\ndone in {t['seconds'] / 60:.1f} min"
          + (f", {t['joules'] / 1000:.1f} kJ package energy" if "joules" in t else ""))
    print(f"{len(df) - len(errs)} runs succeeded, {len(errs)} failed")
    if len(errs):
        print(errs["error"].value_counts().head().to_string())
    with open(C.RESULTS / "experiments_meta.json", "w") as fh:
        json.dump({"n_tasks": len(tasks), "n_ok": int(len(df) - len(errs)), **t}, fh, indent=2)


if __name__ == "__main__":
    main()
