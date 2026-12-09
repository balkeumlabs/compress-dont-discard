"""E10 -- external validity on VitalDB.

Same policies, same estimator, a different sensor, a different population and a different
physiological mechanism. In DaLiA the coupling runs through movement; here it runs through
circulation: hypotension lowers peripheral perfusion, low perfusion weakens the
plethysmogram, and a weak plethysmogram is exactly what a quality gate discards. If the
same conclusions survive that substitution, they are not an artifact of one dataset.

Two things are re-derived from scratch rather than carried over, because assuming them
would defeat the purpose of an external check:
  * the SQI orientation, validated here against arterial-line pulse rate;
  * the stratifier, which cannot be motion because there is no accelerometer -- it is the
    device's own pulse-rate estimate, observable on-device and label-free.

94 cases means ~6x more clients than DaLiA's 15 subjects, which also tests the C2/C3
claims at a federation size DaLiA cannot reach.
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

import admission as A
import codec
import config as C
import correct as CR
import features as F
import federated as FL
import measure as M
import sqi as S
import vitaldb as V

os.environ.setdefault("OMP_NUM_THREADS", "1")

CACHE = C.VITALDB_PROC / "grid.npz"
CODECS = ((1, 16), (1, 12), (1, 8), (1, 6), (1, 4), (1, 3), (2, 8), (4, 8), (8, 4))
MIN_WIN = 200            # a client too small to hold a train/test split is not a client
N_STRATA = 4
VDB_CLIENT_GRID = (5, 10, 20, 40, 60, 94)   # genuine cases, not session shards
VDB_PER_CLIENT = 250


def build() -> tuple[pd.DataFrame, dict]:
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=False)
        return pd.read_parquet(C.VITALDB_PROC / "meta_sqi.parquet"), {k: z[k] for k in z.files}

    meta_all = pd.read_parquet(C.VITALDB_PROC / "meta_all.parquet")
    cases = [c for c, g in meta_all.groupby("case") if len(g) >= MIN_WIN]
    print(f"{len(cases)} cases with >= {MIN_WIN} windows", flush=True)

    metas, raw = [], {f"X_d{d}_b{b}": [] for d, b in CODECS}
    raw.update({f"B_d{d}_b{b}": [] for d, b in CODECS})
    for i, cid in enumerate(cases, 1):
        w = np.load(C.VITALDB_PROC / f"{cid}_pleth.npy")
        m = pd.read_parquet(C.VITALDB_PROC / f"{cid}_meta.parquet")
        d = S.all_sqi(w)
        m = m.assign(**{k: v for k, v in d.items()})
        m["hr_pleth"] = V._pulse_rate(w - w.mean(axis=1, keepdims=True), V.FS)
        m["hr_err"] = np.abs(m.hr_pleth - m.hr_art)
        metas.append(m)
        for dd, bb in CODECS:
            dec, nb = codec.roundtrip_batch(w, dd, bb)
            raw[f"X_d{dd}_b{bb}"].append(F.extract(dec, fs=V.FS / dd))
            raw[f"B_d{dd}_b{bb}"].append(nb.astype(np.int32))
        if i % 15 == 0:
            print(f"  {i}/{len(cases)} cases", flush=True)

    meta = pd.concat(metas, ignore_index=True)
    grid = {k: (np.vstack(v) if k.startswith("X_") else np.concatenate(v))
            for k, v in raw.items()}

    # SQI orientation, fitted here rather than inherited from the other sensor.
    rows = []
    for s in C.SQI_NAMES:
        rhos = [spearmanr(g[s], g["hr_err"])[0] for _, g in meta.groupby("case")]
        rhos = [r for r in rhos if np.isfinite(r)]
        rows.append({"sqi": s, "mean_rho": float(np.mean(rhos)),
                     "n_neg": int(sum(r < 0 for r in rhos)), "n": len(rhos)})
    val = pd.DataFrame(rows)
    print("\nSQI validation against arterial pulse rate (VitalDB, re-derived):")
    print(val.to_string(index=False, float_format="%.4f"))
    signs = {r.sqi: (-1.0 if r.mean_rho > 0 else 1.0) for r in val.itertuples()}
    keep = [r.sqi for r in val.itertuples() if max(r.n_neg, r.n - r.n_neg) >= 0.85 * r.n]
    print(f"retained: {keep}  signs: {signs}")

    qs = np.linspace(0, 1, 1001)
    ranks = []
    for s in keep:
        v = signs[s] * meta[s].to_numpy(dtype=np.float64)
        v = np.nan_to_num(v, nan=np.nanmin(v[np.isfinite(v)]))
        ranks.append(np.searchsorted(np.quantile(v, qs), v, side="left") / 1000.0)
    meta["sqi_v"] = np.mean(ranks, axis=0)

    meta.to_parquet(C.VITALDB_PROC / "meta_sqi.parquet", index=False)
    np.savez_compressed(CACHE, **grid)
    with open(C.RESULTS / "e10_sqi_validation.json", "w") as fh:
        json.dump({"validation": val.to_dict("records"), "signs": signs,
                   "retained": keep, "n_cases": len(cases)}, fh, indent=2)
    return meta, grid


META, GRID = build()
Y = (META["map"].to_numpy() < C.MAP_THRESHOLD_MMHG).astype(np.float64)
SQIV = META["sqi_v"].to_numpy()
CASE = META["case"].to_numpy()
CASES = sorted(META["case"].unique().tolist())
HRERR = META["hr_err"].to_numpy()
# Stratifier: the device's own pulse-rate estimate. Observable on-device, label-free, and
# physiologically linked to circulatory state -- the role motion plays in DaLiA.
_e = np.quantile(META["hr_pleth"].to_numpy(), np.linspace(0, 1, N_STRATA + 1)[1:-1])
STRATA = np.searchsorted(_e, META["hr_pleth"].to_numpy(), side="right").astype(np.int8)


def split(seed):
    tr = np.zeros(len(META), dtype=bool)
    for c in CASES:
        idx = np.flatnonzero(CASE == c)
        a, _ = F.block_split(len(idx), seed=F.split_seed(seed, c))
        tr[idx[a]] = True
    return tr, ~tr


def run_policy(rate, decim, bits, correction="none", seed=0, control=False,
               n_rounds=C.N_ROUNDS, n_clients=0, per_client=0):
    key = f"d{decim}_b{bits}"
    X, B, Xff = GRID[f"X_{key}"], GRID[f"B_{key}"], GRID["X_d1_b16"]
    tr, te = split(seed)
    rng = np.random.default_rng(seed * 7919 + 13)

    # DaLiA can only reach 120 clients by session-sharding its 15 subjects, which ties
    # client count to samples-per-client. Here the clients are 94 genuine, unrelated
    # surgical cases, so the same sweep can be run without that confound: `n_clients`
    # selects how many real cases participate and `per_client` pins how much each sends.
    cases = CASES if not n_clients else CASES[:n_clients]

    tau = A.tau_for_rate(SQIV[tr], rate)
    adm = tr & (SQIV >= tau)
    if control:
        pool = np.flatnonzero(tr)
        adm = np.zeros(len(META), dtype=bool)
        adm[rng.choice(pool, size=int((tr & (SQIV >= tau)).sum()), replace=False)] = True

    clients, byte_t = [], 0
    for c in cases:
        s_idx = np.flatnonzero((CASE == c) & tr)
        s_adm = np.flatnonzero((CASE == c) & adm)
        if per_client and len(s_adm) > per_client:
            s_adm = np.sort(rng.choice(s_adm, size=per_client, replace=False))
        if len(s_adm) < 10:
            continue
        seen, sent = A.censoring_counts(STRATA[s_idx], np.isin(s_idx, s_adm), N_STRATA)
        byte_t += int(B[s_adm].sum())
        sw = (CR.ht_weights(STRATA[s_adm], seen, sent) if correction == "ht"
              else np.ones(len(s_adm)))
        clients.append((X[s_adm], Y[s_adm], sw, len(s_idx)))
    if not clients:
        return None
    if correction == "ht":
        byte_t += A.counter_bytes(N_STRATA) * len(clients)

    Xall = np.vstack([c[0] for c in clients])
    wall = np.concatenate([c[2] for c in clients])
    sc = FL.Standardizer().fit(Xall, wall)
    clients = [(sc.transform(c[0]), c[1], c[2], c[3]) for c in clients]

    t = {}
    with M.measured(t):
        w = FL.fedavg(clients, n_rounds=n_rounds, seed=seed)

    s_m = FL.predict(w, sc.transform(X[te]))
    s_f = FL.predict(w, sc.transform(Xff[te]))
    return dict(rate=rate, decim=decim, bits=bits, correction=correction, seed=seed,
                control=control, n_rounds=n_rounds, n_clients=len(clients),
                n_cases_req=n_clients, per_client=per_client,
                bytes=byte_t, n_train=int(adm.sum()),
                auroc=roc_auc_score(Y[te], s_m), auprc=average_precision_score(Y[te], s_m),
                auroc_ff=roc_auc_score(Y[te], s_f),
                prev_train=float(Y[adm].mean()), prev_test=float(Y[te].mean()),
                hr_err_admitted=float(HRERR[adm].mean()), **t)


def _task(t):
    try:
        return run_policy(**t)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}", **t}


def main() -> None:
    tasks = []
    for seed in C.SEEDS:
        for r in C.CENSOR_RATES:
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed))
            tasks.append(dict(rate=r, decim=1, bits=16, seed=seed, control=True))
            if r > 0:
                tasks.append(dict(rate=r, decim=1, bits=16, correction="ht", seed=seed))
        for d, b in CODECS:
            tasks.append(dict(rate=0.0, decim=d, bits=b, seed=seed))
        # E14b -- the client sweep on genuine clients, with samples-per-client pinned so
        # that "more clients" cannot be confused with "smaller clients".
        for nc in VDB_CLIENT_GRID:
            tasks.append(dict(rate=0.5, decim=1, bits=16, seed=seed, n_clients=nc,
                              per_client=VDB_PER_CLIENT))
            tasks.append(dict(rate=0.5, decim=1, bits=16, seed=seed, n_clients=nc,
                              per_client=VDB_PER_CLIENT, control=True))
    print(f"\n{len(tasks)} VitalDB runs", flush=True)
    t = {}
    with M.measured(t):
        with Pool(min(10, os.cpu_count())) as p:
            rows = p.map(_task, tasks, chunksize=2)
    df = pd.DataFrame([r for r in rows if r is not None])
    df.to_csv(C.RESULTS / "e10_vitaldb_raw.csv", index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    print(f"done in {t['seconds'] / 60:.1f} min; {len(df) - n_err} ok, {n_err} failed")
    if n_err:
        print(df["error"].value_counts().head().to_string())
        return

    sw = df[df.per_client == VDB_PER_CLIENT]
    p = sw.pivot_table(index=["n_cases_req", "seed"], columns="control", values="auroc")
    p["gap"] = p[True] - p[False]
    g = p.groupby("n_cases_req")["gap"].agg(["mean", "std", "size"])
    g["ci"] = C.CI_Z * g["std"] / np.sqrt(g["size"])
    out = (p.groupby("n_cases_req").agg(selective=(False, "mean"), random=(True, "mean"))
           .join(g[["mean", "ci"]]).rename(columns={"mean": "gap"}))
    out.to_csv(C.RESULTS / "e14b_vitaldb_clients.csv")
    print(f"\n=== gap vs genuine client count, {VDB_PER_CLIENT} windows each, "
          f"50% discard ===")
    print(out.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
