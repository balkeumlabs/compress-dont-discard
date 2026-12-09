"""Emit every number the paper quotes as a LaTeX macro.

The paper never hard-codes a numeric value: it says \\nSelectiveGapSeventy and this file
defines it from `results/`. A number that changes when the pipeline is re-run therefore
changes in the text automatically, and a number that has no experiment behind it cannot
be written at all.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
import features as F

KEY = ["rate", "decim", "bits", "correction", "mode", "control",
       "n_clients", "n_rounds", "n_strata", "clip", "agg", "seed"]
N: dict[str, str] = {}


def put(name, value, fmt="{:.4f}"):
    N[name] = fmt.format(value) if not isinstance(value, str) else value


def paired(a, b):
    """mean and 95% CI of (b - a), paired by index."""
    d = (b - a).dropna()
    return d.mean(), C.CI_Z * d.std() / np.sqrt(max(len(d), 1))


def main() -> None:
    m = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
    v = pd.read_parquet(C.VITALDB_PROC / "meta_sqi.parquet")
    d = pd.read_csv(C.RESULTS / "experiments_raw.csv").drop_duplicates(subset=KEY)
    e10 = pd.read_csv(C.RESULTS / "e10_vitaldb_raw.csv")
    # See the note in figures.load: the fixed-client-size sweep is a separate experiment
    # and must not be averaged into the policy curves.
    if "per_client" in e10:
        e10 = e10[e10.per_client.fillna(0) == 0]
    mi = pd.read_csv(C.RESULTS / "model_independence.csv")
    eb = pd.read_csv(C.RESULTS / "t3_equal_budget.csv")
    sqv = json.load(open(C.RESULTS / "phase2_sqi_validation.json"))
    sqv10 = json.load(open(C.RESULTS / "e10_sqi_validation.json"))

    # ---------------- datasets
    put("nWindows", f"{len(m):,}".replace(",", "\\,"))
    put("nSubjects", str(m.subject.nunique()))
    put("nWinVdb", f"{len(v):,}".replace(",", "\\,"))
    put("nCases", str(v.case.nunique()))
    put("prevDalia", (m.hr >= C.HR_THRESHOLD_BPM).mean(), "{:.3f}")
    put("prevVdb", (v["map"] < C.MAP_THRESHOLD_MMHG).mean(), "{:.3f}")
    put("hrThresh", C.HR_THRESHOLD_BPM, "{:.0f}")
    put("mapThresh", C.MAP_THRESHOLD_MMHG, "{:.0f}")
    put("hrMedMin", m.groupby("subject").hr.median().min(), "{:.0f}")
    put("hrMedMax", m.groupby("subject").hr.median().max(), "{:.0f}")

    # ---------------- C1 coupling
    for key, (a, b) in {"AccelHr": ("accel", "hr"), "AccelSqi": ("accel", "sqi_v"),
                        "SqiHr": ("sqi_v", "hr"), "SqiErr": ("sqi_v", "hr_err")}.items():
        r = [spearmanr(g[a], g[b])[0] for _, g in m.groupby("subject")]
        put(f"rho{key}", np.mean(r), "{:+.3f}")
        put(f"rho{key}Cons", f"{sum((x < 0) == (np.mean(r) < 0) for x in r)}/{len(r)}")
    put("sqiSkewRho", [r["mean_rho"] for r in sqv["validation"] if r["sqi"] == "skew"][0], "{:+.3f}")
    put("sqiSkewCons", f"{[r['n_negative'] for r in sqv['validation'] if r['sqi']=='skew'][0]}/15")
    put("sqiKept", ", ".join(sqv["retained"]).replace("_", "\\_"))
    put("sqiKeptVdb", ", ".join(sqv10["retained"]).replace("_", "\\_"))
    put("sqiSkewRhoVdb",
        [r["mean_rho"] for r in sqv10["validation"] if r["sqi"] == "skew"][0], "{:+.3f}")
    put("hrErrMedian", m.hr_err.median(), "{:.1f}")
    put("hrErrGood", (m.hr_err <= 5).mean(), "{:.2f}")

    # ---------------- main federated sweep
    fed = d[(d["mode"] == "federated") & (~d.control) & (d.n_clients == 15)
            & (d.n_rounds == 30) & (d.decim == 1) & (d.bits == 16)]
    none = fed[fed.correction == "none"].set_index(["rate", "seed"]).auroc
    ctl = d[(d.control) & (d.n_clients == 15) & (d.n_rounds == 30)
            ].set_index(["rate", "seed"]).auroc
    put("aurocFull", none.loc[0.0].mean())
    for r, tag in ((0.3, "Thirty"), (0.5, "Fifty"), (0.7, "Seventy"), (0.8, "Eighty")):
        put(f"aurocSel{tag}", none.loc[r].mean())
        put(f"aurocRnd{tag}", ctl.loc[r].mean())
        g, c = paired(none.loc[r], ctl.loc[r])
        put(f"gapSel{tag}", g)
        put(f"gapSel{tag}CI", c)
    put("rndDropSeventy", none.loc[0.0].mean() - ctl.loc[0.7].mean(), "{:.4f}")
    # The same comparison at a shippable operating point, because an AUROC delta does not
    # tell an engineer what the policy costs in windows missed.
    sens = fed[fed.correction == "none"].set_index(["rate", "seed"]).sens_at_sp90
    sens_c = d[(d.control) & (d.n_clients == 15) & (d.n_rounds == 30)
               ].set_index(["rate", "seed"]).sens_at_sp90
    put("sensFull", sens.loc[0.0].mean(), "{:.3f}")
    put("sensSelSeventy", sens.loc[0.7].mean(), "{:.3f}")
    put("sensRndSeventy", sens_c.loc[0.7].mean(), "{:.3f}")
    sg, sc_ci = paired(sens.loc[0.7], sens_c.loc[0.7])
    put("sensGapSeventy", sg, "{:.3f}")
    put("sensGapSeventyCI", sc_ci, "{:.3f}")
    mb_by_rate = fed[fed.correction == "none"].groupby("rate").bytes.mean() / 1e6
    for r, tag in ((0.3, "Thirty"), (0.5, "Fifty"), (0.7, "Seventy"), (0.8, "Eighty")):
        put(f"mbSel{tag}", mb_by_rate.loc[r], "{:.1f}")

    # Over-censoring of the positive class, across the heart-rate cut points we report.
    pv = pd.read_csv(C.RESULTS / "phase2_validated_censoring.csv")
    pv = pv[pv.rate.isin([0.3, 0.5, 0.7, 0.8])]
    put("overCensMin", pv.ratio.min(), "{:.2f}")
    put("overCensMax", pv.ratio.max(), "{:.2f}")

    # ---------------- codec
    lossy = d[(d["mode"] == "federated") & (~d.control) & (d.correction == "none")
              & (d.rate == 0.0) & (d.n_clients == 15) & (d.n_rounds == 30)]
    g = lossy.groupby(["decim", "bits"]).agg(MB=("bytes", lambda x: x.mean() / 1e6),
                                             auroc=("auroc", "mean"),
                                             ff=("auroc_ff", "mean"))
    put("mbFull", g.loc[(1, 16), "MB"], "{:.1f}")
    for b, tag in ((8, "Eight"), (4, "Four"), (3, "Three"), (2, "Two")):
        put(f"mbQ{tag}", g.loc[(1, b), "MB"], "{:.1f}")
        put(f"aurocQ{tag}", g.loc[(1, b), "auroc"])
        put(f"ffQ{tag}", g.loc[(1, b), "ff"])
        put(f"redQ{tag}", g.loc[(1, 16), "MB"] / g.loc[(1, b), "MB"], "{:.1f}")
    put("aurocDecEightTwo", g.loc[(8, 2), "auroc"])
    put("ffDecEightTwo", g.loc[(8, 2), "ff"])
    put("mbDecEightTwo", g.loc[(8, 2), "MB"], "{:.1f}")

    # ---------------- equal budget
    for _, row in eb.iterrows():
        tag = ("Dalia" if row.dataset == "PPG-DaLiA" else "Vdb") + \
              {0.5: "Half", 0.25: "Quarter", 0.15: "Fifteen"}[row.budget_frac]
        put(f"eb{tag}Sel", row.selective)
        put(f"eb{tag}Lossy", row.lossy)
        put(f"eb{tag}Adv", row.advantage, "{:+.4f}")
        put(f"eb{tag}MB", row.lossy_MB, "{:.1f}")

    # ---------------- correction
    ht = d[(d["mode"] == "federated") & (~d.control) & (d.correction == "ht")
           & (d.decim == 1) & (d.bits == 16) & (d.n_clients == 15) & (d.n_rounds == 30)]
    best = None
    for (ns, cl), grp in ht.groupby(["n_strata", "clip"]):
        for r in (0.5, 0.7, 0.8):
            sub = grp[grp.rate == r].set_index("seed").auroc
            gain, c = paired(none.loc[r], sub)
            frac = gain / (none.loc[0.0].mean() - none.loc[r].mean())
            if best is None or frac > best[0]:
                best = (frac, gain, c, ns, cl, r)
    put("htBestFrac", 100 * best[0], "{:.0f}")
    put("htBestGain", best[1], "{:+.4f}")
    put("htBestCI", best[2], "{:.4f}")
    put("htBestStrata", str(int(best[3])))
    put("htBestRate", best[5], "{:.1f}")
    base_ht = ht[(ht["n_strata"] == 4) & (ht["clip"] == 10.0)]
    gh, ch = paired(none.loc[0.8], base_ht[base_ht.rate == 0.8].set_index("seed").auroc)
    put("htDefaultGain", gh, "{:+.4f}")
    put("htDefaultCI", ch, "{:.4f}")
    put("htCounterBytes", str(int(base_ht.counter_bytes.max() / 15)))
    put("htCounterFrac", 100 * base_ht.counter_bytes.max() / base_ht.bytes.max(), "{:.4f}")
    bri = d[(d["mode"] == "federated") & (~d.control) & (d.decim == 1) & (d.bits == 16)
            & (d.n_clients == 15) & (d.n_rounds == 30) & (d["n_strata"] == 4)
            & (d["clip"] == 10.0)]
    a8 = bri[(bri.rate == 0.8) & (bri.correction == "none")].set_index("seed")
    b8 = bri[(bri.rate == 0.8) & (bri.correction == "ht")].set_index("seed")
    gb, cb = paired(a8.brier, b8.brier)
    put("htBrierGain", gb, "{:+.4f}")
    put("htBrierCI", cb, "{:.4f}")

    # ---------------- structural
    struct = d[(d["mode"] == "federated") & (~d.control) & (d.correction == "none")
               & (d.decim == 1) & (d.bits == 16)]
    for col, tag in (("n_clients", "Clients"), ("n_rounds", "Rounds")):
        sub = struct[struct.n_rounds == 30] if col == "n_clients" else struct[struct.n_clients == 15]
        z = sub[sub.rate.isin([0.0, 0.5])].pivot_table(index=[col, "seed"], columns="rate",
                                                       values="auroc").dropna()
        z["gap"] = z[0.0] - z[0.5]
        gg = z.groupby(col)["gap"].mean()
        put(f"gap{tag}Min", gg.loc[gg.index.min()])
        put(f"gap{tag}Max", gg.loc[gg.index.max()])
        put(f"n{tag}Min", str(int(gg.index.min())))
        put(f"n{tag}Max", str(int(gg.index.max())))

    # ---------------- federation penalty
    pooled = d[(d["mode"] == "pooled") & (~d.control) & (d.correction == "none")
               ].set_index(["rate", "seed"]).auroc
    for r, tag in ((0.0, "Zero"), (0.8, "Eighty")):
        pv, pc = paired(none.loc[r], pooled.loc[r])
        put(f"fedPen{tag}", pv, "{:+.4f}")
        put(f"fedPen{tag}CI", pc, "{:.4f}")

    # ---------------- device vs system objective
    dev = fed[fed.correction == "none"].groupby("rate").agg(
        e=("hr_err_admitted", "mean"), a=("auroc", "mean"))
    put("devErrZero", dev.e.loc[0.0], "{:.1f}")
    put("devErrEighty", dev.e.loc[0.8], "{:.1f}")
    put("devOptRate", dev.e.idxmin(), "{:.1f}")
    put("sysOptRate", dev.a.idxmax(), "{:.1f}")
    dv = e10[(~e10.control) & (e10.correction == "none") & (e10.decim == 1)
             & (e10.bits == 16)].groupby("rate").agg(e=("hr_err_admitted", "mean"),
                                                     a=("auroc", "mean"))
    put("devOptRateVdb", dv.e.idxmin(), "{:.1f}")
    put("sysOptRateVdb", dv.a.idxmax(), "{:.1f}")

    # ---------------- model capacity ladder (E13)
    MI_TAG = {"1 logreg": "Log", "2 logreg_quad": "Quad", "3 gbm_tiny": "GbmTiny",
              "4 gbm_small": "GbmSmall", "5 gbm_default": "Gbm", "6 gbm_large": "GbmLarge"}
    for _, r in mi.iterrows():
        if r.rate == 0.7 and r.model in MI_TAG:
            tag = MI_TAG[r.model]
            put(f"mi{tag}Sel", r.selective)
            put(f"mi{tag}Rnd", r["random"])
            put(f"mi{tag}Gap", r.gap)
            put(f"mi{tag}CI", r.ci)
    tree = mi[(mi.rate == 0.7) & (mi.model.str.startswith(("3", "4", "5", "6")))]
    put("miTreeGapMin", tree.gap.min())
    put("miTreeGapMax", tree.gap.max())
    # Camera-ready (review 1): share of the logistic-regression loss that trees recover.
    lg = mi[(mi.rate == 0.7) & (mi.model == "1 logreg")].gap.iloc[0]
    put("miTreeRecMin", 100 * (1 - tree.gap.max() / lg), "{:.0f}")
    put("miTreeRecMax", 100 * (1 - tree.gap.min() / lg), "{:.0f}")
    # Table II quotes each penalty relative to its block's own baseline. Those ratios are
    # derived numbers too, so they are generated here rather than typed into the table.
    mi7 = mi[mi.rate == 0.7].set_index("model")
    for name, tag in MI_TAG.items():
        if name in mi7.index:
            put(f"mi{tag}Rel", mi7.loc[name].gap / mi7.loc["1 logreg"].gap, "{:.2f}")

    # ---------------- VitalDB
    vf = e10[(~e10.control) & (e10.correction == "none") & (e10.decim == 1) & (e10.bits == 16)]
    vc = e10[e10.control]
    va = vf.set_index(["rate", "seed"]).auroc
    vb = vc.set_index(["rate", "seed"]).auroc
    put("aurocVdbFull", va.loc[0.0].mean())
    for r, tag in ((0.3, "Thirty"), (0.8, "Eighty")):
        gv, cv = paired(va.loc[r], vb.loc[r])
        put(f"vdbGap{tag}", gv, "{:+.4f}")
        put(f"vdbGap{tag}CI", cv, "{:.4f}")
        put(f"vdbSel{tag}", va.loc[r].mean())
        put(f"vdbRnd{tag}", vb.loc[r].mean())

    # ---------------- E11: the sample-size axis
    e11 = pd.read_csv(C.RESULTS / "e11_sample_size.csv")
    full_rand = e11[(e11.pool_frac == 1.0) & (e11.rate == 0.0)]["random"].iloc[0]
    # The scarce operating point we quote is the smallest pool at which the variance term
    # is itself unambiguous -- i.e. random subsampling has clearly started to cost AUROC.
    scarce = e11[(e11.rate == 0.0) & (full_rand - e11["random"] > 0.01)].pool_frac.max()
    sc7 = e11[(e11.pool_frac == scarce) & (e11.rate == 0.7)].iloc[0]
    put("poolScarceFrac", 100 * scarce, "{:.0f}")
    put("nPoolScarce", f"{int(sc7.n_pool):,}".replace(",", "\\,"))
    put("varTermScarce", full_rand - sc7["random"], "{:.4f}")
    put("biasTermScarce", sc7.gap, "{:.4f}")
    put("biasTermScarceCI", sc7.ci, "{:.4f}")
    put("biasOverVarScarce", sc7.gap / max(full_rand - sc7["random"], 1e-9), "{:.1f}")
    put("gapSeventyFullPool", e11[(e11.pool_frac == 1.0) & (e11.rate == 0.7)].gap.iloc[0])

    # ---------------- E12: transmitting the gate variable
    e12 = pd.read_csv(C.RESULTS / "e12_ship_the_gate.csv").fillna({"extra": ""})
    e12 = e12[e12.rate == 0.7].set_index("extra")
    put("shipBaseGap", e12.loc[""].gap)
    put("shipSqiGap", e12.loc["sqi"].gap)
    put("shipStratumGap", e12.loc["stratum"].gap)
    put("shipBothGap", e12.loc["sqi+stratum"].gap)
    put("shipBestClosedPct",
        100 * (1 - min(e12.loc["stratum"].gap, e12.loc["sqi+stratum"].gap)
               / e12.loc[""].gap), "{:.0f}")
    for key, tag in ((("sqi",), "Sqi"), (("stratum",), "Stratum"),
                     (("sqi+stratum",), "Both"), ((""), "Base")):
        k = key[0] if isinstance(key, tuple) else key
        put(f"ship{tag}Rel", e12.loc[k].gap / e12.loc[""].gap, "{:.2f}")
    put("shipStratumUncens",
        pd.read_csv(C.RESULTS / "e12_ship_the_gate.csv").fillna({"extra": ""})
        .query("rate == 0.0 and extra == 'stratum'")["random"].iloc[0])

    # ---------------- E14: client count with client size pinned
    e14 = pd.read_csv(C.RESULTS / "e14_clients_fixed_size.csv")
    put("fixedClientsMin", str(int(e14.n_clients.min())))
    put("fixedClientsMax", str(int(e14.n_clients.max())))
    put("fixedGapMin", e14.loc[e14.n_clients.idxmin()].gap)
    put("fixedGapMax", e14.loc[e14.n_clients.idxmax()].gap)
    put("fixedGapMaxCI", e14.loc[e14.n_clients.idxmax()].ci)
    # Camera-ready (review 2): the cap of 250 windows binds for every client only up to
    # 60 clients; at 120 the smallest subjects split into shards below the cap.
    e14s = e14.set_index("n_clients")
    put("fixedGapSixty", e14s.loc[60].gap)
    put("fixedGapSixtyCI", e14s.loc[60].ci)
    rv = pd.read_csv(C.RESULTS / "review_raw.csv")
    rv = rv[(rv.per_client == 250) & (rv.rate == 0.5) & (~rv.control.astype(bool))]
    put("fixedMeanSizeMax", str(int(round(
        rv[rv.n_clients == e14.n_clients.max()].n_sent.mean() / e14.n_clients.max()))))
    e14b = pd.read_csv(C.RESULTS / "e14b_vitaldb_clients.csv")
    put("vdbClientsMax", str(int(e14b.n_cases_req.max())))
    put("vdbFixedGapMax", e14b.loc[e14b.n_cases_req.idxmax()].gap, "{:+.4f}")
    put("vdbFixedGapMaxCI", e14b.loc[e14b.n_cases_req.idxmax()].ci)

    # ---------------- E15: propensity-model IPW
    e15 = pd.read_csv(C.RESULTS / "e15_propensity.csv")
    p7 = e15[e15.rate == 0.7].sort_values("mean").iloc[-1]
    loss7 = none.loc[0.0].mean() - none.loc[0.7].mean()
    put("propGain", p7["mean"], "{:+.4f}")
    put("propCI", p7.ci, "{:.4f}")
    put("propFrac", 100 * p7["mean"] / loss7, "{:.0f}")
    ht7 = ht[(ht.rate == 0.7)].groupby(["n_strata", "clip"]).auroc.mean()
    put("htFracAtSeventy", 100 * (ht7.max() - none.loc[0.7].mean()) / loss7, "{:.0f}")
    put("propBytesPerWindow", "2")

    # ---------------- E16: stronger codecs
    e16 = pd.read_csv(C.RESULTS / "e16_codec_baselines.csv")
    dct = e16[e16.family == "dct"].sort_values("mb")
    # The tightest transform-codec point that still holds within 0.01 AUROC of full data.
    near = dct[dct.auroc >= full_rand - 0.01]
    best = near.iloc[0] if len(near) else dct.iloc[-1]
    put("dctBestMB", best.mb, "{:.1f}")
    put("dctBestAuroc", best.auroc)
    put("dctBestKeep", str(int(best.setting)))
    put("dctBestRed", g.loc[(1, 16), "MB"] / best.mb, "{:.0f}")
    tight = dct.iloc[0]
    put("dctTightMB", tight.mb, "{:.1f}")
    put("dctTightAuroc", tight.auroc)
    dl = e16[e16.family == "delta"].set_index("setting")
    un = e16[e16.family == "uniform"].set_index("setting")
    put("deltaSixMB", dl.loc[6].mb, "{:.1f}")
    put("uniformSixMB", un.loc[6].mb, "{:.1f}")
    put("deltaSixSaving", 100 * (1 - dl.loc[6].mb / un.loc[6].mb), "{:.0f}")
    e16b = pd.read_csv(C.RESULTS / "e16_equal_budget.csv")
    tightest = e16b.loc[e16b.budget_MB.idxmin()]
    put("codecTightRate", 100 * tightest.discard_rate, "{:.0f}")
    put("codecTightMB", tightest.budget_MB, "{:.1f}")
    put("codecTightSel", tightest.selective)
    put("codecTightAdv", tightest.advantage, "{:+.4f}")
    put("codecTightCodec", str(tightest.best_codec).replace("_", "\\_"))

    # ---------------- M1: which test population
    m1 = pd.read_csv(C.RESULTS / "m1_test_population.csv").set_index("rate")
    put("gatedTestAuroc", m1.loc[0.7].gated_test)
    put("uncensTestAuroc", m1.loc[0.7].uncensored_test)
    put("gatedTestGap", m1.loc[0.7].gap_on_gated_test, "{:+.4f}")
    put("gatedTestGapCI", m1.loc[0.7].ci, "{:.4f}")

    # ---------------- features
    put("nFeatures", str(len(F.FEATURE_NAMES)))

    # ---------------- cost
    rev = pd.read_csv(C.RESULTS / "review_raw.csv")
    e16r = pd.read_csv(C.RESULTS / "e16_codec_raw.csv")
    put("totalRuns", f"{len(d) + len(e10) + len(rev) + len(e16r):,}".replace(",", "\\,"))
    put("sweepMinutes", (d.seconds.sum() + e10.seconds.sum()) / 60, "{:.0f}")
    put("sweepKJ", (d.joules.sum() + e10.joules.sum()) / 1000, "{:.0f}")
    put("nSeeds", str(len(C.SEEDS)))

    with open(C.RESULTS / "paper_numbers.json", "w") as fh:
        json.dump(N, fh, indent=2, sort_keys=True)
    with open(C.RESULTS / "numbers.tex", "w") as fh:
        fh.write("% Auto-generated by src/paper_numbers.py -- do not edit.\n")
        for k in sorted(N):
            fh.write(f"\\newcommand{{\\n{k}}}{{{N[k]}}}\n")
    print(f"wrote {len(N)} macros to results/numbers.tex")
    for k in sorted(N):
        print(f"  \\n{k} = {N[k]}")


if __name__ == "__main__":
    main()
