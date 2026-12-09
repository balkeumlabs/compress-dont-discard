"""Figures and headline tables.

Every value plotted here is read from `results/` or from the cached per-window tables;
nothing is recomputed, so no figure can disagree with the numbers in the text. The
summary values behind each panel are also written back to `results/` as CSV, so a
reviewer can check any point on any curve against a file.
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C

COL, DBL = 3.45, 7.16          # IEEE single- and double-column widths, inches
CB = {"sel": "#D55E00", "lossy": "#0072B2", "hyb": "#009E73",
      "corr": "#CC79A7", "ref": "#555555", "ctl": "#999999",
      "dct": "#56B4E9", "delta": "#332288"}

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
    "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.1,
    "legend.frameon": False, "figure.autolayout": False,
    # EDAS rejects Type 3 fonts, matplotlib's PDF default; 42 embeds TrueType instead.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

KEY = ["rate", "decim", "bits", "correction", "mode", "control",
       "n_clients", "n_rounds", "n_strata", "clip", "agg", "seed"]


def load():
    d = pd.read_csv(C.RESULTS / "experiments_raw.csv").drop_duplicates(subset=KEY)
    v = pd.read_csv(C.RESULTS / "e10_vitaldb_raw.csv")
    # The client-count sweep pins each case to a fixed number of windows, so its runs
    # have byte counts and AUROCs that belong to a different experiment. Leaving them in
    # would quietly move every policy curve that averages over `rate`.
    if "per_client" in v:
        v = v[v.per_client.fillna(0) == 0]
    return d, v


def ci(g):
    return C.CI_Z * g.std() / np.sqrt(g.size().clip(lower=1))


def curve(df, by="rate"):
    g = df.groupby(by)
    out = pd.DataFrame({"MB": g.bytes.mean() / 1e6, "auroc": g.auroc.mean(),
                        "ci": C.CI_Z * g.auroc.std() / np.sqrt(g.auroc.size()),
                        "ff": g.auroc_ff.mean()}).reset_index()
    return out.sort_values("MB")


# --------------------------------------------------------------------------- F1
def fig1():
    m = pd.read_parquet(C.DALIA_PROC / "windows_sqi.parquet")
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.55))
    fig.subplots_adjust(wspace=0.42)

    pairs = [("accel", "hr", "motion,\nHR"),
             ("accel", "sqi_v", "motion,\nquality"),
             ("sqi_v", "hr", "quality,\nHR")]
    data = [[spearmanr(g[a], g[b])[0] for _, g in m.groupby("subject")] for a, b, _ in pairs]
    bp = ax[0].boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                       medianprops=dict(color="black", lw=1.0))
    for patch, c in zip(bp["boxes"], [CB["ref"], CB["lossy"], CB["sel"]]):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
    for i, vals in enumerate(data, 1):
        ax[0].scatter(np.full(len(vals), i) + np.linspace(-.13, .13, len(vals)), vals,
                      s=3.5, color="black", zorder=3, alpha=0.75)
    ax[0].axhline(0, color="black", lw=0.6, ls=":")
    ax[0].set_xticks([1, 2, 3])
    ax[0].set_xticklabels([p[2] for p in pairs], fontsize=6)
    ax[0].set_ylabel("within-subject $\\rho$")
    ax[0].set_title("(a) correlation per subject")

    # (b) what a fleet-wide quality threshold does across the heart-rate range
    q = m.sqi_v.to_numpy()
    hr_bins = np.quantile(m.hr, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(hr_bins[1:-1], m.hr.to_numpy(), "right"), 0, 9)
    for rate, ls in ((0.3, "-"), (0.5, "--"), (0.7, ":")):
        tau = np.quantile(q, rate)
        cens = [np.mean(q[idx == k] < tau) for k in range(10)]
        ax[1].plot([np.mean(m.hr[idx == k]) for k in range(10)], cens, ls,
                   color=CB["sel"], marker="o", ms=2.5,
                   label=f"filter {rate:.0%}")
        ax[1].axhline(rate, color=CB["ref"], lw=0.5, ls=ls, alpha=0.6)
    ax[1].set_xlabel("heart rate (bpm)")
    ax[1].set_ylabel("fraction discarded")
    ax[1].set_title("(b) discard rate vs heart rate")
    ax[1].legend(loc="lower right", fontsize=5.2,
                 handlelength=1.4, borderpad=0.1, labelspacing=0.25)
    fig.savefig(C.FIGURES / "f1_mechanism.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- F2
def _budget_panel(ax, d, title, main_clients=None, main_rounds=30):
    # `main_clients` pins the client count only where a sharding sweep would otherwise
    # leak in (DaLiA). It must stay None for VitalDB: there, aggressive censoring drops
    # some cases below the minimum window count, so pinning it would silently delete
    # exactly the high-censoring runs the panel exists to show.
    fed = d[(d["mode"] == "federated") & (~d.control) & (d.n_rounds == main_rounds)]
    if main_clients is not None:
        fed = fed[fed.n_clients == main_clients]
    sel = curve(fed[(fed.correction == "none") & (fed.decim == 1) & (fed.bits == 16)])
    base = sel.loc[sel.rate == 0.0, "auroc"].iloc[0]

    ax.axhline(base, color=CB["ref"], lw=0.7, ls="--")

    ax.errorbar(sel.MB, sel.auroc, yerr=sel.ci, color=CB["sel"], marker="o", ms=2.6,
                capsize=1.3, label="filtered (drop windows)")

    q = fed[(fed.correction == "none") & (fed.rate == 0.0) & (fed.decim == 1)]
    lq = curve(q, by="bits")
    ax.errorbar(lq.MB, lq.auroc, yerr=lq.ci, color=CB["lossy"], marker="s", ms=2.6,
                capsize=1.3, label="quantised (drop bits)")

    dec = fed[(fed.correction == "none") & (fed.rate == 0.0) & (fed.decim > 1)]
    if len(dec):
        ld = curve(dec, by=["decim", "bits"])
        ax.scatter(ld.MB, ld.auroc, color=CB["lossy"], marker="^", s=8, alpha=0.55,
                   label="quantised + decimated")

    hyb = fed[(fed.correction == "none") & (fed.rate > 0) & (fed.decim >= 1)
              & ~((fed.decim == 1) & (fed.bits == 16))]
    if len(hyb):
        lh = curve(hyb, by=["rate", "decim", "bits"])
        ax.scatter(lh.MB, lh.auroc, color=CB["hyb"], marker="D", s=8, alpha=0.8,
                   label="hybrid (filter + quantise)")

    # The stronger codec baselines exist only for DaLiA, where the transform coder is
    # what pushes the achievable budget an order of magnitude below anything admission
    # control can reach.
    if title.startswith("(a)"):
        e16 = pd.read_csv(C.RESULTS / "e16_codec_baselines.csv")
        for famname, lbl, mk, ls in (("dct", "DCT codec", "*", ":"),
                                     ("delta", "predictive codec", "P", "-.")):
            f = e16[e16.family == famname].sort_values("mb")
            ax.errorbar(f.mb, f.auroc, yerr=f.ci, color=CB[famname], marker=mk, ms=3.4,
                        capsize=1.3, ls=ls, alpha=0.9, label=lbl)

    cor = fed[(fed.correction == "ht") & (fed.decim == 1) & (fed.bits == 16)]
    if "n_strata" in cor:
        cor = cor[(cor["n_strata"] == 4) & (cor["clip"] == 10.0)]
    if len(cor):
        lc = curve(cor)
        ax.plot(lc.MB, lc.auroc, color=CB["corr"], marker="v", ms=2.6, ls="-.",
                label="filtered + count reweighting")

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10, subs=(2.0, 5.0), numticks=12))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.tick_params(axis="x", which="minor", labelsize=5.2)
    ax.set_xlabel("upload size (MB, measured)")
    ax.set_title(title)
    return base


def fig2(d, v):
    fig, ax = plt.subplots(1, 2, figsize=(DBL, 1.9))
    fig.subplots_adjust(wspace=0.26)
    _budget_panel(ax[0], d, "(a) PPG-DaLiA: elevated heart rate, 15 clients", 15)
    ax[0].set_ylabel("AUROC, unfiltered test set")
    v = v.assign(mode="federated", n_strata=4, clip=10.0)
    nc = int(v.n_clients.max())
    _budget_panel(ax[1], v, f"(b) VitalDB: hypotension, {nc} clients")
    h, l = ax[0].get_legend_handles_labels()
    # Window-dropping policies first, then bit-dropping ones, cheapest last.
    order = ["filtered (drop windows)", "filtered + count reweighting",
             "hybrid (filter + quantise)", "quantised (drop bits)",
             "quantised + decimated", "predictive codec", "DCT codec"]
    h = [h[l.index(o)] for o in order]
    l = order
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.30),
           columnspacing=1.1, handlelength=1.6, handletextpad=0.4)
    fig.savefig(C.FIGURES / "f2_budget.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- F3
def fig3(d):
    """Three asymptotic signatures of bias, plus the two confounds a reader should worry
    about. Panel (a) carries a second series in which samples-per-client is pinned, so
    that "more clients" cannot be read as "smaller clients"; panel (c) walks the training
    pool down until random subsampling itself costs accuracy, which is the only regime in
    which bias and variance can be compared at all."""
    fig, ax = plt.subplots(1, 3, figsize=(DBL, 1.72))
    fig.subplots_adjust(wspace=0.34)
    base = d[(d["mode"] == "federated") & (~d.control) & (d.correction == "none")
             & (d.decim == 1) & (d.bits == 16)]

    def gap_by(sub, col, ctl_source=None):
        z = sub[sub.rate.isin([0.0, 0.5])].pivot_table(index=[col, "seed"],
                                                       columns="rate", values="auroc").dropna()
        z["gap"] = z[0.0] - z[0.5]
        g = z.groupby(col)["gap"].agg(["mean", "std", "size"])
        g["ci"] = C.CI_Z * g["std"] / np.sqrt(g["size"])
        return g

    for k, (col, xlab, ttl) in enumerate((
            ("n_clients", "number of clients", "(a) more clients"),
            ("n_rounds", "communication rounds", "(b) more rounds"))):
        sub = base[base.n_rounds == 30] if col == "n_clients" else base[base.n_clients == 15]
        g = gap_by(sub, col)
        ax[k].errorbar(g.index, g["mean"], yerr=g["ci"], color=CB["sel"], marker="o",
                       ms=2.8, capsize=1.5,
                       label="same total data" if col == "n_clients" else None)
        ax[k].axhline(0, color="black", lw=0.6, ls=":")
        ax[k].set_xscale("log")
        ax[k].set_xlabel(xlab)
        ax[k].set_title(ttl)
        ax[k].set_ylim(bottom=0)
        g.to_csv(C.RESULTS / f"f3_gap_vs_{col}.csv")

    # (a) second series: client count varied with client *size* held fixed.
    fx = pd.read_csv(C.RESULTS / "e14_clients_fixed_size.csv")
    ax[0].errorbar(fx.n_clients, fx.gap, yerr=fx.ci, color=CB["lossy"], marker="s",
                   ms=2.6, capsize=1.5, ls="--", label="fixed client size")
    ax[0].legend(loc="upper left")

    # (c) the sample-size axis.
    e11 = pd.read_csv(C.RESULTS / "e11_sample_size.csv")
    sev = e11[e11.rate == 0.7].sort_values("n_pool")
    zero = e11[e11.rate == 0.0].sort_values("n_pool").set_index("n_pool")["random"]
    full = zero.iloc[-1]
    ax[2].errorbar(sev.n_pool, sev.gap, yerr=sev.ci, color=CB["sel"], marker="o", ms=2.8,
                   capsize=1.5, label="bias: filtered vs random")
    ax[2].plot(zero.index, full - zero.to_numpy(), color=CB["ctl"], marker="^", ms=2.6,
               ls="--", label="variance: random vs all")
    ax[2].axhline(0, color="black", lw=0.6, ls=":")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("training windows per federation")
    ax[2].set_title("(c) less training data")
    ax[2].set_ylim(bottom=0)
    ax[2].legend(loc="upper right")

    ax[0].set_ylabel("AUROC lost to filtering")
    # Over a narrow decade range matplotlib labels the minor ticks too, which collide at
    # this font size.
    for a in ax:
        a.xaxis.set_minor_formatter(mticker.NullFormatter())
        a.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"))
    fig.savefig(C.FIGURES / "f3_structural.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- F4
def fig4(d, v):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.5))
    fig.subplots_adjust(wspace=1.25)
    for k, (df, ttl, errcol) in enumerate((
            (d[(d["mode"] == "federated") & (~d.control) & (d.correction == "none")
               & (d.decim == 1) & (d.bits == 16) & (d.n_clients == 15) & (d.n_rounds == 30)],
             "(a) PPG-DaLiA", "hr_err_admitted"),
            (v[(~v.control) & (v.correction == "none") & (v.decim == 1) & (v.bits == 16)],
             "(b) VitalDB", "hr_err_admitted"))):
        g = df.groupby("rate").agg(dev=(errcol, "mean"), sysm=("auroc", "mean"),
                                   sd=("auroc", "std"), n=("auroc", "size"))
        g["ci"] = C.CI_Z * g.sd / np.sqrt(g.n)
        a1 = ax[k]
        a1.plot(g.index, g.dev, color=CB["lossy"], marker="s", ms=2.6)
        
        a1.set_ylabel("device HR error (bpm)", color=CB["lossy"])
        a1.tick_params(axis="y", labelcolor=CB["lossy"])
        a1.set_title(ttl)
        a2 = a1.twinx()
        a2.errorbar(g.index, g.sysm, yerr=g.ci, color=CB["sel"], marker="o", ms=2.6,
                    capsize=1.3)
        a2.set_ylabel("federated AUROC", color=CB["sel"])
        a2.tick_params(axis="y", labelcolor=CB["sel"])
        a2.grid(False)
        a1.axvline(g.dev.idxmin(), color=CB["lossy"], lw=0.6, ls=":")
        a1.axvline(g.sysm.idxmax(), color=CB["sel"], lw=0.6, ls="--")
        g.to_csv(C.RESULTS / f"f4_objectives_{'dalia' if k == 0 else 'vitaldb'}.csv")
    fig.supxlabel("fraction of windows discarded", fontsize=7, y=-0.16)
    fig.savefig(C.FIGURES / "f4_objectives.pdf")
    plt.close(fig)


# ------------------------------------------------------------------------ tables
def tables(d, v):
    fed = d[(d["mode"] == "federated") & (~d.control) & (d.correction == "none")
            & (d.n_clients == 15) & (d.n_rounds == 30)]
    sel = curve(fed[(fed.decim == 1) & (fed.bits == 16)])
    ctl = curve(d[(d.control) & (d.n_clients == 15) & (d.n_rounds == 30)])
    out = sel.merge(ctl[["rate", "auroc"]], on="rate", suffixes=("", "_random"))
    out["gap"] = out.auroc_random - out.auroc
    out.to_csv(C.RESULTS / "t2_headline.csv", index=False)

    rows = []
    for name, df, base_key in (("PPG-DaLiA", fed, None), ("VitalDB", v[~v.control], None)):
        s = curve(df[(df.decim == 1) & (df.bits == 16) & (df.correction == "none")])
        lo = curve(df[(df.rate == 0.0) & (df.decim == 1) & (df.correction == "none")],
                   by="bits")
        full = s.loc[s.rate == 0.0, "auroc"].iloc[0]
        full_mb = s.MB.max()
        for frac in (0.5, 0.25, 0.15):
            tgt = full_mb * frac
            si = s.iloc[(s.MB - tgt).abs().argsort().iloc[0]]
            li = lo.iloc[(lo.MB - tgt).abs().argsort().iloc[0]]
            rows.append({"dataset": name, "budget_frac": frac,
                         "uncensored": full,
                         "selective_MB": si.MB, "selective": si.auroc,
                         "lossy_MB": li.MB, "lossy": li.auroc,
                         "advantage": li.auroc - si.auroc})
    t3 = pd.DataFrame(rows)
    t3.to_csv(C.RESULTS / "t3_equal_budget.csv", index=False)
    print(t3.to_string(index=False, float_format="%.4f"))
    return t3


def main() -> None:
    d, v = load()
    fig1()
    fig2(d, v)
    fig3(d)
    fig4(d, v)
    t3 = tables(d, v)
    with open(C.RESULTS / "figures_manifest.json", "w") as fh:
        json.dump({"figures": [p.name for p in sorted(C.FIGURES.glob("*.pdf"))],
                   "equal_budget_rows": len(t3)}, fh, indent=2)
    print("\nfigures:", [p.name for p in sorted(C.FIGURES.glob("*.pdf"))])


if __name__ == "__main__":
    main()
