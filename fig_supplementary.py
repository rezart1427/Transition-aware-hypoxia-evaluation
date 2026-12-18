"""Supplementary Figures S1 to S5 (style of fig_style.py).
Usage: python fig_supplementary.py [s1 s2 s3 s4 s5]
Input: results/analyses (analyses.py), results/<resolution>/<fold>
(run_scoring.py) and results/importance (run_neural.py)
Output: results/supp_figs/Fig_S1.png and .pdf, and so on
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import config as C
import fig_style as FS

ROOT = Path(__file__).resolve().parent
RV = ROOT / "results" / "analyses"
OUT = ROOT / "results" / "supp_figs"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=600)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def s1():
    """Daily correlation between discharge and bottom DO by lag, before and after
    removal of monthly means (river_crosscorr_curve.csv)."""
    cc = pd.read_csv(RV / "river_crosscorr_curve.csv")
    fig, ax = plt.subplots(figsize=(FS.WIDTH_FULL, 2.9))
    curves = [("2019-2025 (all)", "2019–2025", "dodgerblue"),
              ("2019-2022 (training)", "2019–2022", "orangered")]
    for yrs, lab, col in curves:
        for ser, ls, txt in [("raw", "-", "observed"), ("monthly means removed", "--", "monthly means removed")]:
            x = cc[(cc.years == yrs) & (cc.series == ser)].sort_values("lag_days")
            ax.plot(x.lag_days, x.r, color=col, linestyle=ls, linewidth=1.0, label=f"{lab}, {txt}")
    ax.axhline(0, color="0.45", linewidth=0.6, linestyle=":", zorder=1)
    for d, lab in [(30, "30 d"), (90, "90 d"), (3118 / 24, "Model lag\n3118 h")]:
        ax.axvline(d, color="black", linewidth=0.6, linestyle="--", zorder=1)
        ax.text(d + 2.5, 0.97, lab, fontsize=6.3, color="black", va="top", ha="left")
    ax.set_xlim(0, 365)
    ax.set_ylim(-1, 1)
    ax.set_xticks(range(0, 361, 30))
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.yaxis.grid(True, **FS.GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.5, width=0.5, pad=2)
    ax.set_xlabel("Lag of discharge ahead of bottom DO (days)")
    ax.set_ylabel("Correlation coefficient")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, handlelength=2.4, columnspacing=1.5, borderaxespad=0.0)
    save(fig, "Fig_S1")


# ----------------------------------------------------------------------
# shared pieces
# ----------------------------------------------------------------------
FOLDS = [("main", 2024), ("fwd2025", 2025)]
COLS = [("daily", 7, "7 d"), ("daily", 14, "14 d"), ("daily", 28, "28 d"), ("hourly", 168, "168 h")]
NAME = {"climatology:ref": "Climatology", "persistence:ref": "Persistence", "ridge:memory": "Ridge AR",
        "rf:all": "RF", "xgb:all": "XGBoost", "tst:all": "TST", "tft:all": "TFT"}
LETTERS = "abcdefghijkl"


def sc(kind, res, fold):
    return pd.read_csv(C.RESULTS_DIR / res / fold / f"{kind}.csv")


def model_handle(key, line=False):
    col = FS.MODEL_COLORS[NAME[key]]
    return Line2D([0], [0], marker="o", linestyle="-" if line else "None", color=col, linewidth=1.0,
                  markersize=4.2, markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.35,
                  label=NAME[key])


def s2():
    """Reliability of the residual-based probabilities of DO < 3 mg/L, Jul-Sep targets,
    bins with at least five forecasts (reliability.csv of run_scoring.py)."""
    keys = ["climatology:ref", "ridge:memory", "rf:all", "xgb:all", "tst:all", "tft:all"]
    fig, axs = plt.subplots(2, 4, figsize=(FS.WIDTH_FULL, 4.1), sharex=True, sharey=True)
    plt.subplots_adjust(left=0.075, right=0.985, top=0.89, bottom=0.10, wspace=0.16, hspace=0.36)
    for i, (fold, year) in enumerate(FOLDS):
        for j, (res, L, lab) in enumerate(COLS):
            ax = axs[i, j]
            rel = sc("reliability", res, fold)
            ax.plot([0, 1], [0, 1], color="0.55", linewidth=0.6, linestyle="--", zorder=1)
            for key in keys:
                x = rel[(rel.lead == L) & (rel.key == key) & (rel.threshold == 3.0) & (rel.n >= 5)]
                x = x.sort_values("mean_prob")
                col = FS.MODEL_COLORS[NAME[key]]
                ax.plot(x.mean_prob, x.obs_freq, color=col, linewidth=1.0, marker="o", markersize=3.4,
                        markeredgecolor="white", markeredgewidth=0.35, zorder=3)
            ax.set_title(f"{lab}, {year}", pad=4, fontweight="normal")
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_aspect("equal")
            ax.tick_params(axis="both", length=2.5, width=0.5, pad=2)
            if i == 1:
                ax.set_xlabel("Forecast probability")
            if j == 0:
                ax.set_ylabel("Observed frequency")
            FS.panel_label(ax, LETTERS[i * 4 + j], x=-0.16, y=1.04)
    fig.legend(handles=[model_handle(k, line=True) for k in keys], loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=6, borderaxespad=0.0, handlelength=1.8, columnspacing=1.5)
    save(fig, "Fig_S2")


def s3():
    """Relative importance of the six predictor groups on the 2023 validation year, in percent
    of the total importance of each model: RF, XGBoost and TST block-permutation importance and
    TFT encoder selection weights. Horizontal bars with the value next to each bar (layout of
    Fig. S5); black lines = range over the five initializations of TST and TFT
    (importance_val.csv)."""
    from matplotlib.patches import Patch
    iv = pd.read_csv(RV / "importance_val.csv")
    iv = iv[iv.split == "val"]
    groups = ["memory", "stratification", "season", "wind", "river", "tide"]
    models = [("rf", "rf:all"), ("xgb", "xgb:all"), ("tst", "tst:all"), ("tft", "tft:all")]
    fig, axs = plt.subplots(2, 2, figsize=(FS.WIDTH_FULL, 6.3), sharex=True, sharey=True)
    plt.subplots_adjust(left=0.125, right=0.985, top=0.925, bottom=0.07, wspace=0.07, hspace=0.16)
    h = 0.19                                   # bar height; four bars per group
    for k, (ax, (res, L, lab)) in enumerate(zip(axs.ravel(), COLS)):
        for j, (m, key) in enumerate(models):
            x = iv[(iv.resolution == res) & (iv.lead == L) & (iv.model == m)].set_index("group").reindex(groups)
            if x["share"].isna().any() or abs(x["share"].sum() - 1) > 1e-6:
                raise ValueError(f"importance of {m} at {lab} does not sum to one")
            y = np.arange(len(groups)) + (j - 1.5) * h
            ax.barh(y, x["share"] * 100, height=h * 0.92, color=FS.MODEL_COLORS[NAME[key]],
                    edgecolor="none", zorder=3)
            for yy, v, lo, hi in zip(y, x["share"], x["share_min"], x["share_max"]):
                if hi - lo > 1e-9:                # range over the five initializations (TST, TFT)
                    ax.plot([lo * 100, hi * 100], [yy, yy], color="black", linewidth=0.6, zorder=4,
                            solid_capstyle="butt")
                ax.text(max(v, hi) * 100 + 1.2, yy, f"{v * 100:.0f}", va="center", ha="left", fontsize=5.4)
        ax.set_title(lab, pad=4, fontweight="normal")
        ax.set_yticks(np.arange(len(groups)))
        ax.set_yticklabels([g.capitalize() for g in groups])
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.grid(True, **FS.GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=3)
        if k >= 2:
            ax.set_xlabel("Relative importance (%)")
        FS.panel_label(ax, LETTERS[k], x=-0.03, y=1.02)
    fig.legend(handles=[Patch(facecolor=FS.MODEL_COLORS[NAME[k]], edgecolor="none", label=NAME[k])
                        for _, k in models],
               loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=4, borderaxespad=0.0,
               handlelength=1.2, handletextpad=0.45, columnspacing=1.8)
    save(fig, "Fig_S3")


def s4():
    """Event detection in July to September 2024 (events.csv): balanced accuracy at 4, 3 and
    2 mg/L (a-c) and precision against recall at 168 h and 28 d (d-f)."""
    from matplotlib.colors import Normalize
    thresholds = [4, 3, 2]
    model_order = ["tst:all", "tft:all", "rf:all", "xgb:all", "ridge:memory", "climatology:ref", "persistence:ref"]
    horizon_order = [("hourly", 168, "168 h"), ("daily", 7, "7 d"), ("daily", 14, "14 d"), ("daily", 28, "28 d")]
    bubble = {"168 h": "o", "28 d": "D"}
    ev = {res: sc("events", res, "main") for res in ["daily", "hourly"]}

    def val(res, L, key, thr, col):
        x = ev[res]
        x = x[(x.lead == L) & (x.key == key) & (x.threshold == float(thr)) & (x.period == "JAS")]
        if len(x) != 1:
            raise ValueError(f"expected one row for {res} {L} {key} {thr}, found {len(x)}")
        return float(x[col].iloc[0])

    fig = plt.figure(figsize=(FS.WIDTH_FULL, 4.85))
    grid = fig.add_gridspec(nrows=2, ncols=4, width_ratios=[1, 1, 1, 0.055], height_ratios=[1, 1],
                            left=0.075, right=0.94, bottom=0.12, top=0.91, wspace=0.18, hspace=0.45)
    axes = np.empty((2, 3), dtype=object)
    for r in range(2):
        for c in range(3):
            axes[r, c] = fig.add_subplot(grid[r, c])
    cax = fig.add_axes([0.90, 0.60, 0.015, 0.30])
    norm = Normalize(vmin=0.40, vmax=1.00)
    cmap = plt.get_cmap("YlGnBu")
    last = None
    for c, thr in enumerate(thresholds):
        ax = axes[0, c]
        m = np.array([[val(res, L, key, thr, "balanced_acc") for res, L, _ in horizon_order] for key in model_order])
        last = ax.imshow(m, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.set_xticks(np.arange(-0.5, len(horizon_order), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(model_order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                red, green, blue, _ = cmap(norm(m[i, j]))
                lum = 0.299 * red + 0.587 * green + 0.114 * blue
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=5.2,
                        fontweight="normal", color="white" if lum < 0.38 else "black")
        ax.set_title(rf"DO < {thr} mg L$^{{-1}}$", pad=4)
        ax.set_xticks(np.arange(len(horizon_order)))
        ax.set_xticklabels([h[2] for h in horizon_order], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(np.arange(len(model_order)))
        if c == 0:
            ax.set_yticklabels([NAME[k] for k in model_order])
            ax.set_ylabel("Model")
        else:
            ax.set_yticklabels([])
        ax.text(-0.10, 1.08, LETTERS[c], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, fontweight="bold")
        ax.tick_params(axis="both", length=2.2, width=0.5, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(last, cax=cax, extend="min")
    cb.set_label("Balanced accuracy", fontsize=7, labelpad=4)
    cb.set_ticks([0.5, 1.0])
    cb.ax.tick_params(labelsize=6.3, length=2.2, width=0.5)
    cb.outline.set_visible(False)
    cb.ax.minorticks_off()

    pts = {(thr, key, lab): (val(res, L, key, thr, "POD_recall"), val(res, L, key, thr, "precision"))
           for thr in thresholds for key in model_order for res, L, lab in horizon_order if lab in bubble}
    drawn = [v for p in pts.values() if np.isfinite(p[0]) and np.isfinite(p[1]) for v in p]
    low = 0.12 if min(drawn) >= 0.12 else -0.04
    for c, thr in enumerate(thresholds):
        ax = axes[1, c]
        ax.plot([0, 1], [0, 1], color="0.55", linewidth=0.6, linestyle="--", zorder=1)
        for key in model_order:
            for lab, mk in bubble.items():
                rec, pre = pts[(thr, key, lab)]
                if not (np.isfinite(rec) and np.isfinite(pre)):
                    print(f"  not drawn (undefined precision or recall): {NAME[key]} {lab} DO < {thr}")
                    continue
                ax.scatter(rec, pre, s=45, color=FS.MODEL_COLORS[NAME[key]], marker=mk, edgecolor="none",
                           linewidth=0.35, alpha=0.9, zorder=3, clip_on=False)
        ax.set_xlim(low, 1.02)
        ax.set_ylim(low, 1.02)
        ticks = [0.25, 0.50, 0.75, 1.00] if low > 0 else [0, 0.25, 0.50, 0.75, 1.00]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Recall")
        if c == 0:
            ax.set_ylabel("Precision")
        else:
            ax.set_yticklabels([])
        ax.text(-0.10, 1.08, LETTERS[3 + c], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", length=2.2, width=0.5, pad=1.5)
    mh = [Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=FS.MODEL_COLORS[NAME[k]],
                 markeredgecolor="none", markeredgewidth=0.35, markersize=4.8, label=NAME[k]) for k in model_order]
    hh = [Line2D([0], [0], marker=mk, linestyle="None", markerfacecolor="0.75", markeredgecolor="black",
                 markeredgewidth=0.35, markersize=4.8, label=lab) for lab, mk in bubble.items()]
    la = axes[1, 0]
    ml = la.legend(handles=mh, title="Model", loc="upper left", bbox_to_anchor=(0.01, 1.1), frameon=False,
                   borderaxespad=0.0, handletextpad=0.35, labelspacing=0.35, columnspacing=0.7)
    la.add_artist(ml)
    la.legend(handles=hh, title="Horizon", loc="upper left", bbox_to_anchor=(0.01, 0.42), frameon=False,
              borderaxespad=0.0, handletextpad=0.35, labelspacing=0.35, columnspacing=0.7)
    save(fig, "Fig_S4")


def s5():
    """TFT encoder variable selection weights without the relative time index, renormalized
    for each of the five initializations; bars = mean, black lines = range over the
    initializations."""
    from matplotlib.patches import Patch
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    category = {"Bottom_DO": "Memory", "Conn_R": "Hydrodynamics", "tide": "Hydrodynamics",
                "Drho": "Stratification", "DT": "Stratification", "rho_S": "Stratification",
                "T_S": "Stratification", "Julian_Cos": "Time", "Julian_Sin": "Time",
                "u_wind": "Atmosphere", "v_wind": "Atmosphere"}
    label = {"Bottom_DO": "Bottom DO", "Conn_R": "River discharge", "Drho": r"$\Delta\sigma_0$",
             "DT": r"$\Delta T$", "Julian_Cos": "Julian cos", "Julian_Sin": "Julian sin",
             "rho_S": r"Surface $\sigma_0$", "T_S": "Surface temperature", "tide": "Tide",
             "tide_range": "Tide range", "u_wind": "U wind", "v_wind": "V wind"}
    order = ["Memory", "Stratification", "Hydrodynamics", "Atmosphere", "Time"]

    def weights(res, H):
        parts = [pd.read_csv(C.RESULTS_DIR / "importance" / f"{res}__tft__all__H{H}__seed{s}.csv").assign(seed=s)
                 for s in C.SEEDS]
        a = pd.concat(parts)
        e = a[(a.block == "encoder") & (a.variable != "relative_time_idx")].copy()
        e["w"] = e["importance"] / e.groupby("seed")["importance"].transform("sum")
        t = e.groupby("variable")["w"].agg(["mean", "min", "max"]).reset_index()
        base = t.variable.str.replace("_dmean", "", regex=False).str.replace("tide_range", "tide", regex=False)
        t["Category"] = base.map(category)
        t["plot_name"] = [label.get(v, label.get(b)) for v, b in zip(t.variable, base)]
        if t[["Category", "plot_name"]].isna().any().any():
            raise ValueError(f"unmapped variable in {res} H{H}: {t[t.Category.isna()].variable.tolist()}")
        return t

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(FS.WIDTH_FULL, 5.8), sharex=False)
    plt.subplots_adjust(left=0.18, right=0.97, top=0.93, bottom=0.09, hspace=0.34)
    panels = [(axes[0], weights("hourly", 168), "168-hour forecast horizon | TFT", "a"),
              (axes[1], weights("daily", 28), "28-day forecast horizon | TFT", "b")]
    for ax, t, title, letter in panels:
        t = t.sort_values("mean", ascending=True)
        bars = ax.barh(t["plot_name"], t["mean"] * 100, color=[FS.GROUP_COLORS[c] for c in t["Category"]],
                       edgecolor="none", height=0.72, zorder=3)
        top = float(t["max"].max() * 100)
        off = max(0.25, top * 0.012)
        for bar, lo, hi, v in zip(bars, t["min"], t["max"], t["mean"]):
            y = bar.get_y() + bar.get_height() / 2
            ax.plot([lo * 100, hi * 100], [y, y], color="black", linewidth=0.6, zorder=4, solid_capstyle="butt")
            ax.text(hi * 100 + off, y, f"{v * 100:.1f}", va="center", ha="left", fontsize=6.0)
        ax.set_title(title, loc="left", fontweight="normal", fontsize=7.5, pad=6)
        ax.text(-0.14, 1.05, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xlabel("Renormalized TFT encoder weight after removing relative time (%)", fontsize=7)
        ax.set_ylabel("")
        ax.set_xlim(0, top * 1.08)
        ax.tick_params(axis="x", direction="out", length=2.5, width=0.5, labelsize=6.3)
        ax.tick_params(axis="y", length=0, labelsize=6.3)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35, zorder=0)
        ax.set_axisbelow(True)
        sizes = t.groupby("Category")["mean"].sum().reindex(order).to_numpy(dtype=float)
        ins = inset_axes(ax, width="30%", height="58%", loc="lower right", borderpad=1.1)
        wedges, _ = ins.pie(sizes, colors=[FS.GROUP_COLORS[c] for c in order], startangle=90, counterclock=False,
                            wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 0.8})
        for w, s in zip(wedges, sizes):
            ang = np.deg2rad((w.theta1 + w.theta2) / 2)
            ins.text(1.13 * np.cos(ang), 1.13 * np.sin(ang), f"{s / sizes.sum() * 100:.0f}%",
                     ha="center", va="center", fontsize=5.8)
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(False)
    axes[0].legend(handles=[Patch(facecolor=FS.GROUP_COLORS[c], edgecolor="none", label=c) for c in order],
                   loc="center left", bbox_to_anchor=(0.96, 0.52), frameon=False, ncol=1, borderaxespad=0.0,
                   handlelength=1.2, fontsize=6.3)
    save(fig, "Fig_S5")


PARTS = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}

if __name__ == "__main__":
    FS.use()
    for p in (sys.argv[1:] or list(PARTS)):
        PARTS[p]()
