"""Figure 2. Skill relative to the climatology. Run python fig_2_skill.py.

Uses saved continuous scores from both test folds and writes one 600 dpi
PNG to results/figures/Fig_2_skill.png. The caption is in its metadata.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import config as C
import fig_style as FS

YEARS = {2024: "main", 2025: "fwd2025"}
MODELS = {"RF": "rf:all", "XGBoost": "xgb:all", "TST": "tst:all",
          "TFT": "tft:all", "Ridge AR": "ridge:memory"}
HORIZONS = (("hourly", 168), ("daily", 7), ("daily", 14), ("daily", 28))
LEADS = {"daily": range(1, 29), "hourly": range(24, 169, 24)}
SCORE = "skill_climatology"
# Palette, limits, ticks and extensions of the skill heatmaps.
CMAP = LinearSegmentedColormap.from_list("green_white_blue", [
    (0, "forestgreen"), (0.15, "limegreen"), (0.32, "lightgreen"),
    (0.45, "palegreen"), (0.50, "white"), (0.55, "lightblue"),
    (0.68, "lightskyblue"), (0.85, "deepskyblue"), (1.0, "dodgerblue")])
NORM = TwoSlopeNorm(vmin=-0.85, vcenter=0, vmax=0.85)
CAPTION = """Fig. 2. Forecast skill relative to the day-of-year climatology.
RMSE skill is shown for daily forecasts at leads of 1 to 28 days (a to d) and hourly forecasts at 24 h intervals up to 168 h (e to h) for the full year and July to September (JAS) in 2024 and 2025. The dashed horizontal line indicates the skill of climatology. The TFT curves use the successive forecasts of the model trained for 28 days or 168 h. Open triangles show the separate TFT models trained for 7 and 14 days. The number of available target times varies with lead in 2025. Supplementary Table S22 compares the daily TFT forecasts on common dates.
The heatmaps show skill at the four principal horizons in July to September (i, j) and October to December (k, l). At each horizon the TFT forecast comes from the model trained for that horizon. The red line separates the hourly and daily products. Blue indicates lower RMSE than climatology and green indicates higher RMSE. Values below −0.85 share the darkest green. Asterisks mark differences in either direction for which the pointwise 95% block-bootstrap interval excludes zero. At 28 days each season contains only about three non-overlapping forecast windows. Seasonal intervals are given in Supplementary Tables S10 and S18 and the lead ranges in Supplementary Table S19.
"""


def plotted_data(root):
    """Select by lead and forecast key, never infer skill from rounded RMSEs."""
    rows = []
    for y, fold in YEARS.items():
        sources = {}
        for product in LEADS:
            df = pd.read_csv(root / product / fold / "continuous.csv")
            sources[product] = df.set_index(["period", "lead", "key"]).sort_index()
            if not sources[product].index.is_unique:
                raise ValueError(f"Duplicate scores in {product}/{fold}/continuous.csv")

        def add(panel, kind, season, product, lead, model, key):
            r = sources[product].loc[(season, lead, key)]
            v, low, high = (float(r[SCORE + suffix]) for suffix in ("", "_lo", "_hi"))
            if not np.isfinite([v, low, high]).all() or low > high or int(r.n) < 1:
                raise ValueError(f"Invalid score for {panel}, {product}, {lead}, {key}")
            rows.append([panel, kind, y, season, product, lead, model, key, int(r.n),
                         v, low, high, (low > 0 or high < 0)])

        j = list(YEARS).index(y)
        for i, (product, leads) in enumerate(LEADS.items()):
            for k, season in enumerate(("Full", "JAS")):
                panel = "abcdefgh"[4*i + 2*j + k]
                for name, key in MODELS.items():
                    for lead in leads:
                        # The terminal step is stored under tft:all, not tft-seq:all.
                        series = "tft-seq:all" if name == "TFT" and lead < max(leads) else key
                        add(panel, "curve", season, product, lead, name, series)
                if product == "daily":
                    for lead in (7, 14):
                        add(panel, "triangle", season, product, lead, "TFT", MODELS["TFT"])
        for k, season in enumerate(("JAS", "OND")):
            panel = "ijkl"[2*k+j]
            for name, key in MODELS.items():
                for product, lead in HORIZONS:
                    add(panel, "heatmap", season, product, lead, name, key)

    return pd.DataFrame(rows, columns=["panel", "kind", "year", "season", "product", "lead",
                                        "model", "key", "n", SCORE, "lo", "hi", "significant"]
                        ).sort_values("panel", kind="stable")


def lead_plot(ax, letter, rows, left, stroke):
    daily = rows.iloc[0]["product"] == "daily"
    title = "Full year" if rows.iloc[0].season == "Full" else "JAS"
    ticks = [1, 7, 14, 21, 28] if daily else list(LEADS["hourly"])
    pad = 0.5 if daily else 6
    ax.set_xlim(ticks[0] - pad, ticks[-1] + pad)
    ax.set_xticks(ticks)
    ax.set_ylim(*((-1.05, 0.77) if daily else (-0.24, 0.66)))
    ax.set_yticks([-1, -0.5, 0, 0.5] if daily else [-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, **dict(FS.GRID, linewidth=stroke))
    ax.axhline(0, color="black", lw=max(stroke, 0.7), ls="--")
    for name in MODELS:
        curve = rows[(rows.model == name) & (rows.kind == "curve")].sort_values("lead")
        ax.plot(curve.lead, curve[SCORE], color=FS.MODEL_COLORS[name], lw=1.05,
                marker=None if daily else "o", ms=2.5, mew=0)
    if daily:
        tri = rows[rows.kind == "triangle"]
        ax.plot(tri.lead, tri[SCORE], ls="none", marker="v", mfc="white",
                mec=FS.MODEL_COLORS["TFT"], mew=1, ms=4.2, zorder=6)
    if left:
        ax.set_ylabel("RMSE skill", labelpad=2)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(pad=2)
    ax.set_xlabel("Lead (days)" if daily else "Lead (hours)", labelpad=2)
    ax.set_title(f"{title} {rows.iloc[0].year}", pad=5)
    FS.panel_label(ax, letter, x=-0.065, y=1.045)


def seasonal_plot(ax, letter, rows, left, stroke):
    ids = [h for _, h in HORIZONS]
    x = rows.pivot(index="model", columns="lead", values=SCORE).loc[list(MODELS), ids]
    sig = rows.pivot(index="model", columns="lead", values="significant").loc[list(MODELS), ids]
    # White grid and red product separator.
    mesh = ax.pcolormesh(np.arange(5)-0.5, np.arange(6)-0.5, x.to_numpy(),
                         cmap=CMAP, norm=NORM, shading="flat", edgecolors="none")
    ax.set_ylim(4.5, -0.5)
    ax.set_xticks(range(4), ["168 h", "7 d", "14 d", "28 d"],
                  rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(5), list(MODELS) if left else [""]*5)
    ax.tick_params(pad=2)
    if left:
        ax.set_ylabel("Model")
    ax.set_xlabel("Forecast horizon", labelpad=1)
    ax.set_xticks(np.arange(0.5, 3.6, 1), minor=True)
    ax.set_yticks(np.arange(0.5, 4.5, 1), minor=True)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_axisbelow(False)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.axvline(0.5, color="red", linewidth=stroke, zorder=4)
    for i, j in np.ndindex(x.shape):
        value = x.iat[i, j]
        text = f"{value:.2f}".replace("-", "−")
        ax.text(j, i, text, color="black", fontsize=6.3, ha="center", va="center")
        if sig.iat[i, j]:
            # Center the numbers and leave room for the minus sign in wider labels.
            offset = 12.0 if value < 0 else 9.5
            ax.annotate("*", (j, i), xytext=(offset, 2.0), textcoords="offset points",
                        va="center", ha="center", fontsize=7.5, color="black")
    for spine in ax.spines.values():
        spine.set_visible(False)
    months = "July to September" if rows.iloc[0].season == "JAS" else "October to December"
    ax.set_title(f"{months} {rows.iloc[0].year}", pad=5, fontweight="normal")
    FS.panel_label(ax, letter, x=-0.05, y=1.045)
    return mesh


def draw(points):
    FS.use()
    stroke = FS.RC["axes.linewidth"]
    fig = plt.figure(figsize=(FS.WIDTH_FULL, 7.65))
    curves = fig.add_gridspec(2, 4, left=0.085, right=0.984, bottom=0.552, top=0.925,
                               wspace=0.16, hspace=0.58)
    for i, letter in enumerate("abcdefgh"):
        lead_plot(fig.add_subplot(curves[i//4, i%4]), letter,
                  points[points.panel == letter], i%4 == 0, stroke)
    handles = [Line2D([], [], color=FS.MODEL_COLORS[n], lw=1.3, label=n) for n in MODELS]
    handles += [Line2D([], [], color="black", lw=max(stroke, 0.7), ls="--", label="Climatology"),
                Line2D([], [], ls="none", marker="v", ms=4.2, mfc="white", mew=1,
                       mec=FS.MODEL_COLORS["TFT"], label="TFT at 7 and 14 days")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.996), ncol=7,
               columnspacing=1.5, handletextpad=0.55, handlelength=2.1, borderaxespad=0.0)
    maps = fig.add_gridspec(2, 2, left=0.101, right=0.897, bottom=0.063, top=0.460,
                            hspace=0.56, wspace=0.10)
    for i, letter in enumerate("ijkl"):
        image = seasonal_plot(fig.add_subplot(maps[i//2, i%2]), letter,
                              points[points.panel == letter], i%2 == 0, stroke)
    cb = fig.colorbar(image, cax=fig.add_axes([0.917, 0.105, 0.015, 0.313]), extend="both")
    cb.set_ticks([-0.8, 0, 0.8], labels=["−0.8", "0", "0.8"])
    cb.set_label("RMSE skill", labelpad=3)
    cb.ax.tick_params(length=2.5, width=stroke, pad=2)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=C.RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR / "figures")
    args = ap.parse_args()
    data = plotted_data(args.results)
    fig = draw(data)
    args.out.mkdir(exist_ok=True, parents=True)
    name = args.out / "Fig_2_skill.png"
    # Retain the full 7.1-inch canvas, independent of local font metrics.
    with matplotlib.rc_context({"savefig.bbox": None}):
        fig.savefig(name, dpi=600, facecolor="white", metadata={"Description": CAPTION})
    plt.close(fig)
    print(name, data.kind.value_counts().to_dict())


if __name__ == "__main__":
    main()
