"""Figure 5. Relative economic value. Run python fig_5_value.py.

Reads the probability curves written by analyses.py (costloss), without
recomputing any forecasts. The --stdout option writes the picture to standard
output (base64) instead of a file.
"""
import argparse
import base64
import hashlib
from io import BytesIO
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
import fig_style as FS

YEARS = [(2024, "main"), (2025, "fwd2025")]
HORIZONS = [("daily", 7), ("daily", 14), ("daily", 28), ("hourly", 168)]
SERIES = [("Climatology", "climatology:ref"), ("Ridge AR", "ridge:memory"),
          ("RF", "rf:all"), ("XGBoost", "xgb:all"), ("TST", "tst:all"), ("TFT", "tft:all")]
RATIOS = [0.1, 0.2, 0.3, 0.5]
LIMITS = (-0.75, 1)
CAPTION = (
    "Fig. 5. Relative economic value of probability forecasts of bottom DO below 3 mg L⁻¹ "
    "during July to September in 2024 (a to d) and 2025 (e to h). Probabilities for all "
    "forecasts, including TFT and the day-of-year climatology, are derived from the "
    "full validation year's residuals. The horizontal dotted line marks the value of "
    "the less costly of always and never taking protective action. A value of one "
    "corresponds to a perfect forecast. The black dashed curve represents the "
    "day-of-year climatology. Circles mark the four cost-loss ratios used for the "
    "comparisons in Supplementary Tables S47 and S48. Values below −0.75 fall outside "
    "the displayed range. All four comparison ratios are shown in full."
)


def curves(path):
    d = pd.read_csv(path)
    data = d.loc[(d.form == "probability") & (d.threshold == 3.0) &
                 d.key.isin([k for _, k in SERIES])].copy()
    expected = np.arange(1, 50)/50
    for _, fold in YEARS:
        for res, lead in HORIZONS:
            for name, key in SERIES:
                row = data.loc[(data.fold == fold) & (data.resolution == res) &
                               (data.lead == lead) & (data.key == key)].sort_values("alpha")
                if len(row) != 49 or not np.allclose(row.alpha, expected):
                    raise ValueError(f"Check cost-loss ratios for {fold}, {name}, {lead}")
                if not np.isfinite(row.V).all() or row.V.max() > 1.000001:
                    raise ValueError(f"Invalid value for {fold}, {name}, {lead}")
                if row.loc[row.alpha.isin(RATIOS), "V"].min() < LIMITS[0]:
                    raise ValueError("A comparison point would be outside the axes")
    return data


def render(data):
    FS.use()
    fig, axes = plt.subplots(2, 4, figsize=(FS.WIDTH_FULL, 4.12), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.078, right=0.985, bottom=0.111, top=0.835,
                        wspace=0.137, hspace=0.37)
    for i, (year, fold) in enumerate(YEARS):
        for j, (res, lead) in enumerate(HORIZONS):
            ax = axes[i, j]
            panel = data[(data.fold == fold) & (data.lead == lead) & (data.resolution == res)]
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, **FS.GRID)
            ax.axhline(0, lw=0.7, ls=":", color="0.32", zorder=1.8)
            for name, key in SERIES:
                tab = panel[panel.key == key].sort_values("alpha")
                ref = name == "Climatology"
                ax.plot(tab.alpha, tab.V, color=FS.MODEL_COLORS[name], lw=0.98,
                        linestyle=(0, (3.1, 2)) if ref else "-", label=name,
                        zorder=4 if ref else 3, marker="o", ms=2.45, mew=0,
                        markevery=np.flatnonzero(tab.alpha.isin(RATIOS)).tolist())
            ax.set_xlim(0, 1)
            ax.set_ylim(*LIMITS)
            ax.set_xticks([0, .2, .4, .6, .8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
            ax.set_yticks([-.5, 0, .5, 1], ["−0.5", "0", "0.5", "1"])
            ax.tick_params(pad=2)
            if j == 0:
                ax.set_ylabel("Relative economic value", labelpad=3)
            if i == 1:
                ax.set_xlabel("Cost-loss ratio", labelpad=3)
            unit = "d" if res == "daily" else "h"
            ax.set_title(f"{lead} {unit}, {year}", pad=5, fontweight="normal")
            FS.panel_label(ax, "abcdefgh"[4*i+j], x=-0.045, y=1.045)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .992),
               frameon=False, ncol=6, handlelength=2.4, columnspacing=1.75, handletextpad=.55)
    out = BytesIO()
    with mpl.rc_context({"savefig.bbox": None}):
        fig.savefig(out, format="png", dpi=600, facecolor="white", metadata={"Description": CAPTION})
    plt.close(fig)
    return out.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=C.RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR / "figures")
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    table = curves(args.results / "analyses" / "costloss_curves.csv")
    picture = render(table)
    if args.stdout:
        print(base64.b64encode(picture).decode("ascii"))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "Fig_5_economic_value.png").write_bytes(picture)
    print(len(table), "points across", len(SERIES)*8, "curves.",
          "PNG SHA256", hashlib.sha256(picture).hexdigest(), file=sys.stderr)


if __name__ == "__main__":
    main()
