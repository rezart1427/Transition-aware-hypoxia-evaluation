"""Figure 3. Event detection and state transitions at the two longest horizons.

Run python fig_3_events_transitions.py. Reads the stored scores of both test
folds (events.csv and transitions.csv, nothing is recomputed) and writes
results/figures/Fig_3_events_transitions.png (600 dpi) and .pdf. Four panels
(28 d and 168 h, 2024 and 2025), each with the balanced accuracy at three
thresholds for July to September and the recall and precision of onset and
reoxygenation for the full year. Style of fig_style.py.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

import config as C
import fig_style as FS

FOLDS = {2024: "main", 2025: "fwd2025"}
PANELS = [("daily", 28, 2024), ("daily", 28, 2025), ("hourly", 168, 2024), ("hourly", 168, 2025)]
MODELS = {"RF": "rf:all", "XGBoost": "xgb:all", "TST": "tst:all", "TFT": "tft:all",
          "Ridge AR": "ridge:memory", "Climatology": "climatology:ref", "Persistence": "persistence:ref"}
BLOCKS = [("Balanced accuracy", "July to September", ["DO < 4", "DO < 3", "DO < 2"]),
          ("Onset", "Full year", ["Recall", "Precision"]),
          ("Reoxygenation", "Full year", ["Recall", "Precision"])]
ONSET_CASES = {("daily", 2024): 28, ("daily", 2025): 28, ("hourly", 2024): 309, ("hourly", 2025): 291}
# lighter part of YlGnBu, so that the black numbers stay readable in every cell
TONES = np.array([[255, 255, 217], [237, 248, 177], [199, 233, 180], [127, 205, 187],
                  [65, 182, 196], [29, 145, 192]]) / 255
CMAP = LinearSegmentedColormap.from_list("light_ylgnbu", TONES)
CMAP.set_bad("white")
NORM = Normalize(0, 1)


def scores(root, res, lead, year):
    """7 forecasts by 7 scores: balanced accuracy at 4, 3, 2 mg/L (JAS), then recall and
    precision of onset and of reoxygenation (full year). Precision is nan when the forecast
    never issues the transition."""
    folder = root / res / FOLDS[year]
    ev = pd.read_csv(folder / "events.csv")
    ev = ev[(ev.period == "JAS") & (ev.lead == lead)].set_index(["key", "threshold"])
    tr = pd.read_csv(folder / "transitions.csv")
    tr = tr[tr.lead == lead].set_index(["key", "problem"])
    out = []
    for key in MODELS.values():
        row = []
        for th in (4, 3, 2):
            z = ev.loc[(key, th)]
            if z.n != (92 if res == "daily" else 2208):
                raise ValueError(f"JAS sample size of {key} at {lead}, {year}")
            if not np.isclose(z.balanced_acc, (z.TP / (z.TP + z.FN) + z.TN / (z.TN + z.FP)) / 2):
                raise ValueError(f"balanced accuracy of {key} at {lead}, {year}")
            row.append(z.balanced_acc)
        for kind in ("onset | oxygenated issue", "reoxygenation | hypoxic issue"):
            z = tr.loc[(key, kind)]
            if z.TP + z.FN != ONSET_CASES[(res, year)]:
                raise ValueError(f"number of {kind} cases of {key} at {lead}, {year}")
            if not np.isclose(z.POD_recall, z.TP / (z.TP + z.FN)):
                raise ValueError(f"recall of {key} at {lead}, {year}")
            if z.TP + z.FP:
                if not np.isclose(z.precision, z.TP / (z.TP + z.FP)):
                    raise ValueError(f"precision of {key} at {lead}, {year}")
            elif not np.isnan(z.precision):
                raise ValueError(f"precision of {key} at {lead}, {year} should be undefined")
            row.extend([z.POD_recall, z.precision])
        out.append(row)
    return np.array(out, dtype=float)


def block(fig, ax, values, head, sub, cols, names):
    n, m = values.shape
    mesh = ax.pcolormesh(np.arange(m + 1), np.arange(n + 1), np.ma.masked_invalid(values),
                         cmap=CMAP, norm=NORM, edgecolors="white", linewidth=1.0)
    ax.set_xlim(0, m)
    ax.set_ylim(n, 0)
    for i, j in np.ndindex(n, m):
        v = values[i, j]
        ax.text(j + 0.5, i + 0.5, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                fontsize=6.3, color="black")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(m) + 0.5, cols)
    ax.tick_params(axis="x", length=0, pad=2)
    if names:
        ax.set_yticks(np.arange(n) + 0.5, names)
        ax.tick_params(axis="y", pad=2)
    else:
        ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    def up(points):
        return ax.transAxes + ScaledTranslation(0, points / 72, fig.dpi_scale_trans)
    ax.plot([0.02, 0.98], [1, 1], transform=up(12.5), color="black", linewidth=0.5, clip_on=False)
    ax.text(0.5, 1, sub, transform=up(15), ha="center", va="bottom", fontsize=6.3, color="black")
    ax.text(0.5, 1, head, transform=up(23.5), ha="center", va="bottom", fontsize=7, color="black")
    return mesh


def draw(root):
    FS.use()
    height = 4.85
    fig = plt.figure(figsize=(FS.WIDTH_FULL, height))
    outer = fig.add_gridspec(2, 2, left=0.092, right=0.995, top=0.855, bottom=0.115,
                             wspace=0.055, hspace=0.50)
    mesh = None
    for k, (res, lead, year) in enumerate(PANELS):
        values = scores(root, res, lead, year)
        inner = outer[k // 2, k % 2].subgridspec(1, 3, width_ratios=[3, 2, 2], wspace=0.07)
        axs = [fig.add_subplot(inner[0, b]) for b in range(3)]
        first = 0
        for b, (ax, (head, sub, cols)) in enumerate(zip(axs, BLOCKS)):
            mesh = block(fig, ax, values[:, first:first + len(cols)], head, sub, cols,
                         list(MODELS) if (b == 0 and k % 2 == 0) else None)
            first += len(cols)
        x0, x1 = axs[0].get_position().x0, axs[-1].get_position().x1
        y = axs[0].get_position().y1 + 37.5 / 72 / height
        unit = "d" if res == "daily" else "h"
        fig.text((x0 + x1) / 2, y, f"{lead} {unit}, {year}", ha="center", va="bottom", fontsize=7.5,
                 color="black")
        fig.text(0.012 if k % 2 == 0 else x0 - 0.022, y, "abcd"[k], ha="left", va="bottom", fontsize=8,
                 fontweight="bold", color="black")
    cax = fig.add_axes([0.30, 0.048, 0.48, 0.022])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1], labels=["0", "0.2", "0.4", "0.6", "0.8", "1"])
    cb.ax.tick_params(length=2.5, width=0.5, pad=2)
    cb.outline.set_visible(False)
    fig.text(0.288, 0.059, "Score", ha="right", va="center", fontsize=7, color="black")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=C.RESULTS_DIR)
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR / "figures")
    args = ap.parse_args()
    fig = draw(args.results)
    args.out.mkdir(exist_ok=True, parents=True)
    # keep the full 7.1 inch canvas, independent of the font metrics of the machine
    with matplotlib.rc_context({"savefig.bbox": None}):
        fig.savefig(args.out / "Fig_3_events_transitions.png", dpi=600, facecolor="white")
        fig.savefig(args.out / "Fig_3_events_transitions.pdf", facecolor="white")
    plt.close(fig)
    print("wrote", args.out / "Fig_3_events_transitions.png")


if __name__ == "__main__":
    main()
