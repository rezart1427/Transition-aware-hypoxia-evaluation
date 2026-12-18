"""Figure 4. Pooled state maps. Run python fig_4_state_space.py.

The year-specific null tests are not recomputed here.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

import config as C
import fig_style as FS
from src import data as D, scoring as SC

YEARS = {2024: "main", 2025: "fwd2025"}
PRODUCTS = [("daily", 28, "XGBoost", 1.0), ("hourly", 168, "TFT", 0.5)]
MODELS = {"RF": "rf:all", "XGBoost": "xgb:all", "TST": "tst:all", "TFT": "tft:all"}
REF = "climatology:ref"
THR = C.TRANSITION_THRESHOLD
MIN_BIN = 5
XLIM, YLIM = (0, 14), (-5, 5)
CMAP = LinearSegmentedColormap.from_list("blue_skill", [
    "lightblue", "lightskyblue", "deepskyblue", "dodgerblue", "darkcyan",
    "lightseagreen", "seagreen", "yellowgreen", "darkkhaki", "gold"], N=256)


def pooled_data(res, lead, name):
    """Pool target dates, retaining each year's own training-based reference."""
    key = MODELS[name]
    truth = D.load(res)
    parts, scores = [], []
    for year, fold in YEARS.items():
        folder = C.PRED_DIR / res / fold
        inputs = []
        for k in (key, REF):
            model, variant = k.split(":")
            tag = "H" if model == "tft" else "lead"
            for seed in (C.SEEDS if model == "tft" else [0]):
                path = folder / f"{model}__{variant}__seed{seed}__{tag}{lead}.csv.gz"
                df = pd.read_csv(path, parse_dates=["issue_time", "target_time"])
                rows = df[(df.split == "test") & (df.lead == lead)]
                if rows.empty or rows.target_time.duplicated().any():
                    raise ValueError(f"Missing or duplicate targets in {path}")
                inputs.append(rows)
        pred = SC.attach_truth(pd.concat(inputs, ignore_index=True), truth)
        w = SC.common_set(SC.add_seed_ensembles(pred), [key, REF], "test")
        w = w.sort_values("target_time").reset_index(drop=True)
        n = pd.Timestamp(year, 12, 31).dayofyear * (24 if res == "hourly" else 1)
        if len(w) != n or not (w.target_time.dt.year == year).all():
            raise ValueError(f"Incomplete test year {year}, {res}")
        scores_year = pd.read_csv(C.RESULTS_DIR / res / fold / "continuous.csv")
        sel = scores_year[(scores_year.period == "Full") & (scores_year.lead == lead)]
        annual = sel.set_index("key").loc[list(MODELS.values()) + [REF]]
        if not (annual.n == n).all():
            raise ValueError(f"Unequal scoring samples in {year}, {res}")
        for k in (key, REF):
            rmse = np.sqrt(np.mean((w[k] - w.y_obs)**2))
            if not np.isclose(rmse, annual.at[k, "RMSE"], atol=1e-6):
                raise ValueError(f"RMSE mismatch for {k}, {year}, {res}")
        scores.append(annual.RMSE**2 * n)
        parts.append(w)
    w = pd.concat(parts, ignore_index=True)
    rmse = np.sqrt(sum(scores) / len(w))
    if rmse.loc[list(MODELS.values())].idxmin() != key:
        raise ValueError(f"Check the model selected for {res}. Pooled RMSEs {rmse}")
    return w, rmse


def panel(ax, w, key, name, width, label, lead):
    x = w.do_issue.to_numpy()
    dy = w.y_obs.to_numpy() - x
    wrong = (w[key].to_numpy() < THR) != (w.y_obs.to_numpy() < THR)
    xe = np.arange(XLIM[0], XLIM[1] + width / 2, width)
    ye = np.arange(YLIM[0], YLIM[1] + width / 2, width)
    count = np.histogram2d(x, dy, bins=(xe, ye))[0]
    errors = np.histogram2d(x, dy, bins=(xe, ye), weights=wrong.astype(float))[0]
    if count.sum() != len(w) or errors.sum() != wrong.sum():
        raise ValueError("Axis limits exclude data")
    visible = count >= MIN_BIN
    acc = np.where(visible, 1 - errors / np.maximum(count, 1), np.nan)
    mesh = ax.pcolormesh(xe, ye, acc.T, cmap=CMAP, vmin=0, vmax=1,
                         shading="flat", antialiased=False)
    ax.set(xlim=XLIM, ylim=YLIM, xticks=np.arange(0, 15, 2), yticks=np.arange(-4, 5, 2))
    ax.axhline(0, color="0.45", linewidth=0.6, linestyle=":", zorder=1.5)
    ax.axvline(THR, color="crimson", lw=0.8, ls="--")
    ax.plot(XLIM, THR - np.array(XLIM), color="black", lw=0.8, ls="--")
    for i, j in zip(*np.where(visible)):
        cx, cy = xe[i] + width/2, ye[j] + width/2
        n = int(count[i, j])
        size = 5.8 if lead == 28 else (3.65 if n >= 100 else 4.45)
        # Break the threshold line at a number rather than crossing the digits.
        box = None
        if abs(cx + cy - THR) < 1e-8:
            box = dict(facecolor=CMAP(acc[i, j]), edgecolor="none", pad=0.24)
        ax.text(cx, cy, str(n), ha="center", va="center", fontsize=size,
                bbox=box, zorder=4)
    if lead == 28:
        for a, b, label_text in [(1.52, 4.52, "Reoxygenation"), (6.65, 4.52, "Oxygenated"),
                                 (1.52, -3.48, "Persistent\nhypoxia"), (4.28, -3.48, "Onset")]:
            ax.text(a, b, label_text, ha="center", va="center", fontsize=5.6)
    unit = "d" if lead == 28 else "h"
    ax.set_title(f"{name}, {lead} {unit}", fontweight="normal", pad=5)
    FS.panel_label(ax, label, x=-0.065, y=1.028)
    ax.tick_params(pad=2)
    print(label, name, lead, "targets", len(w), "errors", int(wrong.sum()),
          "shown", int(count[visible].sum()), "errors shown", int(errors[visible].sum()))
    return mesh, int(count[visible].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR / "figures")
    args = ap.parse_args()
    FS.use()
    fig, axes = plt.subplots(2, 2, figsize=(FS.WIDTH_FULL, 5.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.071, right=0.906, bottom=0.083, top=0.95,
                        wspace=0.082, hspace=0.185)
    shown = []
    for r, (res, lead, name, width) in enumerate(PRODUCTS):
        w, rmse = pooled_data(res, lead, name)
        print(res, "pooled RMSE", rmse.round(5).to_dict())
        for col, (key, title) in enumerate([(MODELS[name], name), (REF, "Climatology")]):
            ax = axes[r, col]
            mesh, n = panel(ax, w, key, title, width, "abcd"[2*r+col], lead)
            if col == 0:
                shown.append(n)
                ax.set_ylabel("Observed ΔDO, target − issue (mg L⁻¹)", labelpad=3)
            if r == 1:
                ax.set_xlabel("Observed DO at forecast issue time (mg L⁻¹)", labelpad=3)
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.927, 0.201, 0.014, 0.615]))
    cb.set_ticks([0, 0.5, 1.0], labels=["0", "0.5", "1.0"])
    cb.set_label("Target-state accuracy", labelpad=3)
    cb.ax.tick_params(pad=2)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    caption = (
        "Fig. 4. Oxygen state classification in 2024 and 2025. "
        "The maps compare XGBoost with the day-of-year climatology at 28 d (a, b) "
        "and TFT with the climatology at 168 h (c, d). The models shown have the "
        "lowest pooled RMSE among the four trained models at each horizon. "
        "The red vertical line marks issue-time DO of 3 mg L⁻¹ and the black diagonal "
        "marks target-time DO of 3 mg L⁻¹. The gray dotted line marks zero change in DO. "
        "Colour indicates the fraction of correctly "
        "classified target states. Numbers give the pooled forecast count in each bin. "
        "Bin widths on both axes are 1 mg L⁻¹ for daily forecasts and 0.5 mg L⁻¹ for "
        "hourly forecasts. Bins with fewer than five forecasts are blank. "
        f"The coloured bins contain {shown[0]:,} daily and {shown[1]:,} hourly forecasts. "
        "Supplementary Tables S44 and S45 give the null comparisons for each year."
    )
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "Fig_4_state_space.png"
    with matplotlib.rc_context({"savefig.bbox": None}):
        fig.savefig(path, dpi=600, facecolor="white", metadata={"Description": caption})
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
