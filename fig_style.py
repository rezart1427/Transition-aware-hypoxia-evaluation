"""Figure style (Nature-family style) shared by all figure scripts.

Rules of the style
  - sans-serif font (Arial, Helvetica, DejaVu Sans), 7 pt, tick labels 6.3 pt
  - all text black (titles, axis labels, tick labels, legends, annotations)
  - black axes 0.5 pt, ticks 0.5 pt wide and 2.5 pt long, no top and right spine
  - panel letters lowercase, bold, 8 pt, above the upper left corner
  - titles in normal weight
  - legends without frame
  - horizontal grid only where needed, color 0.88, 0.5 pt
  - fixed model, horizon and predictor-group colors
"""
import matplotlib as mpl

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3,
    "legend.title_fontsize": 6.5,
    "legend.frameon": False,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "text.color": "black",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
}

# colors (models, horizons, predictor groups)
MODEL_COLORS = {
    "Persistence": "magenta",
    "Ridge AR": "slategray",
    "RF": "orangered",
    "XGBoost": "dodgerblue",
    "TST": "gold",
    "TFT": "yellowgreen",
    "Climatology": "black",
}
HORIZON_COLORS = {"168 h": "dodgerblue", "7 d": "limegreen", "14 d": "red", "28 d": "darkorange"}
GROUP_COLORS = {"Memory": "#7b1fa2", "Stratification": "#f4511e", "Hydrodynamics": "#1e88e5",
                "Atmosphere": "#43a047", "Time": "#f9a825"}
GRID = {"color": "0.88", "linewidth": 0.5}
WIDTH_FULL = 7.1                      # inches, full page width


def use():
    mpl.rcParams.update(RC)


def panel_label(ax, letter, x=-0.10, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, fontweight="bold", color="black")
