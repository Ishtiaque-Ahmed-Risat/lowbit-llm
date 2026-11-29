"""
Shared figure style for plot.py and ptq_eval.py: soft gray card, Office-theme colors, Lato font if installed.
Importing this module applies the style.
"""

import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

NAVY = "#0E2841"
COLORS = {"fp": "#156082", "w8a8": "#4EA72E", "w1a8": "#E97132", "ptq": "#8A9AAB"}

for font_file in glob.glob("/usr/share/fonts/truetype/lato/Lato-*.ttf"):
    font_manager.fontManager.addfont(font_file)
plt.rcParams.update({
    "font.family": "Lato", "figure.facecolor": "white", "axes.facecolor": "#F2F2F2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.grid": True, "grid.color": "white", "grid.linewidth": 1.5, "axes.axisbelow": True,
    "text.color": NAVY, "axes.labelcolor": NAVY, "axes.titlecolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "legend.frameon": False, "lines.linewidth": 2.2,
})


def readable_log_y(ax):
    """Log-scale y axis with plain-number tick labels at 1, 2, 5 x 10^k."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
