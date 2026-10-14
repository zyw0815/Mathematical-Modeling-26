import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

FIGW = 6.22
CJK = ["Hiragino Sans GB", "Songti SC", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]

INK      = "#1B2430"
SUBINK   = "#5A6675"
GRID     = "#E2E7EC"
PLAN     = "#2E6F8E"
PRICE    = "#C87D2A"
CHARGE   = "#4A8F6D"
DISCH    = "#7B5EA7"
EMERG    = "#C0453B"
PV       = "#9ED594"
LOAD     = "#55606E"
SOC      = "#1F5C6E"
ADJ      = "#3D8A99"
BAND     = "#D8E3EA"
SEQ      = [PLAN, CHARGE, PRICE, DISCH, EMERG, SUBINK]


def setup():
    rcParams.update({
        "font.sans-serif": CJK,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 6,
        "axes.edgecolor": SUBINK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": SUBINK,
        "ytick.color": SUBINK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2,
        "lines.linewidth": 1.3,
        "patch.linewidth": 0,
        "text.color": INK,
    })


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def hour_axis(ax, n=144, step=24, label=True):
    ticks = list(range(step - 1, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{(t+1)//6}:00" for t in ticks])
    ax.set_xlim(-1, n)
    if label:
        ax.set_xlabel("时刻")


def panel_title(ax, s):
    ax.set_title(s, loc="left", pad=6)
