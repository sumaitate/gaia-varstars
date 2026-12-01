import matplotlib as mpl
import seaborn as sns

from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_rgb


BACKGROUND = "#050919"
TEXT = "#F4F4F8"
MUTED = "#B1BDD8"
GRID = "#25314D"

BLUE = "#638BFF"
GOLD = "#FFE16B"
CYAN = "#65E5DF"
VIOLET = "#C3A0FF"


CLASS_COLORS = {
    "RR Lyrae": BLUE,
    "Cepheid": GOLD,
    "Eclipsing Binary": CYAN,
    "Long-Period Variable": VIOLET,
}

MODEL_COLORS = {
    "Dummy": MUTED,
    "LR": CYAN,
    "RF": BLUE,
    "HGB": GOLD,
}

SURVEY_COLORS = {
    "Gaia": BLUE,
    "ZTF": GOLD,
}

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "night_blue",
    [
        "#0D1635",
        "#203C91",
        "#4268DF",
        "#91B6FF",
        "#EAF1FF",
    ],
    N=256,
)

DIVERGING = LinearSegmentedColormap.from_list(
    "night_correlation",
    [
        "#FFE16B",
        "#8C7130",
        "#10182E",
        "#365BD4",
        "#A6C8FF",
    ],
    N=256,
)


def apply_style(theme="dark"):
    if theme != "dark":
        raise ValueError("Use apply_style('dark').")

    mpl.rcdefaults()

    palette = list(CLASS_COLORS.values())

    sns.set_theme(
        context="notebook",
        style="darkgrid",
        palette=palette,
    )

    mpl.rcParams.update({
        # Background
        "figure.facecolor": BACKGROUND,
        "figure.edgecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "savefig.facecolor": BACKGROUND,
        "savefig.edgecolor": BACKGROUND,
        "savefig.transparent": False,

        # Typography
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Inter",
            "Arial",
            "DejaVu Sans",
        ],
        "font.size": 13,
        "font.weight": "normal",
        "text.color": TEXT,
        "mathtext.fontset": "dejavusans",

        # Figure and plot titles
        "figure.titlesize": 22,
        "figure.titleweight": "bold",
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlepad": 16,

        # Axis labels
        "axes.labelsize": 14,
        "axes.labelweight": "medium",
        "axes.labelcolor": TEXT,
        "axes.labelpad": 12,

        # Axes and borders
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.unicode_minus": True,
        "axes.formatter.use_mathtext": True,
        "axes.prop_cycle": cycler(color=palette),

        # Tick labels
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,

        # Gridlines
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.65,

        # Lines and scatter points
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "lines.markeredgewidth": 0,
        "scatter.edgecolors": "none",

        # Bars and filled shapes
        "patch.facecolor": BLUE,
        "patch.edgecolor": BACKGROUND,
        "patch.linewidth": 0.7,

        # Boxplots
        "boxplot.patchartist": True,
        "boxplot.boxprops.color": MUTED,
        "boxplot.boxprops.linewidth": 1.2,
        "boxplot.whiskerprops.color": MUTED,
        "boxplot.whiskerprops.linewidth": 1.2,
        "boxplot.capprops.color": MUTED,
        "boxplot.capprops.linewidth": 1.2,
        "boxplot.medianprops.color": TEXT,
        "boxplot.medianprops.linewidth": 2,
        "boxplot.flierprops.markeredgecolor": MUTED,
        "boxplot.flierprops.markersize": 4,

        # Histograms
        "hist.bins": 10,

        # Legends
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
        "legend.facecolor": BACKGROUND,
        "legend.edgecolor": GRID,
        "legend.labelcolor": TEXT,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "legend.borderpad": 0.8,
        "legend.labelspacing": 0.6,

        # Figure quality
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })

    return {
        "background": BACKGROUND,
        "text": TEXT,
        "muted": MUTED,
        "grid": GRID,
        "blue": BLUE,
        "gold": GOLD,
        "teal": CYAN,
        "cyan": CYAN,
        "violet": VIOLET,
        "class_colors": CLASS_COLORS,
        "model_colors": MODEL_COLORS,
        "survey_colors": SURVEY_COLORS,
        "sequential": SEQUENTIAL,
        "diverging": DIVERGING,
    }


def contrast_text(background):
    rgb = to_rgb(background)

    linear = [
        value / 12.92
        if value <= 0.04045
        else ((value + 0.055) / 1.055) ** 2.4
        for value in rgb
    ]

    luminance = (
        0.2126 * linear[0]
        + 0.7152 * linear[1]
        + 0.0722 * linear[2]
    )

    return "#FFFFFF" if luminance < 0.179 else BACKGROUND