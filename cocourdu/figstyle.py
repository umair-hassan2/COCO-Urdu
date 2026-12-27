"""One look for every paper figure: fonts, colors, sizes. Charts use Matplotlib; figures with Urdu text use Typst,
because Matplotlib 3.11 misplaces some Nastaliq letters."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from cocourdu import RESULTS, ROOT

FONTS = ROOT / "assets" / "fonts"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # tell apart with color blindness and on white
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FULL, COLUMN = 6.3, 3.03  # inches: ACL text width and column width

for f in FONTS.glob("FiraSans-*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Fira Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": 500, "axes.titlelocation": "left",
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,  # 42 = real embedded TrueType fonts, not Type 3
})


def save(fig, name: str, out: Path = RESULTS / "figures"):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", out / name)
