"""Shared style for the paper figures: Times-like font, one IEEE column wide, 600 dpi, one colour per planner."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
H3 = os.environ.get("H3_DIR", os.path.join(OUT, "..", "h3"))      # study data: reliability_hmp/h3
COL_W = 3.4          # IEEE column width, inches
DPI = 600

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": DPI,
})

# one colour per planner, used in every figure and matching the table order
PLANNERS = [  # key, label, colour
    ("reactive", "Reactive", "#8c564b"),
    ("cv", "Constant velocity", "#ff7f0e"),
    ("gru", "GRU", "#1f77b4"),
    ("mgru", "Multimodal GRU", "#17becf"),
    ("sts", "STS-GCN", "#e377c2"),
    ("uncert", "Uncertainty-only", "#bcbd22"),
    ("gate", "Binary gate", "#2ca02c"),
    ("full", "Reliability-guided", "#d62728"),
    ("full_nofb", "No fallback", "#f4a3a3"),
    ("full2", "Reliability-guided v2", "#9467bd"),
]
COLOUR = {k: c for k, _, c in PLANNERS}
LABEL = {k: l for k, l, _ in PLANNERS}


def save(fig, name, width_px=2040):
    """Save so the image is width_px wide (one 3.4 in column at 600 dpi) and tagged 600 dpi."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    w = Image.open(io.BytesIO(buf.getvalue())).width
    fig.savefig(os.path.join(OUT, name), dpi=DPI * width_px / w, bbox_inches="tight", pad_inches=0.02)
    im = Image.open(os.path.join(OUT, name)).convert("RGB")
    im.save(os.path.join(OUT, name), dpi=(DPI, DPI))
    plt.close(fig)
