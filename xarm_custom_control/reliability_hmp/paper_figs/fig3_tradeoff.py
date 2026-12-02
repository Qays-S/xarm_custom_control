"""Paper Fig. 3: live results on the real arm. Close approaches (near-misses) per minute against
pick-and-place cycles per minute for each planner: P01 session A (circle), session B (square), A+B pooled
(large filled marker), and the unseen participants P02 (triangle) and P03 (diamond), who ran GRU and v2."""
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import COL_W, COLOUR, H3, LABEL, PLANNERS, save

rows = list(csv.DictReader(open(os.path.join(H3, "logs", "live_results_corrected", "per_session.csv"))))
by = {(r["method"], r["participant"]): r for r in rows}

fig, ax = plt.subplots(figsize=(COL_W, 2.75))
OFF = {"reactive": (-6, -6), "cv": (6, -3), "gru": (6, 3), "mgru": (-5, -7), "sts": (2, 9), "uncert": (6, 2),
       "gate": (-2, -9), "full": (6, -3), "full_nofb": (-6, 4), "full2": (6, -6)}
for key, _, col in PLANNERS:
    p1, p2 = by[(key, "P01")], by[(key, "P01-B")]
    xs = [float(p1["cycles_per_min"]), float(p2["cycles_per_min"])]
    ys = [float(p1["near_misses_per_min"]), float(p2["near_misses_per_min"])]
    m1, m2 = float(p1["minutes"]), float(p2["minutes"])
    # pooled = total near-misses / total minutes; cycles the same way
    px = (xs[0] * m1 + xs[1] * m2) / (m1 + m2); py = (ys[0] * m1 + ys[1] * m2) / (m1 + m2)
    ax.plot(xs, ys, color=col, lw=0.7, alpha=0.6, zorder=1)
    ax.plot(xs[0], ys[0], "o", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=3)
    ax.plot(xs[1], ys[1], "s", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=3)
    ax.plot(px, py, "o", ms=6.5, color=col, mec="#333333", mew=0.5, zorder=4)
    for who, mk in (("P02", "^"), ("P03", "D")):          # the two new participants ran v2 and GRU only
        if (key, who) in by:
            r = by[(key, who)]
            ax.plot(float(r["cycles_per_min"]), float(r["near_misses_per_min"]), mk, ms=4.2 if mk == "^" else 3.4,
                    mfc=col, mec="#222222", mew=0.6, zorder=5)
    dx, dy = OFF[key]
    anchor = (xs[0], ys[0]) if key == "mgru" else (px, py)      # multimodal GRU: label beside its session B point
    ax.annotate(LABEL[key], anchor, (dx, dy), textcoords="offset points", fontsize=6.0, color=col,
                ha="left" if dx > 2 else ("right" if dx < -2 else ("left" if dx > 0 else "right")), va="center", zorder=2.5,
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.6))
ax.set_xlabel("pick-and-place cycles per minute (higher is better)")
ax.set_ylabel("near-misses per minute (lower is better)")
ax.set_xlim(2.4, 8.0); ax.set_ylim(0, 47)
ax.grid(color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
leg = [Line2D([], [], marker="o", ls="none", ms=3.6, mfc="white", mec="#555555", label="P01 session A"),
       Line2D([], [], marker="s", ls="none", ms=3.6, mfc="white", mec="#555555", label="P01 session B"),
       Line2D([], [], marker="o", ls="none", ms=6, color="#888888", mec="#333333", mew=0.5, label="P01 A+B"),
       Line2D([], [], marker="^", ls="none", ms=4.2, color="#888888", mec="#222222", mew=0.6, label="P02 (new)"),
       Line2D([], [], marker="D", ls="none", ms=3.4, color="#888888", mec="#222222", mew=0.6, label="P03 (new)")]
ax.legend(handles=leg, loc="upper left", ncol=2, frameon=True, framealpha=0.9, edgecolor="#cccccc", fontsize=6.0,
          handletextpad=0.3, columnspacing=0.8, borderpad=0.4)
save(fig, "Fig3_tradeoff.png")
