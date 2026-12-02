"""Paper Fig. 2: reliability diagram of the combined estimator on the validation set (cross-validated),
for all moments and split into clear view and keypoint missing/hidden in the current frame or the past second."""
import os
import numpy as np
import matplotlib.pyplot as plt
from common import COL_W, H3, save

R = os.path.join(H3, "logs", "reliability")
F = np.load(os.path.join(R, "features_dev.npz"), allow_pickle=True)
S = np.load(os.path.join(R, "scores_val.npz"), allow_pickle=True)
L_MAX = 32.0
score = {(s, int(a)): r for s, a, r in zip(S["session"], S["anchor"], S["r_combined"])}
keep = (F["set"] == "val") & np.isfinite(F["L_future"])
r, z, hidden = [], [], []
for s, a, L, mn, mh in zip(F["session"][keep], F["anchor"][keep], F["L_future"][keep],
                           F["miss_now"][keep], F["miss_hist"][keep]):
    k = (s, int(a))
    if k in score:
        r.append(score[k]); z.append(L <= L_MAX); hidden.append((mn > 0) or (mh > 0))
r, z, hidden = map(np.array, (r, z, hidden))
print("moments", len(r), "reliable share", z.mean().round(3), "hidden share", hidden.mean().round(3))


def curve(rr, zz, bins=np.linspace(0, 1, 11), min_n=25):
    x, y = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (rr >= lo) & (rr < hi if hi < 1 else rr <= hi)
        if m.sum() >= min_n:
            x.append(rr[m].mean()); y.append(zz[m].mean())
    return x, y


fig, ax = plt.subplots(figsize=(COL_W * 0.78, 2.2))
ax.plot([0, 1], [0, 1], ":", color="#777777", lw=0.8, label="perfect calibration")
for m, lab, col, mk in ((np.ones_like(z, bool), "all moments", "#1f77b4", "o"),
                        (~hidden, "clear view", "#2ca02c", "s"),
                        (hidden, "keypoint missing / hidden", "#ff7f0e", "^")):
    x, y = curve(r[m], z[m])
    ax.plot(x, y, marker=mk, ms=3.5, lw=1.0, color=col, label=f"{lab} (n = {m.sum()})")
ax.set_xlabel(r"predicted reliability $r_t$"); ax.set_ylabel("observed share with error ≤ $l_{max}$")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.grid(color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=5.8, frameon=True, framealpha=0.9, edgecolor="#cccccc")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "Fig2_reliability_diagram.png")
