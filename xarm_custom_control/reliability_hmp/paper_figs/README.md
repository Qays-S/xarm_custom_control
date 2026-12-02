# Paper figures

Scripts that draw the figures in the ARSO 2027 paper from the study data in `../h3`.

| Script | Output | Paper figure | Data used |
|---|---|---|---|
| `fig2_reliability_diagram.py` | `Fig2_reliability_diagram.png` | Fig. 2, reliability diagram | `h3/logs/reliability/features_dev.npz`, `scores_val.npz` |
| `fig3_tradeoff.py` | `Fig3_tradeoff.png` | Fig. 3, close approaches vs. productivity | `h3/logs/live_results_corrected/per_session.csv` |

Fig. 1 (the framework overview) was made by hand and is not generated here.

Each image is 2040 px wide and tagged 600 dpi, which is one 3.4 in IEEE column. Captions are not part of the
images; they are typed in the paper.

Run from this folder:

```
python3 fig2_reliability_diagram.py
python3 fig3_tradeoff.py
```

Needs `numpy`, `matplotlib` and `Pillow`. To read the data from another folder, set `H3_DIR`.
