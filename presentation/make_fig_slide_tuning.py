"""Draw figures/fig_slide_tuning.pdf for slide 5: the 26 tuning variants with short labels and a large font.

Same data and colors as the report's fig_tuning (from ../report/tables/tab_tuning_*.tex, written by the notebook),
redrawn so that the labels stay readable on a slide.

Usage: python make_fig_slide_tuning.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "report" / "tables"
OUT = HERE / "figures" / "fig_slide_tuning.pdf"
SHORT = {  # variant -> label on the slide (only where the variant alone is ambiguous or long)
    "per-utterance": "per-clip normalization", "none": "no normalization", "64 bands": "64 mel bands",
    "24 channels": "width 24", "32 channels": "width 32", "Kaiming normal": "Kaiming init",
    "Xavier uniform": "Xavier init", "SGD + Nesterov, lr 0.05": "SGD + Nesterov", "constant": "constant LR",
    "step": "step LR", "one-cycle": "one-cycle LR", "time shift ±10 frames": "time shift",
    "SpecAugment (8 bands, 20 frames)": "SpecAugment", "both": "shift + SpecAugment",
}
GREEN, RED, GRAY = "#55A868", "#C44E52", "#8C8C8C"


def read_table(path):
    rows, header = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if " & " not in line:
            continue
        cells = [c.strip() for c in line.rstrip().removesuffix("\\\\").split(" & ")]
        if header is None:
            header = cells
        else:
            rows.append(cells)
    df = pd.DataFrame(rows, columns=header)
    df["Δ vs base"] = df["Δ vs base"].astype(float)
    return df


groups = [read_table(TABLES / f"tab_tuning_{k}.tex").assign(group=k) for k in (1, 2, 3)]
rows = pd.concat(groups)
rows = rows[rows.series != "base"].iloc[::-1].reset_index(drop=True)
labels = rows.variant.map(lambda v: SHORT.get(v, v))
colors = rows.decision.map(lambda d: GREEN if d == "ADOPTED" else RED if d == "not confirmed" else GRAY)

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 13})
fig, ax = plt.subplots(figsize=(5.4, 6.4))
ax.barh(range(len(rows)), rows["Δ vs base"] * 100, color=colors, height=0.72)
ax.set_yticks(range(len(rows)), labels, fontsize=12.5)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.axvline(0, color="black", lw=0.8)
for k in (2, 3):  # thin lines between the 3 tuning groups
    first = rows.index[rows.group == k].max()
    ax.axhline(first + 0.5, color="black", lw=0.6, ls=":")
ax.set_xlabel("validation accuracy vs. group base (points)")
plt.tight_layout()
fig.legend(handles=[Patch(color=GREEN, label="adopted"), Patch(color=RED, label="not confirmed"),
                    Patch(color=GRAY, label="rejected")], fontsize=11.5, ncol=3, frameon=False,
           loc="upper center", bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0)
plt.savefig(OUT, bbox_inches="tight")
print("saved", OUT, len(rows), "bars")
