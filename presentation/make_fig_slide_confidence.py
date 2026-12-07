"""Draw figures/fig_slide_confidence.pdf for slide 8: accuracy and confidence on seen noise types.

The numbers come from ../report/tables/tab_ext_summary.tex, which the notebook writes (test set, means over the
noise types of each group and over seeds). Only the clean, 0 dB, and -5 dB columns are in that table, so the slide
shows those 3 conditions. The full curves are in the report (fig_noise_snr).

Usage: python make_fig_slide_confidence.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "report" / "tables" / "tab_ext_summary.tex"
OUT = HERE / "figures" / "fig_slide_confidence.pdf"


def read_ext_summary(path):
    """Parse the multirow booktabs table back into rows: method, group, snr and the 6 metrics."""
    rows, method, group = [], None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if " & " not in line or "acc &" in line or line.startswith("method &"):
            continue
        cells = [c.strip() for c in line.rstrip().removesuffix("\\\\").split(" & ")]
        m = re.search(r"\{\*\}\{(.+)\}", cells[0])
        method = m.group(1) if m else method
        g = re.search(r"\{\*\}\{(.+)\}", cells[1])
        group = g.group(1) if g else (cells[1] or group)
        rows.append([method, group, cells[2]] + [float(x) for x in cells[3:9]])
    return pd.DataFrame(rows, columns=["method", "group", "snr", "acc", "confidence", "ece", "nll", "brier", "gap"])


df = read_ext_summary(TABLE)
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 15})
CONDS = [("clean", "clean"), ("seen", "0"), ("seen", "-5")]
SERIES = [("Clean CNN + TS (clean val)", "baseline", "#4C72B0"),
          ("Noise-aware CNN + TS (clean val)", "noise-aware", "#55A868")]


def values(method, col):
    t = df[df.method == method].set_index(["group", "snr"])
    return [t.loc[c, col] for c in CONDS]


fig, ax = plt.subplots(figsize=(5.8, 4.0))
x = range(len(CONDS))
for method, name, color in SERIES:
    acc, conf = values(method, "acc"), values(method, "confidence")
    ax.plot(x, conf, color=color, lw=2.6, ls="--", marker="o", ms=7, label=f"{name}: confidence")
    ax.plot(x, acc, color=color, lw=2.6, marker="o", ms=7, label=f"{name}: accuracy")
    if name == "baseline":
        ax.fill_between(x, acc, conf, color=color, alpha=0.12, lw=0)
        gap = conf[-1] - acc[-1]
        ax.text(2 - 0.06, (acc[-1] + conf[-1]) / 2, f"gap\n{gap * 100:.0f} points", color=color, ha="right",
                va="center", fontsize=14, fontweight="bold")
ax.set_xticks(list(x), ["clean", "0 dB", "−5 dB"])
ax.set_ylim(0, 1.03)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_title("Seen noise types, test set", fontsize=15)
ax.legend(fontsize=11.5, loc="lower left", frameon=True, framealpha=0.9)
plt.tight_layout()
plt.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
