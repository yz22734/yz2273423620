#!/usr/bin/env python3
"""图 1: RSI 最小闭环结构图 (schematic, not a data chart)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HUE = "#2563eb"
PEAK = "#0f766e"
INK = "#1e293b"
GREY = "#64748b"

fig, ax = plt.subplots(figsize=(9.6, 3.4), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 4)
ax.axis("off")

boxes = [
    ("UCB1 bandit", "propose τ ∈ {0.80…0.99}"),
    ("filter pseudo-labels", "conf_in ≥ τ  +  3 signals"),
    ("nnU-Net", "train 50 epochs (fixed recipe)"),
    ("eval dev 200", "median Dice → reward"),
]
xs = [0.7, 3.3, 5.9, 8.5]
w, h = 2.05, 1.45
y = 1.6

for i, (title, sub) in enumerate(boxes):
    x = xs[i]
    fc = "#eef2ff" if i != 3 else "#f0fdfa"
    ec = HUE if i != 3 else PEAK
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                         linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2 + 0.17, title, ha="center", va="center",
            fontsize=10.5, weight="bold", color=INK, zorder=4)
    ax.text(x + w/2, y + h/2 - 0.24, sub, ha="center", va="center",
            fontsize=8, color=GREY, zorder=4)
    ax.text(x + w/2, y + h/2 - 0.55, f"{i+1}", ha="center", va="center",
            fontsize=7.5, color="#94a3b8", zorder=4)

# forward arrows
for i in range(3):
    x1 = xs[i] + w
    x2 = xs[i+1]
    ax.add_patch(FancyArrowPatch((x1 + 0.06, y + h/2), (x2 - 0.06, y + h/2),
                                 arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                 color=INK, zorder=2))

# return arrow: eval -> bandit (bottom)
ax.add_patch(FancyArrowPatch((xs[3] + w/2, y), (xs[0] + w/2, y),
                             connectionstyle="arc3,rad=-0.32",
                             arrowstyle="-|>", mutation_scale=16, lw=1.8,
                             color=PEAK, zorder=2))
ax.text(5.0, 0.42, "observe reward → update posterior", ha="center", va="center",
        fontsize=8.5, color=PEAK, style="italic")

# external-validation annotation
ax.text(xs[3] + w/2, y + h + 0.18, "never enters training set",
        ha="center", va="center", fontsize=7.5, color=PEAK)

fig.savefig("results/rsi/fig_loop_diagram.png", dpi=300, facecolor="white",
            bbox_inches="tight")
print("saved results/rsi/fig_loop_diagram.png")
