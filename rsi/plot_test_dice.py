#!/usr/bin/env python3
"""图 3: test 半区 (1132 例) 的逐例 Dice 分布 + 灾难例定位 (读 eval_test_final.csv)."""
import matplotlib
matplotlib.use("Agg")
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = "/data0/yangzi/ccrcc"
CSV = f"{ROOT}/results/rsi/eval_test_final.csv"

df = pd.read_csv(CSV)
df["dice"] = pd.to_numeric(df["dice"], errors="coerce")
df["gt_ml"] = pd.to_numeric(df["gt_ml"], errors="coerce")
df = df[df["dice"].notna()]

COL = {"ccrcc": "#2563eb", "whuh": "#d97706"}
HUE = "#2563eb"
PEAK = "#0f766e"
GREY = "#64748b"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)

d = df["dice"].values
med, mean = float(np.median(d)), float(d.mean())

# --- left: histogram ---
ax1.hist(d, bins=40, range=(0, 1), color="#c7d2fe", edgecolor=HUE, lw=0.3, zorder=2)
ymax = ax1.get_ylim()[1]
ax1.axvline(med, color=PEAK, lw=1.8, zorder=3)
ax1.axvline(mean, color=GREY, lw=1.4, ls="--", zorder=3)
ax1.text(med + 0.015, ymax * 0.88, f"median = {med:.3f}", color=PEAK,
         fontsize=9, weight="bold", ha="left")
ax1.text(med + 0.015, ymax * 0.74, f"mean = {mean:.3f}", color=GREY, fontsize=9, ha="left")
ax1.set_xlabel("per-case Dice")
ax1.set_ylabel("cases")
ax1.set_title(f"test Dice distribution (n = {len(d)})")
ax1.grid(axis="y", lw=0.4, alpha=0.35)
ax1.spines[["top", "right"]].set_visible(False)

# --- right: scatter vs true tumour volume ---
for co, sub in df.groupby("cohort"):
    ax2.scatter(sub["gt_ml"], sub["dice"], s=9, alpha=0.55,
                color=COL.get(co, GREY), label=co, edgecolors="none")
ax2.set_xscale("log")
ax2.set_xlabel("true tumour volume (mL, log)")
ax2.set_ylabel("per-case Dice")
ax2.set_title("failures concentrate at small tumours")
ax2.axhline(0.5, color=GREY, lw=1, ls=":", alpha=0.7)
ax2.grid(lw=0.4, alpha=0.35)
ax2.legend(frameon=False, loc="lower right")
ax2.spines[["top", "right"]].set_visible(False)

out = f"{ROOT}/results/rsi/fig_test_dice.png"
fig.savefig(out, dpi=300, facecolor="white")
print("saved", out)
