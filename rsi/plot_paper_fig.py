#!/usr/bin/env python3
"""Paper figure: RSI closed-loop reward-vs-threshold + accepted-pseudo-vs-threshold."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tau = [0.80, 0.85, 0.90, 0.95, 0.99]
reward = [0.4225, 0.3022, 0.5138, 0.3053, 0.1835]   # dev median Dice
n_pseudo = [536, 532, 521, 447, 0]

HUE = "#2563eb"      # single sequential hue, magnitude
PEAK = "#0f766e"     # highlight the selected arm
GREY = "#64748b"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)

# --- left: reward vs tau ---
ax1.plot(tau, reward, "-o", color=HUE, lw=2, ms=6, mfc="white", mew=1.6, zorder=3)
for x, y, t in zip(tau, reward, tau):
    ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=8, color="#334155")
# highlight peak
ax1.plot(0.90, 0.5138, "o", color=PEAK, ms=9, mfc=PEAK, mew=0, zorder=4)
ax1.annotate("selected τ=0.90", (0.90, 0.5138), textcoords="offset points",
             xytext=(0, -22), ha="center", fontsize=8.5, color=PEAK, weight="bold")
ax1.axhline(0.1835, color=GREY, lw=1, ls="--", zorder=1)
ax1.annotate("seed-only (τ=0.99, 0 pseudo)", (0.80, 0.1835), textcoords="offset points",
             xytext=(0, -14), fontsize=7.5, color=GREY)
ax1.set_xlabel("confidence threshold τ")
ax1.set_ylabel("dev median Dice")
ax1.set_ylim(0, 0.62)
ax1.grid(True, lw=0.4, alpha=0.35)
ax1.spines[["top", "right"]].set_visible(False)

# --- right: accepted pseudo count vs tau ---
ax2.plot(tau, n_pseudo, "-s", color=HUE, lw=2, ms=6, mfc="white", mew=1.6, zorder=3)
for x, y in zip(tau, n_pseudo):
    ax2.annotate(f"{y}", (x, y), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=8, color="#334155")
ax2.set_xlabel("confidence threshold τ")
ax2.set_ylabel("accepted pseudo-labels n")
ax2.set_ylim(-60, 620)
ax2.grid(True, lw=0.4, alpha=0.35)
ax2.spines[["top", "right"]].set_visible(False)

fig.savefig("results/rsi/fig_reward_curve.png", dpi=300, facecolor="white")
print("saved results/rsi/fig_reward_curve.png")
