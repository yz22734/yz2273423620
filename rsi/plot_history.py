#!/usr/bin/env python3
"""读 results/rsi/history.csv, 出两张报告图 (PNG + SVG):

  rsi_reward.png  迭代曲线: dev median Dice vs 轮次 (每条策略一条线)
  rsi_theta.png   策略轨迹: min_conf vs 轮次 (上) + n_pseudo vs 轮次 (下)

只画真实数据: dry-run 行和 reward=NaN 的轮次会被跳过。没有可用数据时
直接报错退出, 不画空图、不造数据。颜色按策略固定, 与出现顺序无关。
"""

import argparse
import os

import numpy as np
import pandas as pd
from matplotlib import font_manager
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HIST = os.path.join(ROOT, "results/rsi/history.csv")

# 本机 matplotlib 中文: 必须挂 uming (Droid Sans Fallback 缺拉丁数字)
_CJK = "/usr/share/fonts/truetype/arphic/uming.ttc"
if os.path.exists(_CJK):
    font_manager.fontManager.addfont(_CJK)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=_CJK).get_name()
plt.rcParams["axes.unicode_minus"] = False

# 策略 -> 颜色/中文名, 固定不随出现顺序变 (bandit=主实验, fixed=基线)
STYLE = {
    "bandit": dict(color="#2563eb", label="自更新 (UCB1)", ls="-"),
    "fixed":  dict(color="#9ca3af", label="人类默认 τ=0.9", ls="--"),
    "all":    dict(color="#d97706", label="不过滤", ls="-."),
}


def load(hist):
    if not os.path.isfile(hist):
        raise SystemExit(f"没有 {hist} —— 先跑 rsi_loop.py (哪怕 --dry-run 也没有用数据)")
    df = pd.read_csv(hist)
    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
    df["n_pseudo"] = pd.to_numeric(df["n_pseudo"], errors="coerce")
    df["min_conf"] = pd.to_numeric(df["min_conf"], errors="coerce")
    df = df[df["note"].fillna("") != "dry"]
    df = df[df["reward"].notna()]
    if df.empty:
        raise SystemExit(f"{hist} 里没有真实数据 (全是 dry-run), 无图可画")
    return df


def _style(s):
    return STYLE.get(s, dict(color="#333333", label=s, ls="-"))


def fig_reward(df, out):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for s, g in df.groupby("strategy"):
        g = g.sort_values("round")
        st = _style(s)
        ax.plot(g["round"], g["reward"], marker="o", ms=5, lw=1.6,
                color=st["color"], ls=st["ls"], label=st["label"])
    # 人类默认基线 (fixed) 若存在, 画一条水平参考线
    fx = df[df["strategy"] == "fixed"]
    if not fx.empty:
        ax.axhline(fx["reward"].iloc[0], color=STYLE["fixed"]["color"],
                   ls=":", lw=1.2, alpha=0.6)
    ax.set_xlabel("轮次")
    ax.set_ylabel("dev median Dice")
    ax.set_title("伪标签选择策略的迭代回报 (ccrcc+whuh dev 200)")
    ax.set_xticks(sorted(df["round"].unique()))
    ax.grid(alpha=0.3, lw=0.6)
    ax.legend(loc="best", frameon=False)
    ax.set_ylim(bottom=0.0)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)
    return f"{out}.png"


def fig_theta(df, out):
    # 上: min_conf 轨迹 (bandit 会自调, fixed/all 是平线)
    # 下: 入选伪标签数 n_pseudo
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5.4), dpi=150, sharex=True)
    for s, g in df.groupby("strategy"):
        g = g.sort_values("round")
        st = _style(s)
        if g["min_conf"].notna().any():
            a1.plot(g["round"], g["min_conf"], marker="o", ms=5, lw=1.6,
                    color=st["color"], ls=st["ls"], label=st["label"],
                    drawstyle="steps-post")
        if g["n_pseudo"].notna().any():
            a2.plot(g["round"], g["n_pseudo"], marker="s", ms=5, lw=1.6,
                    color=st["color"], ls=st["ls"], label=st["label"])
    a1.set_ylabel("min_conf (θ)")
    a1.set_title("选择策略轨迹")
    a2.set_ylabel("入选伪标签数")
    a2.set_xlabel("轮次")
    for ax in (a1, a2):
        ax.grid(alpha=0.3, lw=0.6)
        ax.legend(loc="best", frameon=False)
    a1.set_ylim(bottom=0.0)
    a2.set_ylim(bottom=0)
    fig.align_ylabels()
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)
    return f"{out}.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default=HIST)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/rsi/rsi"),
                    help="输出前缀 (会自动加 _reward/_theta 和 .png/.svg)")
    a = ap.parse_args()

    df = load(a.hist)
    print(f"读入 {len(df)} 个有效轮次, 策略: {sorted(df['strategy'].unique())}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    p1 = fig_reward(df, a.out + "_reward")
    p2 = fig_theta(df, a.out + "_theta")
    print(f"-> {p1}")
    print(f"-> {p2}")


if __name__ == "__main__":
    main()
