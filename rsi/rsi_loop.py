#!/usr/bin/env python3
"""RSI 最小闭环 —— 外层控制器 (作业骨架).

把"分割自训练"里唯一的人类 (每轮拍脑袋定阈值 tau) 自动化:
外层策略 pi(theta) 每轮自己选一个 theta = (min_conf, ratio_hi, ...),
内层用它组训练集 -> 训 nnU-Net -> 在 dev 200 (ccrcc+whuh) 上测 median Dice,
这个无人反馈反过来更新 pi 自己的后验 -> 下一轮.

复用 (不改动) 四个现成脚本:
  code/filter_pseudo_labels.py   一次产出 scores.csv (每轮复用, 不重跑 GPU)
  code/build_nnunet_selftrain.py 按 theta 组训练集 Dataset{id}_RSI{r}
  code/start_selftrain.sh        内层训练 (配方固定)
  code/predict_ext.sh            dev 预测
  code/eval_ext.py               dev Dice (唯一尺子)

每轮把 (r, theta_r, n_pseudo, reward_r) 落一行 results/rsi/history.csv,
这张表就是技术报告的骨架.

用法:
  python rsi/rsi_loop.py --strategy bandit --rounds 5 --dry-run   # 只打印命令
  python rsi/rsi_loop.py --strategy bandit --rounds 10            # 真跑
  python rsi/rsi_loop.py --strategy fixed   # 人类默认基线
  python rsi/rsi_loop.py --strategy all     # 不过滤基线
"""

import argparse
import csv
import itertools
import json
import math
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # /data0/yangzi/ccrcc
PY = "/data0/yangzi/miniconda3/envs/ccrcc/bin/python"


# ---------------------------------------------------------------- selector ----
def theta_arms(cfg):
    """UCB1 的离散臂: 各维网格的笛卡尔积, 补上固定常数."""
    o = cfg["outer"]
    mcs = o["bandit"]["min_conf"]
    rhs = o["bandit"]["ratio_hi"]
    arms = []
    for mc, rh in itertools.product(mcs, rhs):
        arms.append(dict(min_conf=float(mc),
                         ratio_lo=float(o["ratio_lo"]),
                         ratio_hi=float(rh),
                         max_comp=int(o["max_comp"]),
                         min_largest=float(o["min_largest"])))
    return arms


class Bandit:
    """UCB1 多臂老虎机: 先把每个臂各拉一次, 之后按 upper confidence 贪心."""

    def __init__(self, arms, c=1.0):
        self.arms = arms
        self.c = c
        self.n = [0] * len(arms)
        self.mean = [0.0] * len(arms)

    def propose(self, r):
        unpulled = [i for i, n in enumerate(self.n) if n == 0]
        if unpulled:                      # 探索: 未拉过的臂优先
            return unpulled[0], self.arms[unpulled[0]]
        t = sum(self.n)
        ucb = [m + self.c * math.sqrt(2.0 * math.log(t) / n)
               for m, n in zip(self.mean, self.n)]
        i = max(range(len(ucb)), key=lambda k: ucb[k])
        return i, self.arms[i]

    def observe(self, i, reward):
        self.n[i] += 1
        self.mean[i] += (reward - self.mean[i]) / self.n[i]


class Fixed:
    """固定 theta (人类默认), 用于基线对照."""

    def __init__(self, theta):
        self.theta = theta

    def propose(self, r):
        return 0, dict(self.theta)

    def observe(self, i, reward):
        pass


# ---------------------------------------------------------------- subprocess --
def run(cmd, log_path, dry):
    """打印或执行一条命令; 输出落到 log_path; 非零退出即中止整个闭环."""
    line = " ".join(cmd)
    if dry:
        print(f"    [dry] {line}")
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"    $ {line}", flush=True)
    with open(log_path, "a") as f:
        f.write(f"\n===== $ {' '.join(cmd)} =====\n")
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"命令失败 rc={rc}  (日志: {log_path})")


# ---------------------------------------------------------------- inner steps --
def ensure_scores(cfg, dry):
    out = os.path.join(ROOT, cfg["scores_csv"])
    if os.path.isfile(out):
        return out
    cmd = [PY, os.path.join(ROOT, "code/filter_pseudo_labels.py"),
           "--pred", os.path.join(ROOT, cfg["pseudo_pred_dir"]),
           "--labels", os.path.join(ROOT, cfg["labels_301"]),
           "--out", out]
    run(cmd, os.path.join(ROOT, "results/rsi/logs/filter.log"), dry)
    return out


def build_round(cfg, r, theta, dry):
    o, ds_id = cfg["outer"], cfg["outer"]["base_id"] + r - 1
    ds = f"Dataset{ds_id:03d}_RSI{r}"
    cmd = [PY, os.path.join(ROOT, "code/build_nnunet_selftrain.py"),
           "--scores", os.path.join(ROOT, cfg["scores_csv"]),
           "--dataset", ds,
           "--min-conf", f"{theta['min_conf']:g}",
           "--ratio-lo", f"{theta['ratio_lo']:g}",
           "--ratio-hi", f"{theta['ratio_hi']:g}",
           "--max-comp", str(int(theta["max_comp"])),
           "--min-largest", f"{theta['min_largest']:g}",
           "--base-dataset", cfg["base_dataset"]]
    run(cmd, os.path.join(ROOT, f"results/rsi/logs/build_r{r}.log"), dry)
    return ds, ds_id


def train_round(cfg, r, ds, dry):
    env = dict(os.environ, GPUS=cfg["inner"]["gpus"], TR=cfg["inner"]["trainer"])
    cmd = ["bash", os.path.join(ROOT, "code/start_selftrain.sh"), ds]
    if dry:
        print(f"    [dry] GPUS={env['GPUS']} bash code/start_selftrain.sh {ds}")
        return
    os.makedirs(os.path.join(ROOT, "results/rsi/logs"), exist_ok=True)
    print(f"    $ GPUS={env['GPUS']} bash code/start_selftrain.sh {ds}", flush=True)
    log = os.path.join(ROOT, f"results/rsi/logs/train_r{r}.log")
    with open(log, "a") as f:
        f.write(f"===== train {ds} =====\n")
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise SystemExit(f"训练失败 rc={rc}  (日志: {log})")


def predict_dev(cfg, r, ds_id, dry):
    tag = f"rsi_r{r}"
    cmd = ["bash", os.path.join(ROOT, "code/predict_ext.sh"),
           "dev", cfg["inner"]["predict_gpu"], "0", "1", tag,
           cfg["inner"]["trainer"], str(ds_id), "0"]
    run(cmd, os.path.join(ROOT, f"results/rsi/logs/predict_r{r}.log"), dry)
    return tag


def eval_dev(cfg, r, tag, dry):
    out = os.path.join(ROOT, f"results/rsi/eval_r{r}.csv")
    cmd = [PY, os.path.join(ROOT, "code/eval_ext.py"),
           "--pred", os.path.join(ROOT, "data/ext_nnunet/dev", f"pred_{tag}"),
           "--split", os.path.join(ROOT, cfg["dev_split"]),
           "--out", out]
    run(cmd, os.path.join(ROOT, f"results/rsi/logs/eval_r{r}.log"), dry)
    if dry:
        return float("nan")
    with open(out.replace(".csv", "_summary.json")) as f:
        s = json.load(f)
    return float(s["all"][cfg["outer"]["reward_metric"]])


# ---------------------------------------------------------------- main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=None, help="bandit|fixed|all (默认读 config)")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="跳过 history 里已有轮次")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(HERE, "config.yaml"), encoding="utf-8"))
    # 环境变量覆盖: 排队脚本在单张卡空闲时用单卡跑 (nnU-Net DDP 与单卡结果可比, 只差墙钟时间)
    if os.environ.get("RSI_GPUS"):
        cfg["inner"]["gpus"] = os.environ["RSI_GPUS"]
    if os.environ.get("RSI_PREDICT_GPU"):
        cfg["inner"]["predict_gpu"] = os.environ["RSI_PREDICT_GPU"]
    o = cfg["outer"]
    strategy = a.strategy or o["strategy"]
    max_rounds = a.rounds or o["max_rounds"]

    if strategy == "bandit":
        sel = Bandit(theta_arms(cfg), c=o["bandit"]["c"])
    elif strategy == "fixed":
        fx = o["fixed"]
        sel = Fixed({k: fx[k] for k in ("min_conf", "ratio_lo", "ratio_hi",
                                        "max_comp", "min_largest")})
    elif strategy == "all":            # 不过滤: 只挡空掩膜
        sel = Fixed(dict(min_conf=0.0, ratio_lo=0.0, ratio_hi=float("inf"),
                         max_comp=10 ** 9, min_largest=0.0))
    else:
        raise SystemExit(f"未知 strategy: {strategy}")

    hist_csv = os.path.join(ROOT, "results/rsi/history.csv")
    os.makedirs(os.path.dirname(hist_csv), exist_ok=True)
    done = set()
    if a.resume and os.path.isfile(hist_csv):
        with open(hist_csv, encoding="utf-8") as f:
            # 按 (strategy, round) 判重, 不同策略共用一张表时轮次号不冲突
            done = {(row["strategy"], row["round"]) for row in csv.DictReader(f)}
    hist = open(hist_csv, "a", newline="", encoding="utf-8")
    w = csv.writer(hist)
    if os.path.getsize(hist_csv) == 0:
        w.writerow(["round", "strategy", "arm", "min_conf", "ratio_hi",
                    "n_pseudo", "reward", "note"])
        hist.flush()

    print(f"strategy={strategy}  rounds={max_rounds}  "
          f"{'(dry-run)' if a.dry_run else '(真跑)'}", flush=True)
    ensure_scores(cfg, a.dry_run)

    best = float("-inf")
    stale = 0
    for r in range(1, max_rounds + 1):
        if a.resume and (strategy, str(r)) in done:
            print(f"round {r}: 已在 history, 跳过")
            continue
        arm, theta = sel.propose(r)
        print(f"\n===== round {r}/{max_rounds}  theta={theta} =====", flush=True)

        ds, ds_id = build_round(cfg, r, theta, a.dry_run)
        train_round(cfg, r, ds, a.dry_run)
        tag = predict_dev(cfg, r, ds_id, a.dry_run)
        reward = eval_dev(cfg, r, tag, a.dry_run)

        # n_pseudo = 该轮训练集里来自 301 的伪标签数 (seed=278)
        n_pseudo = None
        if not a.dry_run:
            man = os.path.join(ROOT, "results", f"{ds}_manifest.csv")
            if os.path.isfile(man):
                with open(man, encoding="utf-8") as f:
                    n_pseudo = sum(1 for row in csv.DictReader(f)
                                   if row["decision"] == "accept")
        sel.observe(arm, reward)

        note = ""
        if a.dry_run:
            note = "dry"
        elif reward > best + o["stop_min_delta"]:
            best, stale = reward, 0
        else:
            stale += 1
            note = "no-gain"
            if stale >= 2:
                note += "->stop"
        w.writerow([r, strategy, arm, f"{theta['min_conf']:g}",
                    f"{theta['ratio_hi']:g}", n_pseudo, reward, note])
        hist.flush()
        print(f"  reward(dev {o['reward_metric']})={reward}  "
              f"n_pseudo={n_pseudo}  {note}", flush=True)
        if stale >= 2 and not a.dry_run:
            print("  连续 2 轮不涨, 停 (方法论文档停止条件 1)")
            break

    hist.close()
    print(f"\nhistory -> {hist_csv}")
    if not a.dry_run and strategy != "fixed":
        print("test 半区只在最后开一次: 见 README 的最终评估命令")


if __name__ == "__main__":
    main()
