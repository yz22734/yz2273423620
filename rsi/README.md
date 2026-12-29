# RSI 最小闭环（深度学习课程作业骨架）

把 ccRCC 分割自训练管线里**唯一的人类——每轮定阈值 τ 的人——自动化**。
外层策略 π(θ) 每轮自己选一个伪标签选择阈值 θ，内层 nnU-Net 训完在 dev 尺子上打分，
这个无人反馈反过来更新 π 自身。闭环 90% 复用现成脚本，新增的只有 `rsi_loop.py` 一个文件。

## 闭环结构（每轮 r）

```
θ_r = π 提议 (min_conf, ratio_hi, ...)
  → code/build_nnunet_selftrain.py      按 θ 组训练集 Dataset{id}_RSI{r}
  → code/start_selftrain.sh             内层训练 (配方固定, 只换训练集)
  → code/predict_ext.sh dev             冻结模型在 dev 200 上预测
  → code/eval_ext.py                    无人尺子: ccrcc+whuh dev median Dice
  → π.observe(θ_r, Dice_r)              递归点: 策略靠自己的实测效果改自己
```

- 种子集 = Dataset007（KiTS21 204 + CMP 74，共 278 例有标签）
- 无标签池 = 301 动脉期 CT（`data/CT-arterial_nnunet/pseudo_v1`，种子模型已预测好）
- 尺子 = ccrcc+whuh dev 200 例（`results/csv/ext_dev.csv`，每轮都看，绝不进训练）
- `results/rsi/pseudo_v1_scores.csv` 只产出一次，每轮换 θ 重新过滤、不重跑 GPU

## 五要素 → 报告映射

| 报告要求 | 本实现 |
|---|---|
| 优化对象 | 伪标签选择策略 θ（外层）；模型权重 W（内层，被 θ 驱动） |
| 反馈机制 | 三信号过滤（conf/ratio/n_comp）+ dev median Dice 作为策略奖励 |
| 迭代策略 | UCB1 bandit（默认）/ fixed（人类默认）/ all（不过滤） |
| 实验结果 | `results/rsi/history.csv`：每轮 (r, θ, n_pseudo, dev Dice) |
| 局限性 | dev 泄漏到元层、反馈稀疏（≤5 轮）、每轮 250ep 贵、递归有界 |

## 运行

```bash
cd /data0/yangzi/ccrcc

# 1) 先 dry-run 校验路径/命令 (不跑任何东西)
/data0/yangzi/miniconda3/envs/ccrcc/bin/python rsi/rsi_loop.py --strategy bandit --dry-run

# 2) 三条臂分别跑 (策略是 "只换训练集" 的公平对比)
.../rsi_loop.py --strategy fixed     # B1 人类默认 τ=0.9
.../rsi_loop.py --strategy all       # B2 不过滤(全回灌)
.../rsi_loop.py --strategy bandit    # B3 自更新(本设计, 主实验)
```

- `--rounds N` 覆盖轮数上限；`--resume` 跳过 `history.csv` 已有轮次。
- GPU 被占时先 `nvidia-smi`；`start_selftrain.sh` 用 GPU1+3、`predict_ext.sh` 用 GPU1，
  都在 `config.yaml` 的 `inner` 里改。
- **bandit 收敛需要 ≥10 轮**：5 个臂 × 5 轮 = 每臂只拉一次（纯探索）。方法论文档上限是 5 轮，
  交作业时要么 `--rounds 10`，要么把 `config.yaml` 的 `bandit.min_conf` 收到 3 个值。

## 最终评估（test 只在最后开一次）

dev 是每轮都看的尺子，策略可能对它过拟合；所以**收敛后**才开 test 半区一次：

```bash
# 用 bandit 收敛后的最优 θ 重建训练集、训练、在 test 上打分
# (参考 predict_ext.sh 第 7 个参数 DS=18..22, 第 1 个参数换成 test)
bash code/predict_ext.sh test <gpu> 0 1 rsi_final nnUNetTrainer_250epochs <DS> 0
/data0/yangzi/miniconda3/envs/ccrcc/bin/python code/eval_ext.py \
  --pred data/ext_nnunet/test/pred_rsi_final \
  --split results/csv/ext_test.csv --out results/rsi/eval_test_final.csv
```

## 诚实性判据（写进报告，别藏着）

1. **自更新赢才算赢**：bandit 最终 dev Dice ≥ 人类默认（fixed），且 θ 轨迹收敛不震荡；
   若收敛到 0.9 附近，就诚实地写"策略学到的 ≈ 人类先验"——这本身也是有效结论。
2. **dev 泄漏**：dev 每轮被看，策略可能在元层过拟合 dev；用 test 开一次 + 多种子兜底。
3. **反馈稀疏**：一轮一个标量 reward，样本量 = 轮数（≤5~10）。
4. **递归有界**：外层 bandit 的 UCB 规则是固定的，只有 θ 在改；真·无限递归超出最小闭环范围。
5. **已知退化风险**：自信且错的伪标签会强化自身偏差；`n_pseudo` 与 dev Dice 随轮画进图，能看出"灾难例"是否随轮波动。
