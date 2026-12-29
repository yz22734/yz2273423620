# 分割自训练的最小闭环：多臂老虎机自动选择伪标签置信度阈值

> RSI（递归自我改进）课程作业 · 最小可运行闭环

把 ccRCC 分割自训练管线里**唯一的人类——每轮拍脑袋定阈值 τ 的人——自动化**：外层 UCB1 多臂老虎机每轮自己选一个伪标签置信度阈值 τ，内层固定配方的 nnU-Net 用它过滤伪标签、扩增训练集、训练，然后在**绝不进训练集的外部验证集**上打分，这个无人反馈反过来更新老虎机自己的选择后验。闭环里没有任何人类反馈参与。

## 核心结论

- **自训练有效**：在公开 KiTS 种子 → 本地 301 动脉期的域迁移场景下，最优臂 τ=0.90 回灌 521 例伪标签，外部验证集 median Dice 由种子模型的 0.184 提升到 0.514（约 2.8×）。
- **最优阈值是狭窄的峰**：偏离 0.90 两侧都塌（0.85→0.302，0.95→0.305）。
- **闭环学到的 ≈ 人类先验**：最优 τ=0.90 恰是配置里的人类默认值，说明自动选择机制合理而非失败。

## 目录结构

```
.
├── rsi/                        # 外层控制器 + 画图（本作业核心）
│   ├── rsi_loop.py             # 闭环主循环（UCB1 bandit / fixed / all 三种策略）
│   ├── config.yaml             # 数据路径、内层配方、外层老虎机配置
│   ├── plot_loop_diagram.py    # 图 1：闭环结构
│   ├── plot_paper_fig.py       # 图 2：奖励—阈值曲线（数据硬编码）
│   ├── plot_test_dice.py       # 图 3：test 逐例 Dice 分布
│   └── plot_history.py         # history.csv 的迭代曲线
└── code/                       # 内层复用脚本（不改动）
    ├── filter_pseudo_labels.py     # 三信号过滤，一次产出 scores.csv，每轮复用
    ├── build_nnunet_selftrain.py   # 按 θ 组训练集 Dataset{id}_RSI{r}
    ├── start_selftrain.sh          # nnU-Net 训练（配方固定，只换训练集）
    ├── predict_ext.sh              # dev/test 预测
    └── eval_ext.py                 # 无人尺子：median Dice
```

## 闭环结构（每轮 r）

```
θ_r = π 提议 (min_conf, ratio_hi, ...)
  → build_nnunet_selftrain.py   按 θ 组训练集
  → start_selftrain.sh          内层训练（配方固定）
  → predict_ext.sh dev          冻结模型在 dev 200 上预测
  → eval_ext.py                 无人尺子：dev median Dice
  → π.observe(θ_r, Dice_r)      递归点：策略靠自己的实测效果改自己
```

## 快速开始

```bash
# 1) 三信号分数（只算一次，不重跑 GPU）
python code/filter_pseudo_labels.py \
  --pred data/CT-arterial_nnunet/pseudo_v1 \
  --labels data/CT-arterial/_labels.csv \
  --out results/rsi/pseudo_v1_scores.csv

# 2) 闭环（先 dry-run 校验路径）
python rsi/rsi_loop.py --strategy bandit --rounds 5 --dry-run
python rsi/rsi_loop.py --strategy bandit --rounds 5     # 真跑

# 3) 最终评估（test 只在最后开一次）
bash code/predict_ext.sh test <gpu> 0 1 rsi_final nnUNetTrainer_50epochs <DS> 0
python code/eval_ext.py --pred data/ext_nnunet/test/pred_rsi_final \
  --split results/csv/ext_test.csv --out results/rsi/eval_test_final.csv
```

## 数据划分

| 角色 | 内容 | 说明 |
|---|---|---|
| 种子集 | 278 例（KiTS21 204 + CMP 74） | 有标签，训练用 |
| 无标签池 | 652 例 301 动脉期 | 种子模型已预测好伪标签 |
| dev 尺子 | ccrcc + whuh 共 200 例 | 每轮读的反馈，绝不进训练 |
| test | 1132 例 | 只在闭环结束后开一次 |

## 依赖

- Python 3.10
- nnU-Net v2（nnUNetTrainer_50epochs）
- PyYAML, pandas, numpy, matplotlib

## 诚实性边界（已写入论文 §6）

1. **纯探索**：5 臂 × 5 轮 = 每臂只拉一次，等价于 5 点网格搜索，未进入利用阶段（≥10 轮才收敛）。
2. **dev 泄漏**：dev 每轮被读，策略可能在元层过拟合，靠 test 只开一次兜底。
3. **反馈稀疏**：一轮一个标量奖励，样本量 = 轮数。
4. **递归有界**：外层 UCB 规则固定，只有 θ 在改。
