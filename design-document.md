# 设计文档：基于 U-Net 的语义分割实验

## 1. 项目概述

本项目为深度学习课程作业，目标是从零实现 U-Net 网络，在 Stanford Background Dataset 上进行语义分割，并对比三种损失函数（Cross-Entropy、Dice、CE+Dice 组合）的训练效果。所有实验使用 PyTorch 框架，支持 MPS 加速（Mac M4）。

---

## 2. 数据集说明

### 数据来源

Stanford Background Dataset，本地路径：`/Users/oreo/Desktop/研究生/深度学习与空间智能/hw2_cc/data/`

### 目录结构

```
data/
├── images/    # 715 张 .jpg 图像
└── labels/    # 对应的 .regions.txt 标签文件
```

### 标签格式

每个 `.regions.txt` 文件为空格分隔的整数矩阵，行数与图像高度一致，每个整数为该像素的类别索引。共 8 个类别（索引 0–7）。

### 数据划分

| 子集 | 比例 | 数量 |
|------|------|------|
| 训练集 | 80% | 572 张 |
| 验证集 | 20% | 143 张 |

划分方式：随机划分，固定随机种子 42，保证可复现性。

---

## 3. 模型架构

### U-Net 总体结构

标准 4 层编解码器结构，从零实现，不使用预训练权重。适合小数据集的轻量化配置。

### Encoder（下采样路径）

每层由两个 3×3 卷积（BatchNorm + ReLU）和一个 2×2 MaxPooling 组成：

| 层级 | 输入通道 | 输出通道 |
|------|----------|----------|
| Encoder 1 | 3 | 64 |
| Encoder 2 | 64 | 128 |
| Encoder 3 | 128 | 256 |
| Encoder 4 | 256 | 512 |

### Bottleneck

| 输入通道 | 输出通道 |
|----------|----------|
| 512 | 1024 |

### Decoder（上采样路径）

每层由双线性上采样（×2）+ Skip Connection（concat）+ 两个 3×3 卷积组成：

| 层级 | 输入通道（concat后） | 输出通道 |
|------|----------------------|----------|
| Decoder 4 | 1024 + 512 = 1536 | 512 |
| Decoder 3 | 512 + 256 = 768 | 256 |
| Decoder 2 | 256 + 128 = 384 | 128 |
| Decoder 1 | 128 + 64 = 192 | 64 |

### 输出层

1×1 卷积将 64 通道映射到 8 类（无激活函数，输出 logits）。

---

## 4. 损失函数设计

### 4.1 Cross-Entropy Loss（CE Loss）

标准多类交叉熵损失，直接使用 PyTorch 内置实现：

$$\mathcal{L}_{CE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{ic} \log(\hat{p}_{ic})$$

其中 $N$ 为像素总数，$C=8$ 为类别数，$y_{ic}$ 为 one-hot 标签，$\hat{p}_{ic}$ 为预测概率。

实现：`torch.nn.CrossEntropyLoss()`，输入为 logits，标签为类别索引。

### 4.2 Dice Loss

手动实现，基于 Dice 系数衡量预测与真实掩码的重叠度：

$$\text{Dice}(P, G) = \frac{2 \sum P \cdot G}{\sum P + \sum G + \epsilon}$$

$$\mathcal{L}_{Dice} = 1 - \frac{1}{C} \sum_{c=1}^{C} \text{Dice}(P_c, G_c)$$

其中 $P_c$ 为第 $c$ 类的预测概率（经 Softmax），$G_c$ 为对应的 one-hot 真实标签，$\epsilon=1\text{e-}6$ 防止除零。

实现：对预测 logits 先做 Softmax，将标签转为 one-hot，逐类计算 Dice 后取均值。

### 4.3 Combined Loss（CE + Dice）

两种损失的等权组合：

$$\mathcal{L}_{Combined} = 0.5 \times \mathcal{L}_{CE} + 0.5 \times \mathcal{L}_{Dice}$$

结合 CE 对类别概率分布的监督和 Dice 对区域重叠的优化，缓解类别不平衡问题。

---

## 5. 实验设计

三组独立实验，仅损失函数不同，其余配置完全一致：

| 实验 | 脚本 | 损失函数 | 权重保存路径 |
|------|------|----------|--------------|
| 实验 1 | `train_ce.py` | Cross-Entropy Loss | `checkpoints/best_ce.pth` |
| 实验 2 | `train_dice.py` | Dice Loss（手动实现） | `checkpoints/best_dice.pth` |
| 实验 3 | `train_combined.py` | 0.5×CE + 0.5×Dice | `checkpoints/best_combined.pth` |

对比指标：验证集 mIoU（取训练过程中最佳值）。

---

## 6. 训练策略

### 超参数配置（`config.py`）

| 参数 | 值 |
|------|----|
| 输入尺寸 | 256×256 |
| Batch Size | 8 |
| 学习率 | 1e-3 |
| 优化器 | Adam |
| 训练轮数 | 50 |
| 随机种子 | 42 |

### 设备选择

优先级：CUDA > MPS > CPU。在 `utils.py` 中统一实现设备检测逻辑，所有脚本共用。

### 模型保存策略

每个 epoch 结束后在验证集上计算 mIoU，若优于历史最佳则保存当前权重到对应 checkpoint 文件。

---

## 7. 评估指标

### mIoU（Mean Intersection over Union）

对验证集所有图像，逐类计算 IoU 后取 8 类均值：

$$\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}$$

$$\text{mIoU} = \frac{1}{C} \sum_{c=1}^{C} \text{IoU}_c$$

其中 $TP_c$、$FP_c$、$FN_c$ 分别为第 $c$ 类的真正例、假正例、假负例像素数。

实现：在 `metrics.py` 中通过混淆矩阵计算，避免逐图像循环带来的效率问题。

---

## 8. 项目结构说明

```
hw2_cc/
├── data/
│   ├── images/          # 原始图像（715 张 .jpg）
│   └── labels/          # 标签文件（.regions.txt）
├── src/
│   ├── dataset.py       # Stanford Background Dataset 类，含数据划分逻辑
│   ├── model.py         # U-Net 完整实现
│   ├── losses.py        # CELoss、DiceLoss、CombinedLoss
│   ├── metrics.py       # mIoU 计算
│   └── utils.py         # 设备选择、随机种子固定、模型保存/加载
├── config.py            # 全局超参数（所有训练脚本共用）
├── train_ce.py          # 实验 1：CE Loss 训练
├── train_dice.py        # 实验 2：Dice Loss 训练
├── train_combined.py    # 实验 3：Combined Loss 训练
├── evaluate.py          # 加载权重，在验证集上评估并打印各类 IoU 和 mIoU
├── checkpoints/         # 最佳模型权重（best_ce.pth / best_dice.pth / best_combined.pth）
├── design-document.md   # 本文档
└── README.md            # 使用说明（代码完成后生成）
```

---

## 9. 实验记录计划

### wandb 配置

- Project name：`stanford-bg-segmentation`
- 每组实验对应独立的 run，命名规则：`ce`、`dice`、`combined`

### 记录指标（每 epoch）

| 指标 | 说明 |
|------|------|
| `train/loss` | 训练集平均损失 |
| `val/loss` | 验证集平均损失 |
| `val/mIoU` | 验证集 8 类平均 IoU |

### 记录配置

训练开始时通过 `wandb.config` 记录所有超参数（来自 `config.py`），便于实验对比和复现。
