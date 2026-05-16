# 基于 U-Net 的语义分割实验

从零实现 U-Net，在 Stanford Background Dataset 上对比三种损失函数（Cross-Entropy、Dice、CE+Dice）的语义分割效果。

## 环境配置

```bash
pip install torch torchvision wandb scipy
```

登录 wandb：

```bash
wandb login
```

## 数据集

将 Stanford Background Dataset 放置于项目根目录下的 `data/` 文件夹：

```
data/
├── images/    # .jpg 图像文件
└── labels/    # .regions.txt 标签文件
```

## 训练

三组实验串行运行：

```bash
python train_ce.py && python train_dice.py && python train_combined.py
```

也可单独运行某组：

```bash
python train_ce.py        # 实验1：Cross-Entropy Loss
python train_dice.py      # 实验2：Dice Loss
python train_combined.py  # 实验3：CE + Dice 组合损失
```

训练过程中 loss 曲线和 mIoU 曲线实时同步至 wandb，project 名称为 `stanford-bg-segmentation`。

最佳模型权重自动保存至 `checkpoints/`：

| 实验 | 权重文件 |
|------|----------|
| Cross-Entropy | `checkpoints/best_ce.pth` |
| Dice | `checkpoints/best_dice.pth` |
| Combined | `checkpoints/best_combined.pth` |

## 评估

```bash
python evaluate.py --loss all       # 对比三组结果
python evaluate.py --loss ce        # 单独评估某组
```

## 实验配置

| 参数 | 值 |
|------|----|
| 网络结构 | U-Net（4层编解码器，从零训练） |
| 输入尺寸 | 256×256 |
| Batch Size | 8 |
| Learning Rate | 1e-3 |
| 优化器 | Adam |
| Epochs | 50 |
| 训练/验证划分 | 80% / 20%（随机种子 42） |
| 类别数 | 8 |

## 项目结构

```
hw2_cc/
├── config.py            # 超参数配置
├── train_ce.py          # 实验1训练脚本
├── train_dice.py        # 实验2训练脚本
├── train_combined.py    # 实验3训练脚本
├── evaluate.py          # 评估脚本
├── src/
│   ├── dataset.py       # 数据集加载
│   ├── model.py         # U-Net 实现
│   ├── losses.py        # Dice Loss、Combined Loss
│   ├── metrics.py       # mIoU 计算
│   ├── utils.py         # 设备选择、种子、模型保存
│   └── train_engine.py  # 训练主循环
└── checkpoints/         # 模型权重
```
