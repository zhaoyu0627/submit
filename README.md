# Flowers102 ImageNet 预训练 CNN 微调实验

本项目完成作业任务 1 的核心要求：在 102 Category Flower Dataset 上微调 ImageNet 预训练 ResNet，并完成超参数分析、预训练消融和注意力机制对比。题目标题里写了“宠物识别”，但正文和本地数据都是 Flowers102，因此本实现按 102 类花卉识别完成。

## 1. 项目结构

```text
.
├── data/flowers102/              # 已下载数据：jpg/, imagelabels.mat, setid.mat
├── src/
│   ├── flowers_dataset.py         # 读取官方 train/val/test split
│   ├── transforms.py              # ImageNet 归一化和训练/验证增强
│   ├── models.py                  # ResNet-18/34, SE-block, CBAM
│   ├── train.py                   # 训练、验证、测试、保存 checkpoint
│   └── evaluate.py                # 独立加载 checkpoint 评估
├── scripts/
│   ├── run_experiments.py         # 批量运行 Baseline/消融/注意力实验
│   ├── run_hparam_sweep.py        # 批量运行训练轮数/学习率/batch/scheduler 等超参数实验
│   ├── summarize_results.py       # 汇总多个实验的 test_metrics.json
│   └── plot_metrics.py            # 绘制训练曲线
├── outputs/                       # 实验输出目录
└── requirements.txt
```

数据集官方划分会被直接读取：

- train: 1020 张
- val: 1020 张
- test: 6149 张
- class: 102 类，标签在代码中从 1-102 转为 0-101

## 2. 实现流程

1. 数据读取  
   `src/flowers_dataset.py` 读取 `imagelabels.mat` 和 `setid.mat`，按照官方 `trnid/valid/tstid` 构造训练、验证和测试集。

2. Baseline 模型  
   `src/models.py` 使用 `torchvision.models.resnet18` 或 `resnet34`，加载 ImageNet 预训练权重，并把最后的 `fc` 层替换为 102 类输出。

3. 差分学习率微调  
   `make_param_groups()` 将参数分为 backbone、attention、head 三组。默认 backbone 使用较小学习率 `1e-4`，新分类头使用较大学习率 `1e-3`，符合“从零训练输出层，其余参数小学习率微调”的要求。

4. 超参数分析  
   `src/train.py` 支持命令行调整 `--epochs`、`--lr-backbone`、`--lr-head`、`--batch-size`、`--weight-decay`、`--scheduler` 等参数。`scripts/run_hparam_sweep.py` 提供了成组的超参数实验，可用于比较训练轮数、学习率、batch size、weight decay、scheduler 及其组合的影响。

5. 预训练消融  
   使用 `--no-pretrained` 从随机初始化训练 ResNet，与默认 `--pretrained` 的结果比较即可观察预训练带来的提升。

6. 注意力机制  
   `src/models.py` 手动实现了 SE-block 和 CBAM，并插入 ResNet BasicBlock 的第二个 BN 之后、残差相加之前。使用 `--attention se` 或 `--attention cbam` 训练后与 Baseline 比较 Accuracy。

7. 结果评估与汇总  
   每次训练会保存最佳验证集 checkpoint，并自动在 test split 上评估，输出 `test_metrics.json`。`scripts/summarize_results.py` 会把多个实验汇总成 `outputs/summary.csv`。

## 3. 运行方式

安装依赖：

```bash
pip install -r requirements.txt
```

快速检查数据和代码是否能跑通：

```bash
python -m src.train \
  --data-root data/flowers102 \
  --exp-name smoke_random \
  --backbone resnet18 \
  --attention se \
  --no-pretrained \
  --epochs 1 \
  --batch-size 2 \
  --num-workers 0 \
  --device cpu \
  --max-train-samples 4 \
  --max-val-samples 4 \
  --max-test-samples 4 \
  --no-progress
```

Baseline：ImageNet 预训练 ResNet-18 微调：

```bash
python -m src.train \
  --data-root data/flowers102 \
  --exp-name baseline_pretrained \
  --backbone resnet18 \
  --attention none \
  --pretrained \
  --epochs 30 \
  --batch-size 32 \
  --lr-backbone 1e-4 \
  --lr-head 1e-3 \
  --device auto
```

预训练消融：随机初始化 ResNet-18：

```bash
python -m src.train \
  --data-root data/flowers102 \
  --exp-name baseline_random \
  --backbone resnet18 \
  --attention none \
  --no-pretrained \
  --epochs 30 \
  --batch-size 32 \
  --lr-backbone 1e-3 \
  --lr-head 1e-3 \
  --device auto
```

注意力实验：SE-block：

```bash
python -m src.train \
  --data-root data/flowers102 \
  --exp-name se_pretrained \
  --backbone resnet18 \
  --attention se \
  --pretrained \
  --epochs 30 \
  --batch-size 32 \
  --lr-backbone 1e-4 \
  --lr-head 1e-3 \
  --device auto
```

注意力实验：CBAM：

```bash
python -m src.train \
  --data-root data/flowers102 \
  --exp-name cbam_pretrained \
  --backbone resnet18 \
  --attention cbam \
  --pretrained \
  --epochs 30 \
  --batch-size 32 \
  --lr-backbone 1e-4 \
  --lr-head 1e-3 \
  --device auto
```

批量运行推荐实验：

```bash
python scripts/run_experiments.py \
  --data-root data/flowers102 \
  --epochs 30 \
  --batch-size 32 \
  --device auto
```

批量运行超参数分析实验：

```bash
python scripts/run_hparam_sweep.py \
  --data-root data/flowers102 \
  --output-dir outputs \
  --profile lite \
  --device auto
```

`--profile lite` 默认包含训练轮数、学习率、batch size、weight decay、scheduler 的代表性组合；`--profile full` 会额外加入高学习率、batch size 256、低 weight decay、无 scheduler 等设置。若中断后继续跑，可加 `--skip-existing` 跳过已经生成 `test_metrics.json` 的实验。

首次运行 `--pretrained` 时，`torchvision` 可能需要联网下载 ImageNet 权重。

## 4. 结果文件

每个实验会生成：

```text
outputs/<exp-name>/
├── config.json          # 实验参数和数据集信息
├── metrics.csv          # 每个 epoch 的 train/val loss 和 accuracy
├── best.pt              # 验证集 accuracy 最好的 checkpoint
├── last.pt              # 最后一个 epoch 的 checkpoint
└── test_metrics.json    # best.pt 在 test split 上的结果
```

汇总实验结果：

```bash
python scripts/summarize_results.py --output-dir outputs --csv outputs/summary.csv
```

绘制训练曲线：

```bash
python scripts/plot_metrics.py --output-dir outputs --metric acc --save outputs/acc_curves.png
python scripts/plot_metrics.py --output-dir outputs --metric loss --save outputs/loss_curves.png
```

独立评估某个 checkpoint：

```bash
python -m src.evaluate \
  --checkpoint outputs/baseline_pretrained/best.pt \
  --data-root data/flowers102 \
  --split test \
  --device auto
```

## 5. 建议写入报告的实验表

超参数分析建议单独成表：

| 实验 | epochs | batch_size | lr_backbone | lr_head | weight_decay | scheduler | 目的 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hparam_ref_e30_bs128_cosine_wd1e-4 | 30 | 128 | 1e-4 | 1e-3 | 1e-4 | cosine | 参考设置 |
| hparam_short_e15_bs128 | 15 | 128 | 1e-4 | 1e-3 | 1e-4 | cosine | 训练轮数偏少 |
| hparam_long_e50_bs128 | 50 | 128 | 1e-4 | 1e-3 | 1e-4 | cosine | 训练轮数增加 |
| hparam_lr_low_5e-5_5e-4 | 30 | 128 | 5e-5 | 5e-4 | 1e-4 | cosine | 学习率降低 |
| hparam_bs64 | 30 | 64 | 1e-4 | 1e-3 | 1e-4 | cosine | batch size 变化 |
| hparam_wd1e-3 | 30 | 128 | 1e-4 | 1e-3 | 1e-3 | cosine | 正则强度变化 |
| hparam_step_scheduler | 30 | 128 | 1e-4 | 1e-3 | 1e-4 | step | 调度策略变化 |

核心对比实验建议成表：

| 实验 | backbone | pretrained | attention | lr_backbone | lr_head | 目的 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | ResNet-18 | 是 | none | 1e-4 | 1e-3 | 基础微调结果 |
| 低学习率 | ResNet-18 | 是 | none | 5e-5 | 5e-4 | 学习率敏感性 |
| 随机初始化 | ResNet-18 | 否 | none | 1e-3 | 1e-3 | 预训练消融 |
| SE | ResNet-18 | 是 | se | 1e-4 | 1e-3 | 注意力机制对比 |
| CBAM | ResNet-18 | 是 | cbam | 1e-4 | 1e-3 | 注意力机制对比 |

报告中重点比较 `best_val_acc` 和 `test_acc`。一般预期是：ImageNet 预训练显著优于随机初始化；SE/CBAM 可能提升，也可能因数据量小和训练轮数不足出现轻微波动，需要用验证集和测试集结果客观分析。
