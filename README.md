# HW2 任务2 - 场景目标检测与视频多目标跟踪

## 一、实验中真实使用的代码文件

本实验真正用到的核心脚本文件有：

- `1_train_yolov8.py`：模型训练与微调脚本
- `2_video_tracking.py`：测试视频目标检测与多目标跟踪脚本
- `3_occlusion_analysis.py`：遮挡与 ID 跳变分析脚本
- `4_line_counting.py`：越线计数与结果可视化脚本

这几个脚本组成了完整实验流程：
1. 训练 YOLOv8 模型
2. 使用训练模型对视频进行推理并输出 Tracking ID
3. 对跟踪结果执行遮挡分析和 ID 跳变分析
4. 统计视频中目标跨越虚拟线的次数


## 二、环境配置

### 1. 激活 conda 环境

```powershell
conda activate venv
```

### 2. 安装必要依赖

```powershell
pip install ultralytics opencv-python torch torchvision numpy matplotlib seaborn
```

如果你使用的是 GPU 环境，请确保已安装适配的 `torch` 版本，例如：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. 工作目录

将当前工作目录切换到项目根目录：

## 三、训练与测试流程

### 1. 模型训练

训练脚本为 `1_train_yolov8.py`。

该脚本默认使用的数据配置文件为：

- `trafic_data/data_1.yaml`

默认模型权重文件为：

- `yolo26n.pt`（用于初始化训练）

#### 执行命令

```powershell
conda activate multimodal
cd E:\作业\dl\dl
python 1_train_yolov8.py --model yolo26n.pt --epochs 100 --batch 8 --imgsz 640
```

如果需要从中断处恢复训练，可使用：

```powershell
python 1_train_yolov8.py --model runs/detect/runs/train/custom_yolo_model/weights/last.pt --resume --epochs 100 --batch 8 --imgsz 640
```

#### 训练后输出文件

训练完成后，主要输出文件位于：

- `runs/detect/runs/train/custom_yolo_model/weights/best.pt`：验证集表现最好的模型权重
- `runs/detect/runs/train/custom_yolo_model/weights/last.pt`：最后一轮训练保存的权重
- `runs/detect/runs/train/custom_yolo_model/results.csv`：训练与验证指标数据
- `runs/detect/runs/train/custom_yolo_model/results.png`：训练结果可视化图
- `runs/detect/runs/train/custom_yolo_model/args.yaml`：训练参数配置

> **训练好的模型权重**：`runs/detect/runs/train/custom_yolo_model/weights/best.pt`（主推荐）

### 2. 视频跟踪测试

使用脚本：`2_video_tracking.py`

#### 执行命令

```powershell
conda activate multimodal
cd E:\作业\dl\dl
python 2_video_tracking.py
```

#### 需要的输入文件

- 训练好的模型权重（默认硬编码为）
  - `runs/detect/runs/train/custom_yolo_model/weights/best.pt`
- 测试视频
  - `E:\作业\dl\trafic_data\video.mp4`

#### 运行后输出

- `runs/detect/runs/train/custom_yolo_model/video_tracked.mp4`：包含检测框、类别和 Tracking ID 的可视化视频
- `runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json`：每帧目标的 ID、bbox、置信度、中心点等数据

### 3. 遮挡与 ID 跳变分析

使用脚本：`3_occlusion_analysis.py`

#### 执行命令

```powershell
conda activate multimodal
cd E:\作业\dl\dl
python 3_occlusion_analysis.py
```

#### 运行前提

该脚本需要已经生成：
- `runs/detect/runs/train/custom_yolo_model/video_tracked.mp4`
- `runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json`

#### 输出结果

- `occlusion_analysis/occlusion_frames.png`：遮挡帧可视化截图
- `occlusion_analysis_report.txt`：遮挡分析与 ID 跳变报告

#### 关键实验结果说明

从当前结果可见：
- 共有 `7` 个遮挡帧被识别
- 最严重的帧段是 `#593 - #595`
- `ID #11` 在 `frame 594` 后消失，并在 `frame 608` 重新出现，说明该目标在遮挡区间内发生了跟踪丢失

### 4. 越线计数

使用脚本：`4_line_counting.py`

#### 执行命令

```powershell
conda activate multimodal
cd E:\作业\dl\dl
python 4_line_counting.py
```

#### 运行前提

该脚本同样基于：
- `runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json`
- `E:\作业\dl\trafic_data\video.mp4`

#### 输出结果

- `runs/detect/runs/train/custom_yolo_model/video_line_counted.mp4`：带越线计数可视化的视频
- `runs/detect/runs/train/custom_yolo_model/line_counting_report.txt`：越线计数报告

#### 当前计数结论

- 目前默认计数线设置下，实验结果显示：`跨线目标数 = 0`
- 说明当前测试视频中车辆未明显穿过设定的虚拟线，或者计数线位置需要根据实际车流方向调整

## 四、文件说明与用途

| 文件 | 作用 | 位置 |
|------|------|------|
| `1_train_yolov8.py` | 训练检测模型 | 根目录 |
| `2_video_tracking.py` | 视频推理与跟踪 | 根目录 |
| `3_occlusion_analysis.py` | 遮挡与 ID 跳变分析 | 根目录 |
| `4_line_counting.py` | 越线计数分析 | 根目录 |
| `yolo26n.pt` | 初始预训练权重 | 根目录 |
| `runs/detect/runs/train/custom_yolo_model/weights/best.pt` | 训练后最佳权重 | 训练输出 |
| `runs/detect/runs/train/custom_yolo_model/weights/last.pt` | 最后一轮权重 | 训练输出 |
| `runs/detect/runs/train/custom_yolo_model/video_tracked.mp4` | 跟踪可视化视频 | 跟踪输出 |
| `runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json` | 跟踪数据 | 跟踪输出 |
| `occlusion_analysis/occlusion_frames.png` | 遮挡帧可视化 | 遮挡分析输出 |
| `occlusion_analysis_report.txt` | 遮挡分析报告 | 遮挡分析输出 |
| `runs/detect/runs/train/custom_yolo_model/video_line_counted.mp4` | 越线计数可视化 | 越线输出 |
| `runs/detect/runs/train/custom_yolo_model/line_counting_report.txt` | 越线计数报告 | 越线输出 |

## 五、补充说明

### 训练好的模型权重是哪个文件？

训练好的模型权重文件为：

- `runs/detect/runs/train/custom_yolo_model/weights/best.pt`

如果你想继续训练或恢复训练，可使用：

- `runs/detect/runs/train/custom_yolo_model/weights/last.pt`

### 如果你想直接测试已有模型

目前 `2_video_tracking.py` 的默认 `MODEL_PATH` 是：

- `runs/detect/runs/train/custom_yolo_model/weights/best.pt`

如果需要更换权重，请直接修改 `2_video_tracking.py` 中 `MODEL_PATH` 的值。

### 如果想改成更灵活命令行执行

你可以在 `2_video_tracking.py`、`3_occlusion_analysis.py` 和 `4_line_counting.py` 中添加命令行参数，以便更灵活地指定模型路径和视频路径。

## 六、最终建议

- 先运行 `1_train_yolov8.py` 完成模型训练。若训练已完成，可直接使用 `best.pt` 进行测试。
- 先执行 `2_video_tracking.py` 生成跟踪视频与 JSON，再执行 `3_occlusion_analysis.py` 和 `4_line_counting.py`。
- 若想在实际报告中展示结果，可直接引用：
  - `runs/detect/runs/train/custom_yolo_model/results.png`
  - `runs/detect/runs/train/custom_yolo_model/video_tracked.mp4`
  - `occlusion_analysis/occlusion_frames.png`
  - `runs/detect/runs/train/custom_yolo_model/video_line_counted.mp4`

祝复现顺利！


## 调试建议

```python
# 快速测试（处理前5帧）
for i, (frame_id, frame) in enumerate(frames):
    if i >= 5:
        break
    # 处理...

# 保存中间结果用于调试
cv2.imwrite(f"debug_frame_{frame_count}.jpg", frame)

# 打印详细信息
print(f"检测: {len(detections)}, IDs: {[d['track_id'] for d in detections]}")
```

## 📦 完整运行流程示例

```bash
# 1. 准备环境
pip install ultralytics opencv-python numpy matplotlib seaborn

# 2. 准备数据（如果需要训练）
# 将数据放在dataset/目录下

# 3. 训练模型（可选）
python 1_train_yolov8.py

# 4. 视频推理
python 2_video_tracking.py

# 5. 遮挡分析
python 3_occlusion_analysis.py

# 6. 越线计数
python 4_line_counting.py

# 完成！查看生成的视频和报告
```

