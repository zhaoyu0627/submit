"""
任务: 使用 Road Vehicle Images Dataset 数据集，微调训练 YOLOv8 或同类现代单阶段模型，得到专属检测模型。
"""

import argparse
from ultralytics import YOLO
import os
from pathlib import Path

# 启用 CUDA 同步调试
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

# 数据集配置
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT_DIR / 'trafic_data'
DATA_YAML = DATA_ROOT / 'data_1.yaml'

# 默认配置
DEFAULT_MODEL_NAME = "yolo26n.pt"
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 8
DEFAULT_IMG_SIZE = 640

def train_model(model_name: str, epochs: int, batch_size: int, img_size: int, resume: bool = False):
    """启动 YOLOv8 微调训练。"""
    # 检查数据集配置文件是否存在
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"数据集配置文件不存在: {DATA_YAML}")

    model = YOLO(model_name)
    print(f"使用模型: {model_name}")
    print(f"训练轮数: {epochs}, 批次大小: {batch_size}, 图像大小: {img_size}, resume={resume}")
    print(f"数据集配置: {DATA_YAML}")

    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name="custom_yolo_model",
        project="runs/train",
        exist_ok=True,
        resume=resume,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 微调训练脚本")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="模型权重文件路径")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="训练轮数")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE, help="批次大小")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE, help="输入图像尺寸")
    parser.add_argument("--resume", action="store_true", help="从 checkpoint 继续训练")
    args = parser.parse_args()

    print("开始训练 YOLOv8 模型...")
    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        resume=args.resume,
    )