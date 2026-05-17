from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

try:
    from .flowers_dataset import Flowers102Dataset
    from .models import build_model
    from .train import evaluate, load_checkpoint, maybe_subset
    from .transforms import build_transforms
    from .utils import get_device, save_json
except ImportError:
    from flowers_dataset import Flowers102Dataset
    from models import build_model
    from train import evaluate, load_checkpoint, maybe_subset
    from transforms import build_transforms
    from utils import get_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained Flowers102 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/flowers102"))
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    train_args = checkpoint["args"]

    model = build_model(
        backbone=train_args["backbone"],
        num_classes=train_args["num_classes"],
        pretrained=False,
        attention=train_args["attention"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    dataset = Flowers102Dataset(
        root=args.data_root,
        split=args.split,
        transform=build_transforms(train_args["image_size"], train=False),
    )
    dataset = maybe_subset(dataset, args.max_samples, args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, args.split, args.no_progress)
    metrics = {f"{args.split}_loss": metrics["loss"], f"{args.split}_acc": metrics["acc"]}
    print(metrics)

    if args.output is not None:
        save_json(args.output, metrics)


if __name__ == "__main__":
    main()
