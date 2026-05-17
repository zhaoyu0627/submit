from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

try:
    from .flowers_dataset import Flowers102Dataset, describe_dataset
    from .models import build_model, make_param_groups
    from .transforms import build_transforms
    from .utils import AverageMeter, accuracy, append_csv_row, get_device, save_json, seed_everything
except ImportError:
    from flowers_dataset import Flowers102Dataset, describe_dataset
    from models import build_model, make_param_groups
    from transforms import build_transforms
    from utils import AverageMeter, accuracy, append_csv_row, get_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ImageNet ResNet on Oxford Flowers102.")
    parser.add_argument("--data-root", type=Path, default=Path("data/flowers102"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--backbone", type=str, choices=["resnet18", "resnet34"], default="resnet18")
    parser.add_argument("--attention", type=str, choices=["none", "se", "cbam"], default="none")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-classes", type=int, default=102)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-attention", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, choices=["cosine", "step", "none"], default="cosine")
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.1)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--patience", type=int, default=0, help="Early stop patience; 0 disables it.")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)

    exp_name = args.exp_name or make_exp_name(args)
    run_dir = args.output_dir / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale_file in ("metrics.csv", "test_metrics.json"):
        stale_path = run_dir / stale_file
        if stale_path.exists():
            stale_path.unlink()

    config = vars(args).copy()
    config["data_root"] = str(args.data_root)
    config["output_dir"] = str(args.output_dir)
    config["run_dir"] = str(run_dir)
    config["device"] = str(device)
    config["dataset"] = describe_dataset(args.data_root)
    save_json(run_dir / "config.json", config)

    train_loader, val_loader, test_loader = build_dataloaders(args)
    model = build_model(
        backbone=args.backbone,
        num_classes=args.num_classes,
        pretrained=args.pretrained,
        attention=args.attention,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        make_param_groups(
            model,
            lr_backbone=args.lr_backbone,
            lr_head=args.lr_head,
            lr_attention=args.lr_attention,
            weight_decay=args.weight_decay,
        )
    )
    scheduler = build_scheduler(args, optimizer)

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    start_time = time.time()

    print(f"Run directory: {run_dir}")
    print(f"Device: {device}")
    print(f"Dataset sizes: {config['dataset']}")
    print(f"Model: {args.backbone}, attention={args.attention}, pretrained={args.pretrained}")

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            epoch=epoch,
            no_progress=args.no_progress,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            desc=f"val {epoch}",
            no_progress=args.no_progress,
        )
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": f"{train_metrics['loss']:.6f}",
            "train_acc": f"{train_metrics['acc']:.6f}",
            "val_loss": f"{val_metrics['loss']:.6f}",
            "val_acc": f"{val_metrics['acc']:.6f}",
            "lr_backbone": f"{optimizer.param_groups[0]['lr']:.8f}",
            "lr_last_group": f"{optimizer.param_groups[-1]['lr']:.8f}",
        }
        append_csv_row(run_dir / "metrics.csv", row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
        )

        is_best = val_metrics["acc"] > best_val_acc
        if is_best:
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch
            epochs_without_improve = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, epoch, best_val_acc, args)
        else:
            epochs_without_improve += 1

        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, best_val_acc, args)
        if args.patience > 0 and epochs_without_improve >= args.patience:
            print(f"Early stopping after {epoch} epochs without improvement.")
            break

    best_checkpoint = load_checkpoint(run_dir / "best.pt", device)
    model.load_state_dict(best_checkpoint["model"])
    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        desc="test",
        no_progress=args.no_progress,
    )

    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_metrics["loss"],
        "test_acc": test_metrics["acc"],
        "elapsed_sec": time.time() - start_time,
        "checkpoint": str((run_dir / "best.pt").resolve()),
    }
    save_json(run_dir / "test_metrics.json", summary)
    print(
        f"Best epoch={best_epoch}, best_val_acc={best_val_acc:.4f}, "
        f"test_acc={test_metrics['acc']:.4f}"
    )


def make_exp_name(args: argparse.Namespace) -> str:
    pretrain_tag = "pretrained" if args.pretrained else "random"
    return (
        f"{args.backbone}_{args.attention}_{pretrain_tag}_"
        f"e{args.epochs}_bb{args.lr_backbone:g}_head{args.lr_head:g}_seed{args.seed}"
    )


def build_dataloaders(args: argparse.Namespace):
    train_tf = build_transforms(args.image_size, train=True)
    eval_tf = build_transforms(args.image_size, train=False)
    train_ds = maybe_subset(
        Flowers102Dataset(args.data_root, split="train", transform=train_tf),
        args.max_train_samples,
        args.seed,
    )
    val_ds = maybe_subset(
        Flowers102Dataset(args.data_root, split="val", transform=eval_tf),
        args.max_val_samples,
        args.seed,
    )
    test_ds = maybe_subset(
        Flowers102Dataset(args.data_root, split="test", transform=eval_tf),
        args.max_test_samples,
        args.seed,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def maybe_subset(dataset, max_samples: int, seed: int):
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_samples].tolist()
    return Subset(dataset, indices)


def build_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    if args.scheduler == "none":
        return None
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if args.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    epoch: int,
    no_progress: bool,
) -> dict[str, float]:
    model.train()
    losses = AverageMeter()
    accs = AverageMeter()
    iterator = tqdm(loader, desc=f"train {epoch}", leave=False, disable=no_progress)

    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        batch_acc = accuracy(logits.detach(), targets)
        losses.update(loss.item(), batch_size)
        accs.update(batch_acc, batch_size)
        iterator.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.4f}")

    return {"loss": losses.avg, "acc": accs.avg}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    desc: str,
    no_progress: bool,
) -> dict[str, float]:
    model.eval()
    losses = AverageMeter()
    accs = AverageMeter()
    iterator = tqdm(loader, desc=desc, leave=False, disable=no_progress)

    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)

        batch_size = images.size(0)
        losses.update(loss.item(), batch_size)
        accs.update(accuracy(logits, targets), batch_size)
        iterator.set_postfix(loss=f"{losses.avg:.4f}", acc=f"{accs.avg:.4f}")

    return {"loss": losses.avg, "acc": accs.avg}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_acc: float,
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "args": serialize_args(args),
        },
        path,
    )


def serialize_args(args: argparse.Namespace) -> dict:
    serialized = vars(args).copy()
    for key, value in serialized.items():
        if isinstance(value, Path):
            serialized[key] = str(value)
    return serialized


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


if __name__ == "__main__":
    main()
