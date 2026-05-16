import argparse
import os
import torch
from torch.utils.data import DataLoader

import config
from src.dataset import get_datasets
from src.model import UNet
from src.metrics import compute_miou
from src.utils import get_device, set_seed, load_checkpoint

CHECKPOINTS = {
    "ce": "best_ce.pth",
    "dice": "best_dice.pth",
    "combined": "best_combined.pth",
}

def evaluate(run_name):
    set_seed(config.SEED)
    device = get_device()
    _, val_ds = get_datasets(config.DATA_DIR, config.IMG_SIZE, config.TRAIN_RATIO, config.SEED)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    model = UNet(num_classes=config.NUM_CLASSES).to(device)
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, CHECKPOINTS[run_name])
    load_checkpoint(model, ckpt_path, device)
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(labels)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    miou = compute_miou(all_preds, all_targets, config.NUM_CLASSES)
    print(f"[{run_name}] val mIoU = {miou:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=["ce", "dice", "combined", "all"], default="all")
    args = parser.parse_args()

    targets = list(CHECKPOINTS.keys()) if args.loss == "all" else [args.loss]
    for name in targets:
        evaluate(name)
