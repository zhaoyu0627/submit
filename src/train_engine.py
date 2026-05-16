import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
torch.backends.cudnn.enabled = False

import torch
from torch.utils.data import DataLoader
import wandb

import config
from src.dataset import get_datasets
from src.model import UNet
from src.metrics import compute_miou
from src.utils import get_device, set_seed, save_checkpoint


def train(loss_fn, run_name, checkpoint_name):
    set_seed(config.SEED)
    device = get_device()
    print(f"Device: {device}")

    train_ds, val_ds = get_datasets(config.DATA_DIR, config.IMG_SIZE, config.TRAIN_RATIO, config.SEED)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    model = UNet(num_classes=config.NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    wandb.init(project=config.WANDB_PROJECT, name=run_name, config={
        "epochs": config.EPOCHS,
        "batch_size": config.BATCH_SIZE,
        "lr": config.LR,
        "img_size": config.IMG_SIZE,
        "seed": config.SEED,
        "loss": run_name,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    })

    best_miou = 0.0
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, checkpoint_name)

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_loss += loss_fn(logits, labels).item() * imgs.size(0)
                preds = logits.argmax(dim=1)
                all_preds.append(preds.cpu())
                all_targets.append(labels.cpu())
        val_loss /= len(val_ds)

        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        miou = compute_miou(all_preds, all_targets, config.NUM_CLASSES)

        print(f"Epoch {epoch}/{config.EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_mIoU={miou:.4f}")
        wandb.log({"train/loss": train_loss, "val/loss": val_loss, "val/mIoU": miou}, step=epoch)

        if miou > best_miou:
            best_miou = miou
            save_checkpoint(model, checkpoint_path)
            print(f"  -> Saved best model (mIoU={best_miou:.4f})")

    print(f"Training done. Best val mIoU: {best_miou:.4f}")
    wandb.finish()
