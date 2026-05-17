from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment test metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--csv", type=Path, default=Path("outputs/summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for metrics_path in sorted(args.output_dir.glob("*/test_metrics.json")):
        run_dir = metrics_path.parent
        config_path = run_dir / "config.json"
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        rows.append(
            {
                "experiment": run_dir.name,
                "backbone": config["backbone"],
                "attention": config["attention"],
                "pretrained": config["pretrained"],
                "epochs": config["epochs"],
                "batch_size": config.get("batch_size", ""),
                "lr_backbone": config["lr_backbone"],
                "lr_head": config["lr_head"],
                "weight_decay": config.get("weight_decay", ""),
                "scheduler": config.get("scheduler", ""),
                "best_epoch": metrics["best_epoch"],
                "best_val_acc": f"{metrics['best_val_acc']:.6f}",
                "test_acc": f"{metrics['test_acc']:.6f}",
                "test_loss": f"{metrics['test_loss']:.6f}",
            }
        )

    if not rows:
        print(f"No metrics found under {args.output_dir}")
        return

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(
            f"{row['experiment']}: val={row['best_val_acc']} "
            f"test={row['test_acc']} pretrained={row['pretrained']} attention={row['attention']}"
        )
    print(f"Saved: {args.csv}")


if __name__ == "__main__":
    main()
