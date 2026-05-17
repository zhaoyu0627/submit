from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the main Flowers102 ablation experiments.")
    parser.add_argument("--data-root", type=Path, default=Path("data/flowers102"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Use tiny subsets for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = [
        {
            "exp_name": "baseline_pretrained_lr1e-4_1e-3",
            "backbone": "resnet18",
            "attention": "none",
            "pretrained": True,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
        },
        {
            "exp_name": "baseline_pretrained_lr5e-5_5e-4",
            "backbone": "resnet18",
            "attention": "none",
            "pretrained": True,
            "lr_backbone": "5e-5",
            "lr_head": "5e-4",
        },
        {
            "exp_name": "baseline_random",
            "backbone": "resnet18",
            "attention": "none",
            "pretrained": False,
            "lr_backbone": "1e-3",
            "lr_head": "1e-3",
        },
        {
            "exp_name": "se_pretrained",
            "backbone": "resnet18",
            "attention": "se",
            "pretrained": True,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
        },
        {
            "exp_name": "cbam_pretrained",
            "backbone": "resnet18",
            "attention": "cbam",
            "pretrained": True,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
        },
    ]

    for exp in experiments:
        epochs = 1 if args.quick else args.epochs
        cmd = [
            sys.executable,
            "-m",
            "src.train",
            "--data-root",
            str(args.data_root),
            "--output-dir",
            str(args.output_dir),
            "--exp-name",
            exp["exp_name"],
            "--backbone",
            exp["backbone"],
            "--attention",
            exp["attention"],
            "--epochs",
            str(epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--num-workers",
            str(args.num_workers),
            "--lr-backbone",
            exp["lr_backbone"],
            "--lr-head",
            exp["lr_head"],
        ]
        cmd.append("--pretrained" if exp["pretrained"] else "--no-pretrained")
        if args.quick:
            cmd += [
                "--max-train-samples",
                "16",
                "--max-val-samples",
                "16",
                "--max-test-samples",
                "16",
                "--no-progress",
            ]

        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
