from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run curated hyperparameter sweeps for Flowers102.")
    parser.add_argument("--data-root", type=Path, default=Path("data/flowers102"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--profile", choices=["lite", "full"], default="lite")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = build_experiments(args.profile)

    for exp in experiments:
        exp_dir = args.output_dir / exp["exp_name"]
        if args.skip_existing and (exp_dir / "test_metrics.json").exists():
            print(f"Skip existing: {exp['exp_name']}", flush=True)
            continue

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
            "resnet18",
            "--attention",
            "none",
            "--pretrained",
            "--epochs",
            str(exp["epochs"]),
            "--batch-size",
            str(exp["batch_size"]),
            "--device",
            args.device,
            "--num-workers",
            str(args.num_workers),
            "--lr-backbone",
            exp["lr_backbone"],
            "--lr-head",
            exp["lr_head"],
            "--weight-decay",
            exp["weight_decay"],
            "--scheduler",
            exp["scheduler"],
        ]
        if exp["scheduler"] == "step":
            cmd += ["--step-size", str(exp.get("step_size", 10)), "--gamma", str(exp.get("gamma", 0.1))]
        if not args.show_progress:
            cmd.append("--no-progress")

        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


def build_experiments(profile: str) -> list[dict[str, str | int]]:
    lite = [
        {
            "exp_name": "hparam_ref_e30_bs128_cosine_wd1e-4",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_short_e15_bs128",
            "epochs": 15,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_long_e50_bs128",
            "epochs": 50,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_lr_low_5e-5_5e-4",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "5e-5",
            "lr_head": "5e-4",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_bs64",
            "epochs": 30,
            "batch_size": 64,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_wd1e-3",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-3",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_step_scheduler",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "step",
            "step_size": 10,
            "gamma": 0.1,
        },
    ]

    if profile == "lite":
        return lite

    return lite + [
        {
            "exp_name": "hparam_lr_high_3e-4_3e-3",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "3e-4",
            "lr_head": "3e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_bs256",
            "epochs": 30,
            "batch_size": 256,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_wd1e-5",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-5",
            "scheduler": "cosine",
        },
        {
            "exp_name": "hparam_no_scheduler",
            "epochs": 30,
            "batch_size": 128,
            "lr_backbone": "1e-4",
            "lr_head": "1e-3",
            "weight_decay": "1e-4",
            "scheduler": "none",
        },
    ]


if __name__ == "__main__":
    main()
