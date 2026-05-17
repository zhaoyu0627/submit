from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


GROUPS = {
    "main": [
        "baseline_pretrained_lr1e-4_1e-3",
        "baseline_pretrained_lr5e-5_5e-4",
        "baseline_random",
        "se_pretrained",
        "cbam_pretrained",
    ],
    "hparam_epochs": [
        "hparam_short_e15_bs128",
        "hparam_ref_e30_bs128_cosine_wd1e-4",
        "hparam_long_e50_bs128",
    ],
    "hparam_lr": [
        "hparam_lr_low_5e-5_5e-4",
        "hparam_ref_e30_bs128_cosine_wd1e-4",
        "hparam_lr_high_3e-4_3e-3",
    ],
    "hparam_batch": [
        "hparam_bs64",
        "hparam_ref_e30_bs128_cosine_wd1e-4",
        "hparam_bs256",
    ],
    "hparam_wd": [
        "hparam_wd1e-5",
        "hparam_ref_e30_bs128_cosine_wd1e-4",
        "hparam_wd1e-3",
    ],
    "hparam_scheduler": [
        "hparam_no_scheduler",
        "hparam_ref_e30_bs128_cosine_wd1e-4",
        "hparam_step_scheduler",
    ],
}


LABELS = {
    "baseline_pretrained_lr1e-4_1e-3": "baseline lr=1e-4/1e-3",
    "baseline_pretrained_lr5e-5_5e-4": "low lr=5e-5/5e-4",
    "baseline_random": "random init",
    "se_pretrained": "SE",
    "cbam_pretrained": "CBAM",
    "hparam_short_e15_bs128": "15 epochs",
    "hparam_ref_e30_bs128_cosine_wd1e-4": "30 epochs / reference",
    "hparam_long_e50_bs128": "50 epochs",
    "hparam_lr_low_5e-5_5e-4": "low lr=5e-5/5e-4",
    "hparam_lr_high_3e-4_3e-3": "high lr=3e-4/3e-3",
    "hparam_bs64": "batch size 64",
    "hparam_bs256": "batch size 256",
    "hparam_wd1e-5": "weight decay 1e-5",
    "hparam_wd1e-3": "weight decay 1e-3",
    "hparam_no_scheduler": "no scheduler",
    "hparam_step_scheduler": "step scheduler",
}


GROUP_TITLES = {
    "main": "Main Experiments",
    "hparam_epochs": "Hyperparameter: Training Epochs",
    "hparam_lr": "Hyperparameter: Learning Rate",
    "hparam_batch": "Hyperparameter: Batch Size",
    "hparam_wd": "Hyperparameter: Weight Decay",
    "hparam_scheduler": "Hyperparameter: Scheduler",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot train/val curves from experiment metrics.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--runs", nargs="*", default=None, help="Run directory names. Default: all runs with metrics.csv.")
    parser.add_argument("--group", choices=sorted(GROUPS), default=None, help="Use a predefined run group.")
    parser.add_argument("--plot-all-groups", action="store_true", help="Save one figure per predefined group.")
    parser.add_argument("--metric", type=str, choices=["acc", "loss"], default="acc")
    parser.add_argument("--save", type=Path, default=Path("outputs/curves.png"))
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/plots"))
    parser.add_argument("--include-train", action="store_true", help="Also plot train curves. Default plots validation only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.plot_all_groups:
        for group_name, runs in GROUPS.items():
            for metric in ("acc", "loss"):
                save_path = args.save_dir / f"{group_name}_{metric}.png"
                plot_runs(
                    output_dir=args.output_dir,
                    runs=runs,
                    metric=metric,
                    save_path=save_path,
                    title=GROUP_TITLES[group_name],
                    include_train=args.include_train,
                )
        return

    if args.group is not None:
        runs = GROUPS[args.group]
        title = GROUP_TITLES[args.group]
    elif args.runs:
        runs = args.runs
        title = "Selected Runs"
    else:
        runs = [path.parent.name for path in sorted(args.output_dir.glob("*/metrics.csv"))]
        title = "All Runs"

    plot_runs(
        output_dir=args.output_dir,
        runs=runs,
        metric=args.metric,
        save_path=args.save,
        title=title,
        include_train=args.include_train,
    )


def plot_runs(
    output_dir: Path,
    runs: list[str],
    metric: str,
    save_path: Path,
    title: str,
    include_train: bool,
) -> None:
    existing_runs = []
    for run in runs:
        path = output_dir / run / "metrics.csv"
        if path.exists():
            existing_runs.append(run)
        else:
            print(f"Skip missing metrics file: {path}")

    if not existing_runs:
        print(f"No metrics.csv files found for: {', '.join(runs)}")
        return

    plt.figure(figsize=(9, 5))
    for run in existing_runs:
        path = output_dir / run / "metrics.csv"
        df = pd.read_csv(path)
        label = LABELS.get(run, run)
        if include_train:
            plt.plot(df["epoch"], df[f"train_{metric}"], linestyle="--", alpha=0.45, label=f"{label} train")
        plt.plot(df["epoch"], df[f"val_{metric}"], linewidth=2, label=f"{label} val")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy" if metric == "acc" else "Loss")
    plt.title(f"Flowers102 {title} {metric.upper()} Curves")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
