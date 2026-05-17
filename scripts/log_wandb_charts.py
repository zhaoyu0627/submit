from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_metrics import GROUPS, GROUP_TITLES, LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Log grouped Flowers102 curves to Weights & Biases.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--chart-dir", type=Path, default=Path("outputs/wandb_charts"))
    parser.add_argument("--project", type=str, default="flowers102-finetune")
    parser.add_argument("--run-name", type=str, default="flowers102-report-charts")
    parser.add_argument("--mode", choices=["offline", "online", "disabled"], default="offline")
    parser.add_argument("--include-train", action="store_true", help="Also include train curves in W&B and PNG charts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import wandb
    except ImportError as exc:
        raise SystemExit("wandb is not installed. Run: python -m pip install wandb") from exc

    image_dir = args.chart_dir / "images"
    args.chart_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    run = wandb.init(
        project=args.project,
        name=args.run_name,
        mode=args.mode,
        dir=str(args.chart_dir),
        config={
            "source_output_dir": str(args.output_dir),
            "groups": list(GROUPS.keys()),
            "include_train": args.include_train,
        },
    )

    logged = []
    for group_name, runs in GROUPS.items():
        for metric in ("acc", "loss"):
            chart_path = image_dir / f"{group_name}_{metric}.png"
            data = collect_group_data(args.output_dir, runs, metric, include_train=args.include_train)
            if data.empty:
                print(f"Skip empty group: {group_name} {metric}")
                continue

            save_matplotlib_chart(data, chart_path, group_name, metric)
            table = wandb.Table(dataframe=data)
            run.log(
                {
                    f"{group_name}/{metric}_table": table,
                    f"{group_name}/{metric}_line": wandb.plot.line_series(
                        xs=build_shared_xs(data),
                        ys=build_line_series(data),
                        keys=series_keys(data),
                        title=f"Flowers102 {GROUP_TITLES[group_name]} {metric.upper()}",
                        xname="epoch",
                    ),
                    f"{group_name}/{metric}_image": wandb.Image(str(chart_path)),
                }
            )
            logged.append(chart_path)
            print(f"Saved and logged: {chart_path}")

    summary_path = args.output_dir / "summary.csv"
    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        summary_out = args.chart_dir / "summary.csv"
        summary_df.to_csv(summary_out, index=False)
        summary_table = wandb.Table(dataframe=summary_df)
        run.log(
            {
                "summary/all_results": summary_table,
                "summary/test_acc_bar": wandb.plot.bar(
                    summary_table,
                    "experiment",
                    "test_acc",
                    title="Flowers102 Test Accuracy Summary",
                ),
            }
        )
        print(f"Copied summary: {summary_out}")

    manifest = args.chart_dir / "MANIFEST.txt"
    manifest.write_text("\n".join(str(path) for path in logged) + "\n", encoding="utf-8")
    run.finish()

    print(f"W&B chart directory: {args.chart_dir.resolve()}")
    print(f"PNG image directory: {image_dir.resolve()}")


def collect_group_data(output_dir: Path, runs: list[str], metric: str, include_train: bool) -> pd.DataFrame:
    rows = []
    for run in runs:
        metrics_path = output_dir / run / "metrics.csv"
        if not metrics_path.exists():
            print(f"Missing metrics file: {metrics_path}")
            continue
        df = pd.read_csv(metrics_path)
        label = LABELS.get(run, run)
        for _, row in df.iterrows():
            rows.append(
                {
                    "epoch": int(row["epoch"]),
                    "value": float(row[f"val_{metric}"]),
                    "series": f"{label} val",
                    "run": run,
                    "split": "val",
                    "metric": metric,
                }
            )
            if include_train:
                rows.append(
                    {
                        "epoch": int(row["epoch"]),
                        "value": float(row[f"train_{metric}"]),
                        "series": f"{label} train",
                        "run": run,
                        "split": "train",
                        "metric": metric,
                    }
                )
    return pd.DataFrame(rows)


def save_matplotlib_chart(data: pd.DataFrame, save_path: Path, group_name: str, metric: str) -> None:
    plt.figure(figsize=(9, 5))
    for series, series_df in data.groupby("series", sort=False):
        linestyle = "--" if series.endswith(" train") else "-"
        alpha = 0.45 if series.endswith(" train") else 0.95
        linewidth = 1.4 if series.endswith(" train") else 2.0
        plt.plot(
            series_df["epoch"],
            series_df["value"],
            label=series,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=linewidth,
        )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy" if metric == "acc" else "Loss")
    plt.title(f"Flowers102 {GROUP_TITLES[group_name]} {metric.upper()} Curves")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close()


def build_shared_xs(data: pd.DataFrame) -> list[int]:
    max_epoch = int(data["epoch"].max())
    return list(range(1, max_epoch + 1))


def series_keys(data: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(data["series"].tolist()))


def build_line_series(data: pd.DataFrame) -> list[list[float | None]]:
    xs = build_shared_xs(data)
    values = []
    for key in series_keys(data):
        series_df = data[data["series"] == key]
        epoch_to_value = dict(zip(series_df["epoch"], series_df["value"]))
        values.append([epoch_to_value.get(epoch) for epoch in xs])
    return values


if __name__ == "__main__":
    main()
