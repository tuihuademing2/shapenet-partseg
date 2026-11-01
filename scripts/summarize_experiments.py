"""Summarize multi-seed E1-E4 runs and optionally evaluate the selected model."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate import build_checkpoint_model
from pointseg.dataset import ShapeNetPartDataset
from pointseg.trainer import evaluate
from pointseg.utils import resolve_amp_dtype, resolve_device, seed_worker, write_json
from scripts.generate_experiment_configs import EXPERIMENTS
from scripts.plot_history import read_history

COLORS = {"E1": "#0072B2", "E2": "#E69F00", "E3": "#009E73", "E4": "#CC79A7"}
LINESTYLES = {"E1": "-", "E2": "--", "E3": "-.", "E4": ":"}


def discover_runs(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for experiment in EXPERIMENTS:
        experiment_dir = run_root / experiment
        if not experiment_dir.is_dir():
            continue
        for run_dir in sorted(experiment_dir.glob("seed*")):
            history_path = run_dir / "history.csv"
            config_path = run_dir / "config.json"
            checkpoint_path = run_dir / "best.pt"
            if not (history_path.is_file() and config_path.is_file() and checkpoint_path.is_file()):
                continue
            history = read_history(history_path)
            best = max(history, key=lambda item: item["val_instance_miou"])
            config = json.loads(config_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "experiment": experiment,
                    "description": EXPERIMENTS[experiment]["description"],
                    "seed": int(config["seed"]),
                    "model": config["model"],
                    "use_normals": bool(config["use_normals"]),
                    "best_epoch": int(best["epoch"]),
                    "epochs_completed": len(history),
                    "val_instance_miou": best["val_instance_miou"],
                    "val_class_miou": best["val_class_miou"],
                    "total_train_seconds": sum(item["train_seconds"] for item in history),
                    "peak_gpu_memory_mb": max(
                        item.get("peak_gpu_memory_mb", 0.0) for item in history
                    ),
                    "checkpoint": str(checkpoint_path.resolve()),
                    "run_dir": str(run_dir.resolve()),
                }
            )
    return rows


def aggregate_runs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["experiment"]].append(row)
    aggregate: list[dict[str, Any]] = []
    for experiment in EXPERIMENTS:
        group = grouped.get(experiment, [])
        if not group:
            continue
        instance_values = [float(row["val_instance_miou"]) for row in group]
        class_values = [float(row["val_class_miou"]) for row in group]
        aggregate.append(
            {
                "experiment": experiment,
                "description": EXPERIMENTS[experiment]["description"],
                "seeds": len(group),
                "val_instance_miou_mean": statistics.fmean(instance_values),
                "val_instance_miou_std": statistics.stdev(instance_values) if len(group) > 1 else 0.0,
                "val_class_miou_mean": statistics.fmean(class_values),
                "val_class_miou_std": statistics.stdev(class_values) if len(group) > 1 else 0.0,
            }
        )
    return aggregate


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No completed experiment runs were found")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, aggregate: list[dict[str, Any]]) -> None:
    lines = [
        "# Ablation Summary",
        "",
        "Selection criterion: mean validation Instance mIoU across completed seeds.",
        "",
        "| Experiment | Configuration | Seeds | Instance mIoU | Class mIoU |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['experiment']} | {row['description']} | {row['seeds']} | "
            f"{row['val_instance_miou_mean']:.4f} +/- {row['val_instance_miou_std']:.4f} | "
            f"{row['val_class_miou_mean']:.4f} +/- {row['val_class_miou_std']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def plot_comparison(rows: list[dict[str, Any]], output_base: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, constrained_layout=True)
    for experiment in EXPERIMENTS:
        experiment_rows = [row for row in rows if row["experiment"] == experiment]
        if not experiment_rows:
            continue
        histories = [read_history(Path(row["run_dir"]) / "history.csv") for row in experiment_rows]
        common_epochs = min(len(history) for history in histories)
        histories = [history[:common_epochs] for history in histories]
        epochs = np.asarray([item["epoch"] for item in histories[0]])
        label = f"{experiment}: {EXPERIMENTS[experiment]['description']}"
        marker = "o" if common_epochs <= 20 else None
        val_loss = np.asarray([[item["val_loss"] for item in history] for history in histories])
        val_miou = np.asarray(
            [[item["val_instance_miou"] for item in history] for history in histories]
        )
        loss_mean, loss_std = val_loss.mean(axis=0), val_loss.std(axis=0, ddof=0)
        miou_mean, miou_std = val_miou.mean(axis=0), val_miou.std(axis=0, ddof=0)
        axes[0].plot(
            epochs,
            loss_mean,
            color=COLORS[experiment],
            linestyle=LINESTYLES[experiment],
            marker=marker,
            markersize=3,
            label=label,
        )
        if len(histories) > 1:
            axes[0].fill_between(
                epochs,
                loss_mean - loss_std,
                loss_mean + loss_std,
                color=COLORS[experiment],
                alpha=0.15,
                linewidth=0,
            )
        axes[1].plot(
            epochs,
            miou_mean,
            color=COLORS[experiment],
            linestyle=LINESTYLES[experiment],
            marker=marker,
            markersize=3,
            label=label,
        )
        if len(histories) > 1:
            axes[1].fill_between(
                epochs,
                np.clip(miou_mean - miou_std, 0.0, 1.0),
                np.clip(miou_mean + miou_std, 0.0, 1.0),
                color=COLORS[experiment],
                alpha=0.15,
                linewidth=0,
            )
    axes[0].set_ylabel("Validation loss")
    axes[1].set_ylabel("Validation Instance mIoU")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.0)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    for axis in axes:
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    if rows and all(int(row["epochs_completed"]) == 1 for row in rows):
        axes[1].set_xlim(0.5, 1.5)
        axes[1].set_xticks([1])
    output_base.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def evaluate_selected_runs(
    selected_experiment: str,
    selected_runs: list[dict[str, Any]],
    output_dir: Path,
    batch_size: int,
    workers: int,
    device_name: str,
    max_test_samples: int | None,
) -> None:
    device = resolve_device(device_name)
    test_runs: list[dict[str, Any]] = []
    per_category_values: dict[str, list[float]] = defaultdict(list)
    sample_count = 0
    for selected in sorted(selected_runs, key=lambda item: int(item["seed"])):
        checkpoint = Path(selected["checkpoint"])
        model, config = build_checkpoint_model(checkpoint, device)
        dataset = ShapeNetPartDataset(
            config["data_root"],
            "test",
            num_points=int(config["num_points"]),
            use_normals=bool(config["use_normals"]),
            subset_seed=int(config["seed"]),
            max_samples=max_test_samples,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            worker_init_fn=seed_worker,
            pin_memory=device.type == "cuda",
        )
        amp_dtype = resolve_amp_dtype(str(config.get("amp", "auto")), device)
        metrics = evaluate(model, loader, device, amp_dtype=amp_dtype)
        sample_count = len(dataset)
        test_runs.append(
            {
                "experiment": selected_experiment,
                "seed": int(selected["seed"]),
                "checkpoint": str(checkpoint),
                "sample_count": len(dataset),
                "test_loss": metrics["loss"],
                "test_instance_miou": metrics["instance_miou"],
                "test_class_miou": metrics["class_miou"],
            }
        )
        for category, value in metrics["per_category_iou"].items():
            if value is not None:
                per_category_values[category].append(float(value))

    instance_values = [float(row["test_instance_miou"]) for row in test_runs]
    class_values = [float(row["test_class_miou"]) for row in test_runs]
    result = {
        "selection": "highest mean validation Instance mIoU across seeds; all seeds tested",
        "selected_experiment": selected_experiment,
        "seed_count": len(test_runs),
        "sample_count_per_seed": sample_count,
        "test_instance_miou_mean": statistics.fmean(instance_values),
        "test_instance_miou_std": statistics.stdev(instance_values) if len(test_runs) > 1 else 0.0,
        "test_class_miou_mean": statistics.fmean(class_values),
        "test_class_miou_std": statistics.stdev(class_values) if len(test_runs) > 1 else 0.0,
        "runs": test_runs,
    }
    write_json(output_dir / "final_test_metrics.json", result)
    write_csv(output_dir / "test_run_metrics.csv", test_runs)
    category_rows = []
    for category, values in per_category_values.items():
        category_rows.append(
            {
                "category": category,
                "seed_count": len(values),
                "iou_mean": statistics.fmean(values),
                "iou_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
        )
    write_csv(
        output_dir / "per_category_iou.csv",
        category_rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("configs/ablation/manifest.json"))
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--max-test-samples",
        type=int,
        help="debug only; omit for the formal full test evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = discover_runs(args.run_root)
    manifest = None
    expected = None
    if args.manifest.is_file():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        expected = {
            (experiment, int(seed))
            for experiment in manifest["experiments"]
            for seed in manifest["seeds"]
        }
        rows = [
            row
            for row in rows
            if (str(row["experiment"]), int(row["seed"])) in expected
        ]
    aggregate = aggregate_runs(rows)
    found = {row["experiment"] for row in aggregate}
    missing = set(EXPERIMENTS) - found
    if args.require_complete and missing:
        raise RuntimeError(f"Missing completed experiments: {sorted(missing)}")
    if args.require_complete and expected is not None:
        completed = {(str(row["experiment"]), int(row["seed"])) for row in rows}
        missing_runs = expected - completed
        if missing_runs:
            labels = [f"{experiment}/seed{seed}" for experiment, seed in sorted(missing_runs)]
            raise RuntimeError(f"Missing completed runs required by manifest: {labels}")
    if not rows:
        raise RuntimeError(f"No completed runs found under {args.run_root}")

    write_csv(args.output_dir / "experiment_runs.csv", rows)
    write_csv(args.output_dir / "experiment_summary.csv", aggregate)
    write_markdown(args.output_dir / "experiment_summary.md", aggregate)
    plot_comparison(rows, args.output_dir / "figures/ablation_training_curves")

    selected_experiment = max(aggregate, key=lambda item: item["val_instance_miou_mean"])
    selected_runs = [row for row in rows if row["experiment"] == selected_experiment["experiment"]]
    selection = {"aggregate": selected_experiment, "selected_runs": selected_runs}
    write_json(args.output_dir / "selected_model.json", selection)
    if args.evaluate_test:
        evaluate_selected_runs(
            str(selected_experiment["experiment"]),
            selected_runs,
            args.output_dir,
            args.batch_size,
            args.workers,
            args.device,
            args.max_test_samples,
        )

    print(f"Summarized {len(rows)} runs across {len(aggregate)} experiments")
    print(
        f"Selected {selected_experiment['experiment']} from validation means across "
        f"{len(selected_runs)} seed(s); test_evaluated={args.evaluate_test}"
    )


if __name__ == "__main__":
    main()
