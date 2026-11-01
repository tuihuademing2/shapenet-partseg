"""Plot loss and validation mIoU curves from one training history."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import yaml

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"


def read_history(path: Path) -> list[dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training history not found: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows:
        raise RuntimeError(f"Training history is empty: {path}")
    return rows


def run_dir_from_config(path: Path) -> Path:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or "run_dir" not in config:
        raise ValueError(f"Config does not define run_dir: {path}")
    run_dir = Path(str(config["run_dir"]))
    return run_dir if run_dir.is_absolute() else Path.cwd() / run_dir


def plot_history(history_path: Path, output_base: Path, title: str | None = None) -> None:
    rows = read_history(history_path)
    epochs = [row["epoch"] for row in rows]
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 5.2),
        sharex=True,
        constrained_layout=True,
    )
    loss_axis, metric_axis = axes
    marker = "o" if len(rows) <= 20 else None
    loss_axis.plot(
        epochs,
        [row["train_loss"] for row in rows],
        color=BLUE,
        marker=marker,
        markersize=3,
        label="Train loss",
    )
    loss_axis.plot(
        epochs,
        [row["val_loss"] for row in rows],
        color=ORANGE,
        linestyle="--",
        marker="s" if marker else None,
        markersize=3,
        label="Validation loss",
    )
    loss_axis.set_ylabel("Cross-entropy loss")
    loss_axis.legend(frameon=False, ncol=2)

    metric_axis.plot(
        epochs,
        [row["val_instance_miou"] for row in rows],
        color=GREEN,
        marker=marker,
        markersize=3,
        label="Instance mIoU",
    )
    metric_axis.plot(
        epochs,
        [row["val_class_miou"] for row in rows],
        color=BLUE,
        linestyle="--",
        marker="s" if marker else None,
        markersize=3,
        label="Class mIoU",
    )
    metric_axis.set_xlabel("Epoch")
    metric_axis.set_ylabel("Validation mIoU")
    metric_axis.set_ylim(0.0, 1.0)
    metric_axis.legend(frameon=False, ncol=2)

    for axis in axes:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    if len(epochs) == 1:
        metric_axis.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
        metric_axis.set_xticks(epochs)
    if title:
        figure.suptitle(title)

    output_base.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_base.with_suffix(".png"), dpi=300)
    figure.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-base", type=Path)
    parser.add_argument("--title")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = run_dir_from_config(args.config) if args.config else args.run_dir
    output_base = args.output_base or run_dir / "training_curves"
    default_title = f"{run_dir.parent.name}/{run_dir.name}"
    plot_history(run_dir / "history.csv", output_base, args.title or default_title)
    print(f"Saved {output_base.with_suffix('.png')}")
    print(f"Saved {output_base.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
