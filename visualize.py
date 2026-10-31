"""Render ground truth, prediction, and error map for one ShapeNetPart sample."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from evaluate import build_checkpoint_model, read_checkpoint_config
from pointseg.constants import parts_for_category
from pointseg.dataset import ShapeNetPartDataset
from pointseg.utils import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--num-points", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _set_equal_axes(axis: plt.Axes, xyz: np.ndarray) -> None:
    extent = np.ptp(xyz, axis=0)
    extent[extent == 0] = 1.0
    axis.set_box_aspect(extent)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_zticks([])
    axis.set_axis_off()


def main() -> None:
    args = parse_args()
    config = read_checkpoint_config(args.checkpoint)
    device = resolve_device(args.device)
    seed = int(config["seed"])
    seed_everything(seed)
    model, _ = build_checkpoint_model(args.checkpoint, device)
    data_root = args.data_root or Path(str(config["data_root"]))
    num_points = args.num_points or int(config["num_points"])
    dataset = ShapeNetPartDataset(
        data_root,
        args.split,
        num_points=num_points,
        use_normals=bool(config["use_normals"]),
        subset_seed=seed,
    )
    if not 0 <= args.index < len(dataset):
        raise IndexError(f"index must be between 0 and {len(dataset) - 1}")
    sample = dataset[args.index]
    points = sample["points"].unsqueeze(0).to(device)
    category = sample["category_id"].unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model(points, category).argmax(dim=-1)[0].cpu().numpy()

    features = sample["points"].numpy()
    xyz = features[:, :3]
    target = sample["labels"].numpy()
    correct = prediction == target
    palette = np.asarray(
        [
            (0.000, 0.447, 0.698, 1.0),
            (0.902, 0.624, 0.000, 1.0),
            (0.000, 0.620, 0.451, 1.0),
            (0.800, 0.475, 0.655, 1.0),
            (0.337, 0.706, 0.914, 1.0),
            (0.835, 0.369, 0.000, 1.0),
            (0.941, 0.894, 0.259, 1.0),
            (0.000, 0.000, 0.000, 1.0),
        ]
    )
    target_colors = palette[target % len(palette)]
    prediction_colors = palette[prediction % len(palette)]
    error_colors = np.where(
        correct[:, None], [0.72, 0.72, 0.72, 1.0], [0.85, 0.12, 0.12, 1.0]
    )

    figure = plt.figure(figsize=(12, 4), constrained_layout=True)
    views = (
        ("Ground truth", target_colors),
        ("Prediction", prediction_colors),
        ("Error map", error_colors),
    )
    for index, (title, colors) in enumerate(views, start=1):
        axis = figure.add_subplot(1, 3, index, projection="3d")
        axis.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=5, depthshade=False)
        axis.set_title(title)
        axis.view_init(elev=20, azim=35)
        _set_equal_axes(axis, xyz)

    legal_parts = parts_for_category(int(sample["category_id"]))
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=6,
            markerfacecolor=palette[part % len(palette)],
            markeredgecolor="none",
            label=str(part),
        )
        for part in legal_parts
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        title="Global part label",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = str(sample["sample_id"]).replace("shape_data/", "").replace("/", "_")
    image_path = args.output_dir / f"{stem}.png"
    data_path = args.output_dir / f"{stem}.npz"
    figure.savefig(image_path, dpi=180)
    plt.close(figure)
    np.savez_compressed(
        data_path,
        points=features,
        category_id=int(sample["category_id"]),
        ground_truth=target,
        prediction=prediction,
        correct=correct,
        sample_id=str(sample["sample_id"]),
    )
    print(f"Saved {image_path}")
    print(f"Saved {data_path}")


if __name__ == "__main__":
    main()
