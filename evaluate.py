"""Evaluate a saved ShapeNetPart checkpoint on validation or test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from pointseg.dataset import ShapeNetPartDataset
from pointseg.models import build_model
from pointseg.trainer import evaluate, load_checkpoint
from pointseg.utils import (
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
    seed_worker,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--num-points", type=int)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def read_checkpoint_config(path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint does not contain a valid config: {path}")
    return config


def build_checkpoint_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    config = read_checkpoint_config(checkpoint_path)
    model = build_model(
        str(config["model"]),
        input_dim=6 if bool(config["use_normals"]) else 3,
        width=int(config["width"]),
        dropout=float(config["dropout"]),
        knn_k=int(config["knn_k"]),
    ).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()
    return model, config


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config = build_checkpoint_model(args.checkpoint, device)
    seed = int(config["seed"])
    seed_everything(seed)
    data_root = args.data_root or Path(str(config["data_root"]))
    num_points = args.num_points or int(config["num_points"])
    dataset = ShapeNetPartDataset(
        data_root,
        args.split,
        num_points=num_points,
        use_normals=bool(config["use_normals"]),
        max_samples=args.max_samples,
        subset_seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        worker_init_fn=seed_worker,
        pin_memory=device.type == "cuda",
    )
    amp_dtype = resolve_amp_dtype(str(config.get("amp", "auto")), device)
    metrics = evaluate(model, loader, device, amp_dtype=amp_dtype)
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": args.split,
        "sample_count": len(dataset),
        "num_points": num_points,
        **metrics,
    }
    if args.output:
        write_json(args.output, result)
    summary = {key: value for key, value in result.items() if key != "per_category_iou"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
