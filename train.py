"""Train PointNet or LocalGeoGate-PointNet on ShapeNetPart."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pointseg.dataset import ShapeNetPartDataset
from pointseg.models import build_model
from pointseg.trainer import evaluate, load_checkpoint, save_checkpoint, train_one_epoch
from pointseg.utils import resolve_device, seed_everything, seed_worker, write_json

DEFAULT_DATA_ROOT = Path("data/shapenetcore_partanno_segmentation_benchmark_v0_normal")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("pointnet", "localgeo"), default="pointnet")
    parser.add_argument("--use-normals", action="store_true")
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--knn-k", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args).copy()
    config["data_root"] = str(args.data_root.resolve())
    config["run_dir"] = str(args.run_dir.resolve())
    config["resume"] = str(args.resume.resolve()) if args.resume else None
    config["device_resolved"] = str(device)
    config["python"] = platform.python_version()
    config["torch"] = str(torch.__version__)
    write_json(args.run_dir / "config.json", config)

    common = {
        "root": args.data_root,
        "num_points": args.num_points,
        "use_normals": args.use_normals,
        "subset_seed": args.seed,
    }
    train_dataset = ShapeNetPartDataset(
        split="train", max_samples=args.max_train_samples, **common
    )
    val_dataset = ShapeNetPartDataset(split="val", max_samples=args.max_val_samples, **common)
    generator = torch.Generator().manual_seed(args.seed)
    loader_common = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "worker_init_fn": seed_worker,
        "generator": generator,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_common)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_common)

    model = build_model(
        args.model,
        input_dim=6 if args.use_normals else 3,
        width=args.width,
        dropout=args.dropout,
        knn_k=args.knn_k,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch = 1
    best_instance_miou = float("-inf")
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_instance_miou = float(checkpoint["best_instance_miou"])

    fieldnames = [
        "epoch",
        "learning_rate",
        "train_loss",
        "train_seconds",
        "val_loss",
        "val_instance_miou",
        "val_class_miou",
        "val_observed_categories",
        "val_seconds",
    ]
    history_path = args.run_dir / "history.csv"
    write_header = not history_path.exists() or start_epoch == 1
    history_mode = "w" if write_header else "a"
    with history_path.open(history_mode, newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        print(
            f"device={device} model={args.model} train={len(train_dataset)} "
            f"val={len(val_dataset)} points={args.num_points}"
        )
        for epoch in range(start_epoch, args.epochs + 1):
            learning_rate = optimizer.param_groups[0]["lr"]
            train_metrics = train_one_epoch(model, train_loader, optimizer, device)
            val_metrics = evaluate(model, val_loader, device)
            scheduler.step()
            instance_miou = float(val_metrics["instance_miou"])
            row = {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_metrics["loss"],
                "train_seconds": train_metrics["seconds"],
                "val_loss": val_metrics["loss"],
                "val_instance_miou": instance_miou,
                "val_class_miou": val_metrics["class_miou"],
                "val_observed_categories": val_metrics["observed_categories"],
                "val_seconds": val_metrics["seconds"],
            }
            writer.writerow(row)
            history_file.flush()
            print(json.dumps(row, ensure_ascii=False))

            if instance_miou > best_instance_miou:
                best_instance_miou = instance_miou
                save_checkpoint(
                    args.run_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_instance_miou,
                    config,
                )
                write_json(args.run_dir / "best_metrics.json", val_metrics)
            save_checkpoint(
                args.run_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_instance_miou,
                config,
            )


if __name__ == "__main__":
    main()
