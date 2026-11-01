"""Train PointNet or LocalGeoGate-PointNet on ShapeNetPart."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from pointseg.dataset import ShapeNetPartDataset
from pointseg.models import build_model
from pointseg.trainer import evaluate, load_checkpoint, save_checkpoint, train_one_epoch
from pointseg.utils import (
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
    seed_worker,
    write_json,
)

DEFAULT_DATA_ROOT = Path("data/shapenetcore_partanno_segmentation_benchmark_v0_normal")


CONFIG_KEYS = {
    "data_root",
    "run_dir",
    "model",
    "use_normals",
    "num_points",
    "batch_size",
    "epochs",
    "learning_rate",
    "weight_decay",
    "width",
    "dropout",
    "knn_k",
    "workers",
    "seed",
    "device",
    "amp",
    "patience",
    "max_train_samples",
    "max_val_samples",
    "resume",
}


def load_yaml_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Training config must be a YAML mapping: {path}")
    unknown = set(value) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    preliminary, _ = config_parser.parse_known_args(argv)
    defaults = load_yaml_config(preliminary.config) if preliminary.config else {}

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--model", choices=("pointnet", "localgeo"))
    parser.add_argument(
        "--use-normals", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--num-points", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--knn-k", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"))
    parser.add_argument("--patience", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--resume", type=Path)
    resolved_defaults: dict[str, Any] = dict(
        data_root=DEFAULT_DATA_ROOT,
        model="pointnet",
        use_normals=False,
        num_points=1024,
        batch_size=24,
        epochs=100,
        learning_rate=1e-3,
        weight_decay=1e-4,
        width=64,
        dropout=0.3,
        knn_k=16,
        workers=0,
        seed=42,
        device="auto",
        amp="auto",
        patience=20,
        max_train_samples=None,
        max_val_samples=None,
        resume=None,
    )
    resolved_defaults.update(defaults)
    parser.set_defaults(**resolved_defaults)
    args = parser.parse_args(argv)
    if args.run_dir is None:
        parser.error("--run-dir is required unless run_dir is provided by --config")
    return args


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.patience < 0:
        raise ValueError("epochs and batch_size must be positive; patience must be non-negative")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.amp, device)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args).copy()
    config["config"] = str(args.config.resolve()) if args.config else None
    config["data_root"] = str(args.data_root.resolve())
    config["run_dir"] = str(args.run_dir.resolve())
    config["resume"] = str(args.resume.resolve()) if args.resume else None
    config["device_resolved"] = str(device)
    config["python"] = platform.python_version()
    config["torch"] = str(torch.__version__)
    config["amp_resolved"] = str(amp_dtype).replace("torch.", "") if amp_dtype else "none"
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
    scaler_enabled = device.type == "cuda" and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler(device.type, enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    start_epoch = 1
    best_instance_miou = float("-inf")
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device)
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
        "peak_gpu_memory_mb",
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
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, device, amp_dtype=amp_dtype, scaler=scaler
            )
            val_metrics = evaluate(model, val_loader, device, amp_dtype=amp_dtype)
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
                "peak_gpu_memory_mb": (
                    torch.cuda.max_memory_allocated(device) / (1024**2)
                    if device.type == "cuda"
                    else 0.0
                ),
            }
            writer.writerow(row)
            history_file.flush()
            print(json.dumps(row, ensure_ascii=False))

            if instance_miou > best_instance_miou:
                best_instance_miou = instance_miou
                epochs_without_improvement = 0
                save_checkpoint(
                    args.run_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_instance_miou,
                    config,
                    scaler,
                )
                write_json(args.run_dir / "best_metrics.json", val_metrics)
            else:
                epochs_without_improvement += 1
            save_checkpoint(
                args.run_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_instance_miou,
                config,
                scaler,
            )
            if args.patience and epochs_without_improvement >= args.patience:
                print(
                    f"early_stop epoch={epoch} patience={args.patience} "
                    f"best_instance_miou={best_instance_miou:.6f}"
                )
                break


if __name__ == "__main__":
    main()
