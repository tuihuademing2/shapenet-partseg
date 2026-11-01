"""Generate E1-E4 YAML configs and one Slurm config list per experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "E1": {"model": "pointnet", "use_normals": False, "description": "PointNet + XYZ"},
    "E2": {"model": "pointnet", "use_normals": True, "description": "PointNet + XYZ + Normal"},
    "E3": {"model": "localgeo", "use_normals": False, "description": "LocalGeoGate + XYZ"},
    "E4": {"model": "localgeo", "use_normals": True, "description": "LocalGeoGate + XYZ + Normal"},
}


def _project_relative(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def generate_configs(
    project_root: Path,
    config_root: Path,
    run_root: Path,
    data_root: Path,
    seeds: list[int],
    *,
    num_points: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    width: int,
    dropout: float,
    knn_k: int,
    workers: int,
    amp: str,
    device: str,
    patience: int,
    max_train_samples: int | None,
    max_val_samples: int | None,
) -> dict[str, list[Path]]:
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be non-empty and unique")

    generated: dict[str, list[Path]] = {}
    for experiment, definition in EXPERIMENTS.items():
        experiment_dir = config_root / experiment
        experiment_dir.mkdir(parents=True, exist_ok=True)
        config_paths: list[Path] = []
        for seed in seeds:
            config_path = experiment_dir / f"config_seed{seed}.yaml"
            config: dict[str, Any] = {
                "data_root": _project_relative(data_root, project_root),
                "run_dir": _project_relative(run_root / experiment / f"seed{seed}", project_root),
                "model": definition["model"],
                "use_normals": definition["use_normals"],
                "num_points": num_points,
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "width": width,
                "dropout": dropout,
                "knn_k": knn_k,
                "workers": workers,
                "seed": seed,
                "device": device,
                "amp": amp,
                "patience": patience,
                "max_train_samples": max_train_samples,
                "max_val_samples": max_val_samples,
                "resume": None,
            }
            with config_path.open("w", encoding="utf-8", newline="\n") as stream:
                yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
            config_paths.append(config_path)

        list_path = experiment_dir / "config_list.txt"
        lines = [_project_relative(path, project_root) for path in config_paths]
        list_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        generated[experiment] = config_paths

    manifest = {
        "experiments": EXPERIMENTS,
        "seeds": seeds,
        "config_root": _project_relative(config_root, project_root),
        "run_root": _project_relative(run_root, project_root),
        "data_root": _project_relative(data_root, project_root),
        "training": {
            "num_points": num_points,
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "width": width,
            "dropout": dropout,
            "knn_k": knn_k,
            "workers": workers,
            "amp": amp,
            "device": device,
            "patience": patience,
            "max_train_samples": max_train_samples,
            "max_val_samples": max_val_samples,
        },
    }
    config_root.mkdir(parents=True, exist_ok=True)
    with (config_root / "manifest.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("configs/ablation"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/ablation"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/shapenetcore_partanno_segmentation_benchmark_v0_normal"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--knn-k", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    generated = generate_configs(
        project_root,
        (project_root / args.config_root).resolve(),
        (project_root / args.run_root).resolve(),
        (project_root / args.data_root).resolve(),
        args.seeds,
        num_points=args.num_points,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        width=args.width,
        dropout=args.dropout,
        knn_k=args.knn_k,
        workers=args.workers,
        amp=args.amp,
        device=args.device,
        patience=args.patience,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    for experiment, paths in generated.items():
        print(f"{experiment}: generated {len(paths)} configs")
    print(f"Config root: {(project_root / args.config_root).resolve()}")


if __name__ == "__main__":
    main()
