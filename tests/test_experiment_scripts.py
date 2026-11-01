from pathlib import Path

import yaml

from scripts.generate_experiment_configs import EXPERIMENTS, generate_configs
from scripts.submit_slurm import build_command
from train import parse_args


def test_generated_configs_cover_four_experiments_and_seeds(tmp_path: Path) -> None:
    project_root = tmp_path
    generated = generate_configs(
        project_root,
        project_root / "configs",
        project_root / "runs",
        project_root / "data",
        [42, 43],
        num_points=1024,
        batch_size=24,
        epochs=100,
        learning_rate=1e-3,
        weight_decay=1e-4,
        width=64,
        dropout=0.3,
        knn_k=16,
        workers=6,
        amp="auto",
        device="cuda",
        patience=20,
        max_train_samples=None,
        max_val_samples=None,
    )
    assert set(generated) == set(EXPERIMENTS)
    assert all(len(paths) == 2 for paths in generated.values())
    e4 = yaml.safe_load((project_root / "configs/E4/config_seed42.yaml").read_text())
    assert e4["model"] == "localgeo"
    assert e4["use_normals"] is True
    assert e4["run_dir"] == "runs/E4/seed42"
    assert (project_root / "configs/E4/config_list.txt").read_text().splitlines() == [
        "configs/E4/config_seed42.yaml",
        "configs/E4/config_seed43.yaml",
    ]


def test_train_yaml_defaults_can_be_overridden_by_cli(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "run_dir": "runs/from-yaml",
                "model": "localgeo",
                "use_normals": True,
                "batch_size": 12,
                "seed": 7,
            }
        ),
        encoding="utf-8",
    )
    args = parse_args(["--config", str(config_path), "--batch-size", "4"])
    assert args.model == "localgeo"
    assert args.use_normals is True
    assert args.seed == 7
    assert args.batch_size == 4


def test_slurm_command_maps_each_config_line_to_one_task(tmp_path: Path) -> None:
    command = build_command(
        project_root=tmp_path,
        config_list=tmp_path / "config_list.txt",
        experiment="E1",
        task_count=10,
        concurrency=2,
        time_limit="08:00:00",
        partition="GPUA800",
        conda_env="pointseg",
        conda_sh=tmp_path / "conda.sh",
    )
    assert "--array=1-10%2" in command
    assert "--partition=GPUA800" in command
    export = next(value for value in command if value.startswith("--export="))
    assert "CONFIG_LIST=" in export
    assert "CONDA_ENV=pointseg" in export
