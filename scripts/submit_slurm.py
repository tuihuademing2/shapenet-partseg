"""Print or submit one Slurm array job for each E1-E4 experiment."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

EXPERIMENTS = ("E1", "E2", "E3", "E4")


def nonempty_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_command(
    *,
    project_root: Path,
    config_list: Path,
    experiment: str,
    task_count: int,
    concurrency: int,
    time_limit: str,
    partition: str,
    conda_env: str | None,
    conda_sh: Path | None,
) -> list[str]:
    exported = [
        "ALL",
        f"CONFIG_LIST={config_list.resolve()}",
        f"PROJECT_ROOT={project_root.resolve()}",
    ]
    if conda_env:
        exported.append(f"CONDA_ENV={conda_env}")
    if conda_sh:
        exported.append(f"CONDA_SH={conda_sh.resolve()}")
    return [
        "sbatch",
        f"--job-name=partseg_{experiment}",
        f"--array=1-{task_count}%{min(concurrency, task_count)}",
        f"--time={time_limit}",
        f"--partition={partition}",
        f"--export={','.join(exported)}",
        str((project_root / "slurm/train_config_array.slurm").resolve()),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=Path("configs/ablation"))
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--time", default="08:00:00")
    parser.add_argument("--partition", default="GPUA800")
    parser.add_argument("--conda-env")
    parser.add_argument("--conda-sh", type=Path)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="actually call sbatch; without this flag commands are printed only",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.concurrency <= 0:
        raise ValueError("concurrency must be positive")
    project_root = Path(__file__).resolve().parents[1]
    config_root = (project_root / args.config_root).resolve()
    (project_root / "log").mkdir(exist_ok=True)

    for experiment in args.experiments:
        config_list = config_root / experiment / "config_list.txt"
        if not config_list.is_file():
            raise FileNotFoundError(f"Generate configs first; missing {config_list}")
        configs = nonempty_lines(config_list)
        if not configs:
            raise RuntimeError(f"No configs listed in {config_list}")
        command = build_command(
            project_root=project_root,
            config_list=config_list,
            experiment=experiment,
            task_count=len(configs),
            concurrency=args.concurrency,
            time_limit=args.time,
            partition=args.partition,
            conda_env=args.conda_env,
            conda_sh=args.conda_sh,
        )
        print(shlex.join(command))
        if args.submit:
            subprocess.run(command, cwd=project_root, env=os.environ.copy(), check=True)

    if not args.submit:
        print("Dry run only. Re-run with --submit after checking the commands.")


if __name__ == "__main__":
    main()
