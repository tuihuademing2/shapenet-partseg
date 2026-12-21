#!/bin/bash
#SBATCH --job-name=mask_sparse
#SBATCH --partition=GPUA800
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:1
#SBATCH --output=runs/logs/%x_%j.out
#SBATCH --error=runs/logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
[[ "$SLURM_CPUS_PER_TASK" == 7 && -s data/audit.json ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/runs/cache" TMPDIR="$PWD/runs/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
case "$1" in
    smoke) args=(--limit 64 --epochs 1) ;;
    train) args=(--epochs 10) ;;
    *) exit 2 ;;
esac
"$HOME/software/miniconda3/envs/meg2text/bin/python" -u -m masked_semantics.train_sparse \
    --points "$2" --out "runs/masked_sparse/${SLURM_JOB_ID}_$2" "${args[@]}"
