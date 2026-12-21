#!/bin/bash
#SBATCH --job-name=partseg_masked
#SBATCH --partition=GPUA800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:1
#SBATCH --output=runs/logs/%x_%j.out
#SBATCH --error=runs/logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from shapenet-partseg}"
[[ -s masked_semantics/semantic.pt && -s data/audit.json ]]
py="$HOME/software/miniconda3/envs/meg2text/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/runs/cache" TMPDIR="$PWD/runs/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
out="runs/masked_train/${SLURM_JOB_ID:?}"
case "${MODE:?Specify smoke or train}" in
    smoke) args=(--limit 72 --epochs 1) ;;
    train) args=(--epochs 1) ;;
    *) exit 2 ;;
esac
"$py" -u -m masked_semantics.adapt --device cuda --out "$out" --noise "${NOISE:-0.05}" "${args[@]}"
