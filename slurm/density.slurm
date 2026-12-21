#!/bin/bash
#SBATCH --job-name=partseg_density
#SBATCH --partition=GPUA800
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:1
#SBATCH --array=4
#SBATCH --output=runs/logs/%x_%A_%a.out
#SBATCH --error=runs/logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from shapenet-partseg}"
[[ -f density/training.py && -s data/audit.json ]] || exit 1
seed=42
case "${SLURM_ARRAY_TASK_ID:?}" in
    [0-4]) experiment="E$SLURM_ARRAY_TASK_ID" ;;
    5) experiment=E0; seed=7 ;;
    6) experiment=E4; seed=7 ;;
    7) experiment=E0; seed=2026 ;;
    8) experiment=E4; seed=2026 ;;
    9) experiment=E1; seed=7 ;;
    10) experiment=E2; seed=7 ;;
    11) experiment=E3; seed=7 ;;
    12) experiment=E1; seed=2026 ;;
    13) experiment=E2; seed=2026 ;;
    14) experiment=E3; seed=2026 ;;
    *) exit 2 ;;
esac
py="$HOME/software/miniconda3/envs/meg2text/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/runs/cache" TMPDIR="$PWD/runs/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
out="runs/density_train/${experiment}_s${seed}"
args=()
case "${MODE:?Specify smoke or train}" in
    smoke) out="runs/gpu_smoke/${SLURM_ARRAY_JOB_ID}_$experiment"
           args+=(--limit 72 --epochs 1) ;;
    train) if [[ -f "$out/last.pt" ]]; then args+=(--resume); fi ;;
    *) exit 2 ;;
esac
"$py" -u train.py --device cuda --density "$experiment" --out "$out" \
    --batch-size 24 --seed "$seed" --eval-seed 42 --workers 0 "${args[@]}"
if [[ "${MODE:?Specify smoke or train}" == train ]]; then
    "$py" -m density.validate "$out/best.pt" --device cuda > "$out/paired.json.tmp"
    mv "$out/paired.json.tmp" "$out/paired.json"
fi
