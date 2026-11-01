#!/bin/bash
#SBATCH --partition=GPUA800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=08:00:00
#SBATCH -o log/%x_%A_%a.out
#SBATCH -e log/%x_%A_%a.err

set -euo pipefail

: "${PROJECT_ROOT:?PROJECT_ROOT must be exported by submit_slurm.py}"
: "${CONFIG_LIST:?CONFIG_LIST must be exported by submit_slurm.py}"
: "${SLURM_ARRAY_TASK_ID:?This script must run as a Slurm array job}"

cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_SH:-}" ]]; then
  source "${CONDA_SH}"
fi
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "${CONDA_ENV}"
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}"

CONFIG_PATH="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${CONFIG_LIST}")"
if [[ -z "${CONFIG_PATH}" ]]; then
  echo "No config at line ${SLURM_ARRAY_TASK_ID} in ${CONFIG_LIST}" >&2
  exit 2
fi
if [[ "${CONFIG_PATH}" != /* ]]; then
  CONFIG_PATH="${PROJECT_ROOT}/${CONFIG_PATH}"
fi
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Config does not exist: ${CONFIG_PATH}" >&2
  exit 2
fi

echo "host=$(hostname)"
echo "job_id=${SLURM_JOB_ID:-unknown} array_job_id=${SLURM_ARRAY_JOB_ID:-unknown} task_id=${SLURM_ARRAY_TASK_ID}"
echo "project_root=${PROJECT_ROOT}"
echo "config=${CONFIG_PATH}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "cpus=${SLURM_CPUS_PER_TASK:-unset}"
nvidia-smi

python - <<'PY'
import torch
print(f"python_torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to start a formal training task")
print(f"gpu={torch.cuda.get_device_name(0)}")
print(f"bf16_supported={torch.cuda.is_bf16_supported()}")
PY

python scripts/download_data.py --check-only
python train.py --config "${CONFIG_PATH}"
python scripts/plot_history.py --config "${CONFIG_PATH}"
