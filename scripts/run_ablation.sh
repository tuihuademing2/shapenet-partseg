#!/usr/bin/env bash
set -euo pipefail

CONFIG_ROOT="${1:-configs/ablation}"

for experiment in E1 E2 E3 E4; do
  config_list="${CONFIG_ROOT}/${experiment}/config_list.txt"
  if [[ ! -f "${config_list}" ]]; then
    echo "Missing ${config_list}; run generate_experiment_configs.py first" >&2
    exit 2
  fi
  while IFS= read -r config_path; do
    [[ -z "${config_path}" ]] && continue
    echo "Running ${config_path}"
    python train.py --config "${config_path}"
    python scripts/plot_history.py --config "${config_path}"
  done < "${config_list}"
done
