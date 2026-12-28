#!/bin/bash
#SBATCH --job-name=cifar-discrete-denoise
#SBATCH --account=hpc-3058
#SBATCH --partition=gpu-b200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
cd "$HOME/mgm_2"
args=(--config "${CONFIG:-experiments/discrete_cifar10/configs/pilot.json}"
      --archive "$HOME/cifar10/raw/cifar-10-python.tar.gz"
      --out "$HOME/cifar10/discrete/warmup"
      --steps "${WARMUP_STEPS:?set WARMUP_STEPS}")
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
PYTHONPATH=src:. "$HOME/cifar10/venv-b200/bin/torchrun" --standalone --nproc_per_node=2 \
  -m experiments.discrete_cifar10.warmup "${args[@]}"
