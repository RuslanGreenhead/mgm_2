#!/bin/bash
#SBATCH --job-name=cifar-discrete-train
#SBATCH --account=hpc-3058
#SBATCH --partition=gpu-b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
cd "$HOME/mgm_2"
CIFAR_PYTHON="${CIFAR_PYTHON:-$HOME/cifar10/venv-b200/bin/python}"
if [[ ! -x "$CIFAR_PYTHON" ]]; then echo "Missing Python environment: $CIFAR_PYTHON" >&2; exit 1; fi
"$CIFAR_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
args=(--method "${METHOD:?set METHOD to rmgm or rwgf}"
      --config "${CONFIG:-experiments/discrete_cifar10/configs/pilot.json}"
      --archive "$HOME/cifar10/raw/cifar-10-python.tar.gz"
      --out "${OUT:?set OUT}" --steps "${STEPS:?set STEPS}")
if [[ -n "${DENOISER_INIT:-}" ]]; then args+=(--denoiser-init "$DENOISER_INIT"); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
PYTHONPATH=src:. "$CIFAR_PYTHON" -m experiments.discrete_cifar10.train "${args[@]}"
