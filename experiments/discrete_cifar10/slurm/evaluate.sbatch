#!/bin/bash
#SBATCH --job-name=cifar-discrete-eval
#SBATCH --account=hpc-3058
#SBATCH --partition=gpu-b200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
cd "$HOME/mgm_2"
CIFAR_PYTHON="${CIFAR_PYTHON:-$HOME/cifar10/venv-b200/bin/python}"
if [[ ! -x "$CIFAR_PYTHON" ]]; then echo "Missing Python environment: $CIFAR_PYTHON" >&2; exit 1; fi
"$CIFAR_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
PYTHONPATH=src:. "$CIFAR_PYTHON" -m experiments.discrete_cifar10.evaluate \
  --checkpoint "${CHECKPOINT:?set CHECKPOINT}" \
  --detector "${DETECTOR:?set DETECTOR}" \
  --reference "${REFERENCE:?set REFERENCE}" \
  --samples "${SAMPLES:-5000}" --seed "${SEED:-2024}"
