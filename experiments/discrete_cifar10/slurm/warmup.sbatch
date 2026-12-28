#!/bin/bash
#SBATCH --job-name=cifar-discrete-denoise
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --account=hpc-3058
#SBATCH --partition=gpu-b200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
cd "$HOME/mgm_2"
CIFAR_PYTHON="${CIFAR_PYTHON:-$HOME/cifar10/venv-b200/bin/python}"
if [[ ! -x "$CIFAR_PYTHON" ]]; then
  echo "Missing Python environment: $CIFAR_PYTHON" >&2
  exit 1
fi
"$CIFAR_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("PyTorch", torch.__version__)'
nvidia-smi -L
args=(--config "${CONFIG:-experiments/discrete_cifar10/configs/pilot.json}"
      --archive "$HOME/cifar10/raw/cifar-10-python.tar.gz"
      --out "${OUT:-$HOME/cifar10/discrete/warmup}"
      --steps "${WARMUP_STEPS:?set WARMUP_STEPS}")
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
PYTHONPATH=src:. "$CIFAR_PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m experiments.discrete_cifar10.warmup "${args[@]}"
