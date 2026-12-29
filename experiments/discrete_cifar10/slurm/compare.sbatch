#!/bin/bash
#SBATCH --job-name=cifar-discrete-compare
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
CIFAR_PYTHON="${CIFAR_PYTHON:-$HOME/mgm_2/.venv-zhores-b200/bin/python}"
if [[ ! -x "$CIFAR_PYTHON" ]]; then echo "Missing Python: $CIFAR_PYTHON" >&2; exit 1; fi
"$CIFAR_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
nvidia-smi -L
export OMP_NUM_THREADS=4
export DNNLIB_CACHE_DIR="$HOME/cifar10/cache"
args=(--repo "$HOME/mgm_2"
      --archive "$HOME/cifar10/raw/cifar-10-python.tar.gz"
      --warmup-root "$HOME/cifar10/discrete/warmup-b256"
      --config experiments/discrete_cifar10/configs/compare_b64.json
      --out "$HOME/cifar10/discrete/generation-compare"
      --pilot-steps "${PILOT_STEPS:-3000}"
      --samples "${FID_SAMPLES:-5000}")
if [[ -n "${DETECTOR:-}" ]]; then args+=(--detector "$DETECTOR"); fi
if [[ -n "${REFERENCE:-}" ]]; then args+=(--reference "$REFERENCE"); fi
PYTHONPATH=src:. "$CIFAR_PYTHON" -m experiments.discrete_cifar10.compare "${args[@]}"
