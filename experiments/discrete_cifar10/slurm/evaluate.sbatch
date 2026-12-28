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
PYTHONPATH=src:. "$HOME/cifar10/venv-b200/bin/python" -m experiments.discrete_cifar10.evaluate \
  --checkpoint "${CHECKPOINT:?set CHECKPOINT}" \
  --detector "${DETECTOR:?set DETECTOR}" \
  --reference "${REFERENCE:?set REFERENCE}" \
  --samples "${SAMPLES:-5000}" --seed "${SEED:-2024}"
