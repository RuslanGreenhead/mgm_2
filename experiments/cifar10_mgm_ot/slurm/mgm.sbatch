#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail
: "${MGM_PROJECT:?Set MGM_PROJECT to the mgm_2 checkout}"
: "${MGM_ROOT:?Set MGM_ROOT to the shared experiment directory}"
: "${MGM_PYTHON:?Set MGM_PYTHON to the absolute path to the MGM Python executable}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cd "$MGM_PROJECT"
nvidia-smi -L
"$MGM_PYTHON" -u experiments/cifar10_mgm_ot/run.py --root "$MGM_ROOT" "$@"
