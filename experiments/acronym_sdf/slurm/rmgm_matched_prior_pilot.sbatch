#!/usr/bin/env bash
# One-seed DDP pilot with the RFM pose prior and no denoising warmup.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:2
#SBATCH --time=04:00:00
#SBATCH --job-name=acronym-prior

set -euo pipefail

: "${MGM_PROJECT:?Set MGM_PROJECT to the ACRONYM checkout}"
: "${MGM_PYTHON:?Set MGM_PYTHON to the GPU Python executable}"

ACRONYM_ROOT="${ACRONYM_ROOT:-$HOME/acronym}"
PILOT_GPUS="${PILOT_GPUS:-2}"
PILOT_OUT="${PILOT_OUT:-$ACRONYM_ROOT/sdf_runs/rmgm_matched_prior_ddp${PILOT_GPUS}_seed0}"
PILOT_RESUME="${PILOT_RESUME:-0}"
MANIFEST="$ACRONYM_ROOT/sdf_prepared/manifest.json"
GRIPPER="$ACRONYM_ROOT/data/franka_gripper_collision_mesh.stl"

test -f "$MANIFEST"
test -f "$GRIPPER"
if [ "$PILOT_RESUME" != 0 ] && [ "$PILOT_RESUME" != 1 ]; then
  echo "PILOT_RESUME must be 0 or 1" >&2
  exit 1
fi
if [ "$PILOT_RESUME" = 1 ]; then
  test -f "$PILOT_OUT/last.pt"
fi
if [ "$PILOT_GPUS" != 2 ] && [ "$PILOT_GPUS" != 4 ]; then
  echo "PILOT_GPUS must be 2 or 4" >&2
  exit 1
fi
BATCH_PER_GPU=$((128 / PILOT_GPUS))

cd "$MGM_PROJECT"
BASE_TORCH_VERSION=$(PYTHONPATH= "$MGM_PYTHON" -c 'import torch; print(torch.__version__)')
export PYTHONPATH="$MGM_PROJECT/src:$MGM_PROJECT${ACRONYM_PYTHON_DEPS:+:$ACRONYM_PYTHON_DEPS}"
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
"$MGM_PYTHON" - "$BASE_TORCH_VERSION" "$PILOT_GPUS" <<'PY'
import sys
import torch

assert torch.__version__ == sys.argv[1], "Dependency overlay changed Torch"
assert torch.cuda.is_available() and torch.cuda.device_count() == int(sys.argv[2]), "Unexpected visible GPU count"
print("Torch:", torch.__version__, "GPUs:",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
PY

resume_args=()
if [ "$PILOT_RESUME" = 1 ]; then
  resume_args+=(--resume)
fi
"$MGM_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$PILOT_GPUS" \
  -m -- experiments.acronym_sdf.run train \
  --manifest "$MANIFEST" --method mgm_matched_prior \
  --out "$PILOT_OUT" --seed 0 --device cuda --width 512 --batch "$BATCH_PER_GPU" \
  --denoiser-steps 0 --iterations 5000 \
  --critic-warmup 500 --critic-steps 5 --critic-noise 0.02 \
  --monitor --official-gripper "$GRIPPER" \
  --save-every 500 --val-every 500 --snapshot-every 500 \
  --eval-samples 512 --collision-samples 100 --figure-draws 48 \
  "${resume_args[@]}"
