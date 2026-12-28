#!/usr/bin/env bash
# One-GPU basic R-MGM pilot, initialized from the completed EDM warmup.
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

: "${MGM_PROJECT:?Set MGM_PROJECT to the ACRONYM checkout}"
: "${MGM_PYTHON:?Set MGM_PYTHON to the B200 Python executable}"
: "${ACRONYM_PYTHON_DEPS:?Set ACRONYM_PYTHON_DEPS to the grasp dependency overlay}"

ACRONYM_ROOT="${ACRONYM_ROOT:-$HOME/acronym}"
PILOT_OUT="${PILOT_OUT:-$ACRONYM_ROOT/sdf_runs/rmgm_basic_pilot_5k}"
PILOT_RESUME="${PILOT_RESUME:-0}"
MANIFEST="$ACRONYM_ROOT/sdf_prepared/manifest.json"
WARMUP="$ACRONYM_ROOT/sdf_runs/warmup_b200_2gpu/denoiser_best.pt"
GRIPPER="$ACRONYM_ROOT/data/franka_gripper_collision_mesh.stl"

test -f "$MANIFEST"
test -f "$WARMUP"
test -f "$GRIPPER"
if [ "$PILOT_RESUME" != 0 ] && [ "$PILOT_RESUME" != 1 ]; then
  echo "PILOT_RESUME must be 0 or 1" >&2
  exit 1
fi
if [ "$PILOT_RESUME" = 1 ]; then
  test -f "$PILOT_OUT/last.pt"
fi

cd "$MGM_PROJECT"
BASE_TORCH_VERSION=$(PYTHONPATH= "$MGM_PYTHON" -c 'import torch; print(torch.__version__)')
export PYTHONPATH="$MGM_PROJECT/src:$MGM_PROJECT:$ACRONYM_PYTHON_DEPS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
"$MGM_PYTHON" - "$BASE_TORCH_VERSION" <<'PY'
import sys
import torch

assert torch.__version__ == sys.argv[1], "Dependency overlay changed Torch"
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one visible GPU"
print("Torch:", torch.__version__, "GPU:", torch.cuda.get_device_name(0), flush=True)
PY

resume_args=()
if [ "$PILOT_RESUME" = 1 ]; then
  resume_args+=(--resume)
fi
"$MGM_PYTHON" -m experiments.acronym_sdf.run train \
  --manifest "$MANIFEST" --method mgm --denoiser-init "$WARMUP" \
  --out "$PILOT_OUT" --device cuda --seed 0 --width 512 --batch 128 \
  --iterations 5000 --critic-warmup 500 --critic-steps 5 --critic-noise 0.02 \
  --monitor --official-gripper "$GRIPPER" \
  --save-every 500 --val-every 500 --snapshot-every 500 \
  --eval-samples 512 --collision-samples 100 --figure-draws 48 \
  "${resume_args[@]}"
