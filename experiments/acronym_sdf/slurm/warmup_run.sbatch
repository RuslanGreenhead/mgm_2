#!/usr/bin/env bash
# Run a calibration segment or resume it as one full warmup job.
# Submit with sbatch resource flags and --export=ALL plus the variables below.
# WARMUP_MAX_STEPS and WARMUP_MIN_STEPS set the training horizon.
# WARMUP_RESUME=1 resumes WARMUP_OUT/latest.pt.
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

: "${MGM_PROJECT:?Set MGM_PROJECT to the ACRONYM checkout}"
: "${MGM_PYTHON:?Set MGM_PYTHON to the B200 Python executable}"
: "${ACRONYM_PYTHON_DEPS:?Set ACRONYM_PYTHON_DEPS to the grasp dependency overlay}"

ACRONYM_ROOT="${ACRONYM_ROOT:-$HOME/acronym}"
WARMUP_OUT="${WARMUP_OUT:-$ACRONYM_ROOT/sdf_runs/warmup_b200_2gpu}"
WARMUP_GPUS="${WARMUP_GPUS:-2}"
WARMUP_MAX_STEPS="${WARMUP_MAX_STEPS:-20000}"
WARMUP_MIN_STEPS="${WARMUP_MIN_STEPS:-5000}"
WARMUP_RESUME="${WARMUP_RESUME:-0}"

if [ "$WARMUP_GPUS" != 2 ] && [ "$WARMUP_GPUS" != 4 ]; then
  echo "WARMUP_GPUS must be 2 or 4" >&2
  exit 1
fi
if [ "$WARMUP_RESUME" != 0 ] && [ "$WARMUP_RESUME" != 1 ]; then
  echo "WARMUP_RESUME must be 0 or 1" >&2
  exit 1
fi
BATCH_PER_RANK=$((128 / WARMUP_GPUS))
MANIFEST="$ACRONYM_ROOT/sdf_prepared/manifest.json"
GRIPPER="$ACRONYM_ROOT/data/franka_gripper_collision_mesh.stl"
test -f "$MANIFEST"
test -f "$GRIPPER"
if [ "$WARMUP_RESUME" = 1 ]; then
  test -f "$WARMUP_OUT/latest.pt"
fi

cd "$MGM_PROJECT"
BASE_TORCH_VERSION=$(PYTHONPATH= "$MGM_PYTHON" -c 'import torch; print(torch.__version__)')
export PYTHONPATH="$MGM_PROJECT/src:$MGM_PROJECT:$ACRONYM_PYTHON_DEPS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
"$MGM_PYTHON" - "$BASE_TORCH_VERSION" "$WARMUP_GPUS" "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

import torch

assert torch.__version__ == sys.argv[1], "Dependency overlay changed Torch"
assert torch.cuda.is_available(), "PyTorch cannot use CUDA"
expected = int(sys.argv[2])
assert torch.cuda.device_count() == expected, f"Expected {expected} visible GPUs"
manifest = json.loads(Path(sys.argv[3]).read_text())
names = {item["id"].split("_")[0] for item in manifest["objects"]}
assert names == {"Mug", "Table"}, f"Expected Mug and Table, found {names}"
assert manifest["protocol"] == "within_object_heldout_pose"
print("Torch:", torch.__version__, "GPUs:", expected, "objects:", sorted(names), flush=True)
for index in range(expected):
    print(index, torch.cuda.get_device_name(index), flush=True)
PY

resume_args=()
if [ "$WARMUP_RESUME" = 1 ]; then
  resume_args+=(--resume)
fi
"$MGM_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$WARMUP_GPUS" \
  -m experiments.acronym_sdf.warmup \
  --manifest "$MANIFEST" --official-gripper "$GRIPPER" \
  --out "$WARMUP_OUT" --device auto --width 512 \
  --batch-per-rank "$BATCH_PER_RANK" \
  --max-steps "$WARMUP_MAX_STEPS" --min-steps "$WARMUP_MIN_STEPS" \
  --val-every 500 --snapshot-every 1000 --val-repeats 4 \
  --eval-samples 512 --collision-samples 100 --figure-draws 48 \
  "${resume_args[@]}"
