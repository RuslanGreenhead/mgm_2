#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -euo pipefail

: "${MGM_PROJECT:?Set MGM_PROJECT to the mgm_2 checkout}"
: "${MGM_PYTHON:?Set MGM_PYTHON to the GPU compatible Python executable}"

ACRONYM_ROOT="${ACRONYM_ROOT:-$HOME/acronym}"
SMOKE_OUT="${SMOKE_OUT:-$ACRONYM_ROOT/sdf_runs/warmup_gpu_smoke}"
WARMUP_GPUS="${WARMUP_GPUS:-2}"
if [ "$WARMUP_GPUS" != 2 ] && [ "$WARMUP_GPUS" != 4 ]; then
  echo "WARMUP_GPUS must be 2 or 4" >&2
  exit 1
fi
BATCH_PER_RANK=$((128 / WARMUP_GPUS))
cd "$MGM_PROJECT"
BASE_TORCH_VERSION=$(PYTHONPATH= "$MGM_PYTHON" -c 'import torch; print(torch.__version__)')
export PYTHONPATH="$MGM_PROJECT/src:$MGM_PROJECT${ACRONYM_PYTHON_DEPS:+:$ACRONYM_PYTHON_DEPS}"
"$MGM_PYTHON" - "$BASE_TORCH_VERSION" <<'PY'
import sys
import torch

assert torch.__version__ == sys.argv[1], (
    f"Dependency overlay changed Torch from {sys.argv[1]} to {torch.__version__}"
)
PY
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

nvidia-smi -L
"$MGM_PYTHON" - "$WARMUP_GPUS" <<'PY'
import sys
import torch
assert torch.cuda.is_available(), "PyTorch cannot use CUDA"
expected = int(sys.argv[1])
assert torch.cuda.device_count() == expected, f"Expected {expected} visible GPUs"
for index in range(expected):
    print(index, torch.cuda.get_device_name(index), flush=True)
PY

"$MGM_PYTHON" -m rmgm.grasp.cli prepare \
  --grasps-root "$ACRONYM_ROOT/data/examples/grasps" \
  --mesh-root "$ACRONYM_ROOT/data/examples" \
  --out "$ACRONYM_ROOT/prepared" \
  --protocol within_object_heldout_pose --smoke-only
"$MGM_PYTHON" - "$ACRONYM_ROOT/prepared" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
names = {item["category"] for item in manifest["objects"]}
if names != {"Mug", "Table"} or manifest["missing_asset_count"]:
    missing = json.loads((root / "missing_assets.json").read_text())
    raise ValueError(f"Expected both meshes and grasps; found {names}, missing: {missing}")
PY
"$MGM_PYTHON" -m experiments.acronym_sdf.run prepare \
  --manifest "$ACRONYM_ROOT/prepared/manifest.json" \
  --out "$ACRONYM_ROOT/sdf_prepared"
"$MGM_PYTHON" - "$ACRONYM_ROOT/sdf_prepared/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
names = {item["id"].split("_")[0] for item in manifest["objects"]}
assert names == {"Mug", "Table"}, f"Expected Mug and Table, found {names}"
assert manifest["protocol"] == "within_object_heldout_pose"
PY

"$MGM_PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$WARMUP_GPUS" \
  -m experiments.acronym_sdf.warmup \
  --manifest "$ACRONYM_ROOT/sdf_prepared/manifest.json" \
  --official-gripper "$ACRONYM_ROOT/data/franka_gripper_collision_mesh.stl" \
  --out "$SMOKE_OUT" --width 512 --batch-per-rank "$BATCH_PER_RANK" \
  --max-steps 2 --min-steps 2 --val-every 1 --snapshot-every 1 \
  --val-repeats 1 --eval-samples 8 --collision-samples 4 --figure-draws 8
