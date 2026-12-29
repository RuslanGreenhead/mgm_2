# SDF-conditioned grasp comparison

This experiment uses the pose frame and voxel SDF preprocessing of the released
RMF-MT grasp code. `rmf_mt_native` instantiates its `Lightning`/`VelocityNetwork`
and calls its released `compute_loss_pc` and `PCGrad` with the released AdamW
and one-cycle schedule. The author example scripts select `lsd` or `mf`; this
arm explicitly selects the released multi-task `pcgrad` branch.
The author source has two compatibility edits: removal of the SDF encoder's
unconditional `.cuda()` call and preservation of pose dtype in its random prior.
The evaluator uses the same held-out poses, pose frame, and metrics for all
methods. RMF-MT and RFM start from Haar rotations and unit Gaussian
translations; R-MGM starts from its fixed-noise EDM prior at sigma 2.5.
RFM uses the author velocity network and a flow-matching loss. R-MGM uses the
same four-block SDF encoder and a comparable width/depth pose MLP, with its
required denoiser/generator/critic output. The RMF-MT arm uses author model
and loss modules inside our matched-data training loop; it is not an unchanged
run of an author training script.

The old point-cloud `experiments/acronym` protocol is deprecated. Its
`rmf_mt` row is a local loss adaptation and must not be reported as the native
author grasp pipeline.

## Denoiser warmup for R-MGM

`warmup.py` trains the same EDM pose denoiser used to initialize the R-MGM
generator and critic. It reflects log-noise at `sigma_max=2.5`. One process
runs a local smoke; `torchrun` synchronizes gradients across four V100s with
DDP. `--batch-per-rank 32` gives a global batch of 128 on four ranks. Rank 0
validates on every held-out positive pose with four repeatable noise draws per
pose. The validation loss is computed with fixed random streams at each check.

The default ceiling is 20,000 optimizer updates. Every 500 updates the runner
records the mean training loss since the previous check and the held-out
denoising loss in `history.jsonl`. `latest.pt` contains optimizer and all-rank
RNG states for resume. `denoiser_best.pt` always contains the lowest observed
validation loss and can be passed directly to `run train --denoiser-init`.
After at least 5,000 updates, training stops when six validation checks pass
without a 0.5% improvement over the last significant improvement.

Every 1,000 updates, `step_XXXXXXX.pt` is kept. The snapshot folder contains
`val_metrics.json` with pose MMD, balanced 1-NN, nearest-reference errors,
Static proxy (%), Full collision (%), and held-out reference geometry. It also
contains Mug and Table PNG/PDF comparisons with true validation grasps on the
left and unfiltered generated grasps on the right. Sampling and view seeds
stay fixed across snapshots. All geometry checks use the official Franka mesh;
none measures physical grasp success.

Quick CPU smoke, from the repository root:

```bash
PYTHONPATH=src:. python -m experiments.acronym_sdf.warmup \
  --manifest acronym/sdf_prepared/manifest.json \
  --official-gripper acronym/data/franka_gripper_collision_mesh.stl \
  --out acronym/sdf_runs/warmup_smoke --device cpu \
  --width 32 --batch-per-rank 4 --max-steps 2 --min-steps 2 \
  --val-every 1 --snapshot-every 1 --val-repeats 1 \
  --eval-samples 8 --collision-samples 4 --figure-draws 8
```

For the full two-object warmup, rebuild the raw and SDF manifests on the
cluster: the local manifests contain absolute Mac paths. After obtaining a
single-node allocation with four V100s, run:

```bash
export PYTHONPATH=src:.
torchrun --standalone --nproc_per_node=4 -m experiments.acronym_sdf.warmup \
  --manifest "$HOME/acronym/sdf_prepared/manifest.json" \
  --official-gripper "$HOME/acronym/data/franka_gripper_collision_mesh.stl" \
  --out "$HOME/acronym/sdf_runs/warmup_full" \
  --width 512 --batch-per-rank 32 --max-steps 20000
```

Add `--resume` with the same configuration to continue from `latest.pt`;
`--max-steps` may be increased. This warmup uses validation poses only for
monitoring. Use the test split only after choosing the joint-training run.

## Two-object pilot

`slurm/rmgm_pilot.sbatch` runs the basic R-MGM arm from the completed EDM
`denoiser_best.pt`: 500 critic-only updates followed by 5,000 generator
updates, each paired with five critic updates. The critic alone receives 0.02
path noise. Step zero is the post-critic-warmup generator. With `--monitor`,
the runner evaluates fixed validation samples every 500 generator updates,
keeps `step_XXXXXXX.pt` and paired Mug/Table figures at those steps, and
updates `best_val_mmd.pt` by the mean Mug/Table validation MMD². `last.pt`
is the resumable checkpoint and `latest.pt` points to it. The full run may
resume the pilot with a larger `--iterations` limit; the R-MGM optimizer has
no horizon-dependent schedule.

Run from the repository root after installing the author's grasp dependencies
(`external/riemannian-meanflow-author/grasp/pyproject.toml`) and RoMa:

```bash
export PYTHONPATH=src:.
python -m experiments.acronym_sdf.run prepare \
  --manifest acronym/prepared/manifest.json --out acronym/sdf_prepared
python -m experiments.acronym_sdf.run train \
  --manifest acronym/sdf_prepared/manifest.json --method mgm \
  --iterations 2 --denoiser-steps 2 --critic-warmup 2 --batch 4 \
  --width 32 --out acronym/sdf_runs/smoke/mgm
python -m experiments.acronym_sdf.run evaluate \
  --manifest acronym/sdf_prepared/manifest.json \
  --checkpoint acronym/sdf_runs/smoke/mgm/last.pt \
  --out acronym/sdf_runs/smoke/mgm/val.json --split val \
  --official-gripper acronym/data/franka_gripper_collision_mesh.stl
```

Use the same train command for `mgm_ot_exact`, `mgm_ot_sinkhorn`, `rfm`, and
`rmf_mt_native`. For a common denoiser, first run MGM with `--warmup-only` and
then pass its `denoiser.pt` as `--denoiser-init` to all MGM pairing arms.
The default joint run has 1,000 denoiser, 500 critic-only, then 50,000 joint
updates with five critic updates per generator update. The critic alone gets
0.02 path perturbation. The denoiser samples EDM log-noise reflected at 2.5,
and both generator and critic inherit all its weights. The generator evaluates
the denoiser once at 2.5; the critic uses the unscaled manifold residual at
`0.002 + folded_time`.

The two objects support held-out poses of known meshes only. For the full
experiment, first prepare a matched object-held-out raw manifest with the
existing `rmgm.grasp.cli prepare`, then pass that manifest to this SDF prepare
step. Full-data preprocessing and memory use still need a cluster pilot before
the run is described as benchmark-ready.

## Matched-prior pilot (one seed, two or four GPUs)

`mgm_matched_prior` is a separate ablation. It draws the same Haar SO(3) and
unit-Gaussian translation prior as RFM and RMF-MT, then applies one
SDF-conditioned pose residual. Its critic is an independently initialized
SDF-conditioned tangent field. It has no denoising stage. The pilot retains
the current R-MGM path objective, 0.02 critic-only path noise, 500 critic-only
updates, and five critic updates per generator update. Two DDP ranks use
batch 64 each, or four ranks use batch 32 each, giving global batch 128.
The run makes 5,000 generator updates for
seed 0 and keeps validation metrics and Mug/Table figures every 500 updates.
It is not the legacy point-cloud architecture or a reproduction of its scores.

Submit `slurm/rmgm_matched_prior_pilot.sbatch` with `PILOT_GPUS=2` or `4` and
the matching `sbatch --gres=gpu:N` request. The V100 environment already has
the grasp dependencies; the B200 environment still uses its optional
`ACRONYM_PYTHON_DEPS` overlay. `PILOT_RESUME=1` resumes the same worker count
from `last.pt`. Validation uses the existing held-out poses;
the test split remains unused during pilot selection.

## Grasp proposal figures

`visualize.py` renders a two-row, three-column grid for one object: held-out
ACRONYM positive grasps, basic R-MGM, exact-OT R-MGM; native RMF-MT, one-step
RFM, and 50-step RFM. The reference panel uses the validation split by default;
`--reference-split test` selects the test split. These are poses with ACRONYM's
FleX `object_in_gripper` label equal to one. All model panels use the same
sampling seed, camera, and object-centred limits. Proposals are drawn without
feasibility filtering. Grippers are
open Franka outlines in the ACRONYM pose frame, with the same four components
as the official ACRONYM gripper marker. Short line pieces are ray-tested
against the object mesh from the chosen camera. Visible pieces are bright;
occluded pieces show faintly through the partly transparent object. Proposals
outside the common view remain in the sample and the figure records how many
have endpoints in the frame. The PNG, PDF, and JSON receipt share the output
basename.

```bash
PYTHONPATH=src:. python -m experiments.acronym_sdf.visualize \
  --manifest acronym/sdf_prepared/manifest.json \
  --runs-root acronym/sdf_runs/smoke --object mug \
  --out acronym/sdf_runs/figures/mug_six_methods.png \
  --draws 48 --reference-split val --azimuth -20
```

The mug angle shows its handle. Use `--object table --azimuth -58` and a
different output name for Table. Colors, line
width, transparency (including rear strokes), camera elevation/azimuth, and view scale are command-line
controls. These CPU smoke checkpoints have one joint update each, so their
figures check geometry and layout, not trained proposal quality.

For periodic monitoring of one method, pass its checkpoint instead of a runs
root. This produces two panels: held-out positive grasps on the left and
unfiltered proposals on the right. Keep the draw seed and camera fixed across
checkpoints so successive figures are comparable.

```bash
PYTHONPATH=src:. python -m experiments.acronym_sdf.visualize \
  --manifest acronym/sdf_prepared/manifest.json \
  --checkpoint acronym/sdf_runs/smoke/mgm/last.pt \
  --object mug --out acronym/sdf_runs/figures/mug_rmgm_pair.png \
  --draws 48 --reference-split val --azimuth -20
```

The evaluator reports the legacy-style thin-gripper static proxy and full
Franka mesh collision as percentages, along with the same values for held-out
positive grasps. Full collision requires `--official-gripper` to point to the
official collision mesh. These geometric checks do not measure physical grasp
success.
