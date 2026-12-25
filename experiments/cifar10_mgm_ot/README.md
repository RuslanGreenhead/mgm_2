# CIFAR-10 MGM with minibatch optimal transport

This experiment reproduces the authors' unconditional CIFAR-10 recipe and
compares independent, exact OT and entropic OT pairing. The official source
revision is recorded in `upstream.rev`. Reported FIDs are reference values
from the paper. Each local replication must measure its own FID.

| Recipe | Critic updates per generator update | Pairing | Published reference |
| --- | ---: | --- | ---: |
| `author-1to1` | 1 | Independent | 2.27 (Table 2) |
| `author-2to1` | 2 | Independent | 1.99 (Appendix D.2) |
| `exact-1to1` | 1 | Minimum-cost assignment | |
| `exact-2to1` | 2 | Minimum-cost assignment | |
| `sinkhorn-1to1` | 1 | Balanced entropic plan, sampled by row | |
| `sinkhorn-2to1` | 2 | Balanced entropic plan, sampled by row | |

All full training recipes use the author's DDPM++ preset, 20 Mimg of MGM
training (78,125 generator updates), global batch 256, the linear interpolant,
critic-only stochasticity with coefficient 0.01, Adam with learning rate
1e-5 and betas (0, 0.999), and EMA decay 0.999. The default MGM seed is the
authors' published script seed, 565548478. The baseline and coupling runs
start from the same 50 Mimg denoiser. The pinned upstream warmup uses global
batch **512** and seed **0**, approximately 97,657 updates to reach 50 Mimg.
The release provides a warmup recipe. Bring a trusted author warmup snapshot
if one is available or generate it locally with the command below.

## Setup and smoke checks

From the `mgm_2` checkout on the login node:

```bash
export MGM_PROJECT="$HOME/mgm_2"
export MGM_ROOT="$HOME/cifar10_mgm_ot"
cd "$MGM_PROJECT"
bash experiments/cifar10_mgm_ot/setup.sh
uv sync --locked --project external/mgm-author
export MGM_PYTHON="$MGM_PROJECT/external/mgm-author/.venv/bin/python"
export MGM_JOB="$MGM_PROJECT/experiments/cifar10_mgm_ot/slurm/mgm.sbatch"
```

The setup script keeps the clean code under `external/mgm-author` and installs
the pairing patch and solver into `external/mgm-author-ot`. Both directories
are local checkouts. Use a separate environment with a CUDA wheel that supports
the allocated GPU if the lockfile's wheel does not support it. The upstream
lockfile pins PyTorch 2.6.0. The cluster's B200 and V100 setups use different
wheels, so check CUDA execution in the selected MGM environment on the target
partition. Record the wheel and GPU model with the results.

Download the [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)
on an internet-connected node. Run preparation there so the shared cache
contains the original FID reference and Inception detector before submission.

```bash
"$MGM_PYTHON" experiments/cifar10_mgm_ot/run.py --root "$MGM_ROOT" \
  prepare --archive "$HOME/downloads/cifar-10-python.tar.gz"
mkdir -p "$MGM_ROOT/logs"
```

The following commands use the cluster's B200 partition as an example.
Run the three smoke recipes first. They each execute four MGM iterations at
global batch 256 and skip FID. In the absence of the warmup snapshot they use
random initialization. Add `--checkpoint /absolute/path/to/snapshot.pkl` to
exercise a specific denoiser. The full global-batch OT implementation requires
one forward pass per rank and rejects gradient accumulation in OT modes.
A successful smoke run checks that the intended per-GPU batch fits.

```bash
for recipe in author-1to1 exact-1to1 sinkhorn-1to1; do
  sbatch -A hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 00:30:00 \
    -J "mgm-smoke-$recipe" -o "$MGM_ROOT/logs/mgm-smoke-$recipe-%j.out" \
    "$MGM_JOB" train "$recipe" --gpus 2 --smoke
done
```

## Warmup and full comparison

### Benchmark denoising on two B200s

Use a B200-compatible MGM environment. On Zhores, the existing B200 Python
can create a separate environment for this experiment.

```bash
mkdir -p "$MGM_ROOT"
"$HOME/mgm_2/.venv-zhores-b200/bin/python" -m venv "$MGM_ROOT/venv-b200"
export MGM_PYTHON="$MGM_ROOT/venv-b200/bin/python"
"$MGM_PYTHON" -m pip install 'torch==2.7.1+cu128' \
  --index-url https://download.pytorch.org/whl/cu128
"$MGM_PYTHON" - <<'PY'
import os
from pathlib import Path
import subprocess
import sys
import tomllib

project = Path(os.environ["MGM_PROJECT"]) / "external/mgm-author/pyproject.toml"
dependencies = tomllib.loads(project.read_text())["project"]["dependencies"]
subprocess.run([sys.executable, "-m", "pip", "install", *dependencies], check=True)
PY
```

After dataset preparation, run 63 denoising updates with the authors' global
batch of 512. Each rank accumulates four microbatches of 64 before its
optimizer update. The benchmark reports steady update time between steps 10
and 63, peak allocated memory, and a projection for 50 million presentations
before queue time and checkpoint overhead. It stores its short-run snapshot
under `$MGM_ROOT/warmup-benchmarks/`.

```bash
sbatch -A hpc-3058 -p gpu-b200 -c 8 --mem=64G --gres=gpu:2 -t 00:45:00 \
  -J mgm-warmup-bench2 -o "$MGM_ROOT/logs/mgm-warmup-bench2-%j.out" \
  "$MGM_JOB" warmup-benchmark --batch-gpu 64
```

If the benchmark fits and the projected runtime suits the queue, the full
two-GPU command uses `warmup --gpus 2 --batch-gpu 64`. This retains the global
batch, optimizer, denoising objective, and schedule. It uses a different rank
and accumulation layout from the authors' eight-GPU run.

### Time denoising, exact OT, and Sinkhorn in one allocation

After preparing CIFAR-10 and the FID cache, submit the following job on two
B200s. It uses one node throughout. Each training stage processes 100 kimg,
about two passes through CIFAR-10. Both OT runs use the same short denoiser
snapshot and the main 1:1 update ratio. The denoiser uses global batch 512 and
microbatch 64 per GPU. Every MGM update uses global batch 256, with 128 images
per GPU and one global coupling for each critic and generator update.

```bash
sbatch -A hpc-3058 -p gpu-b200 -c 8 --mem=64G --gres=gpu:2 -t 03:00:00 \
  -J mgm-ot-smoke2 -o "$MGM_ROOT/logs/mgm-ot-smoke2-%j.out" \
  "$MGM_JOB" smoke-suite
```

The log reports `warmup_benchmark`, one `mgm_training_benchmark` per OT
arm, and separately timed FID estimates from 4,096 generated images. These
smoke FID values use the upstream feature extractor and reference statistics.
Published scores use 50,000 generated images and a full training budget.
The output path is printed at startup under `$MGM_ROOT/smoke-suites/`.
Each training run saves its EMA snapshot, logs, and checkpoint there.

### Full warmup

Submit the authors' denoising stage once. Its final snapshot lives at
`$MGM_ROOT/warmup/network-snapshot-050000.pkl`.

```bash
sbatch -A hpc-3058 -p gpu-b200 -c 16 --mem=128G --gres=gpu:8 -t 2-00:00:00 \
  -J mgm-warmup -o "$MGM_ROOT/logs/mgm-warmup-%j.out" \
  "$MGM_JOB" warmup --gpus 8
```

After the warmup succeeds, run the three primary 1:1 recipes with the same
GPUs per run, seed, and warmup checkpoint. The 2:1 author recipe is available
for the appendix ablation. Use the smoke logs and upstream timings to set the
wall limit for the assigned hardware.

```bash
for recipe in author-1to1 exact-1to1 sinkhorn-1to1; do
  sbatch -A hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 4-00:00:00 \
    -J "mgm-$recipe" -o "$MGM_ROOT/logs/mgm-$recipe-%j.out" \
    "$MGM_JOB" train "$recipe" --gpus 2
done
```

Full baselines call the clean author's `train.py`. Full OT runs call the
patched copy. Append `--resume` to a warmup or full training command to use
its latest upstream training state. The upstream MGM states store weights and
optimizers, with the nominal position taken from the checkpoint's kimg name.
The upstream fields do not give an exact RNG replay across jobs.

Each full run writes to `$MGM_ROOT/runs/<recipe>-seed<seed>/`. Compare
`metric-fid50k_full.jsonl` at matched kimg and report the lowest measured FID
and the snapshot where it occurred. Use the original integrated FID evaluation
for all arms. To recompute FID-50K on a trusted EMA snapshot separately:

```bash
sbatch -A hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 02:00:00 \
  -J mgm-fid -o "$MGM_ROOT/logs/mgm-fid-%j.out" \
  "$MGM_JOB" fid --gpus 2 --network /absolute/path/to/network-snapshot.pkl
```

### Short exact-OT pilot

With an author checkpoint at `$MGM_ROOT/warmup/network-snapshot-050176.pkl`, a
0.75 Mimg run covers 15 training-set passes. Set a 25 kimg tick and ten ticks
between snapshots. The upstream early-snapshot schedule then evaluates FID-50K
and saves fixed-noise image grids at about 250, 500, and 750 kimg. State dumps
at the same intervals allow a job to resume. The final 50 k generated images
use the same upstream FID implementation as a full run.

```bash
sbatch -A hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 04:00:00 \
  -J mgm-exact-pilot -o "$MGM_ROOT/logs/mgm-exact-pilot-%j.out" \
  "$MGM_JOB" train exact-1to1 --gpus 2 \
  --checkpoint "$MGM_ROOT/warmup/network-snapshot-050176.pkl" \
  --duration-mimg 0.75 --tick-kimg 25 --snapshot-ticks 10 --state-dump-ticks 10
```

The author’s `stats.jsonl` and `metric-fid50k_full.jsonl` remain the source
records. The launcher automatically refreshes a plain-text `progress.log`
during training. Read its latest entries from a login terminal:

```bash
tail -n 20 "$MGM_ROOT/runs/exact-1to1-seed565548478/progress.log"
```

The `G passes` column divides kimg by 50 because CIFAR-10 has 50,000 training
images. `data Mimg` and `data passes` count all fresh dataset batches: one for
each critic update plus one for the generator update. At 2:1, 20 training Mimg
means 20 Mimg on the generator clock and about 60 Mimg drawn from the dataset.
FID is populated only at
completed snapshot evaluations. Loss columns contain each tick’s training
means, not held-out losses.

### Full OT runs and fixed-noise comparisons

The 0.75 Mimg pilot run directories already contain training states. Fresh
20 Mimg runs use `--run-label full` to keep their outputs separate. For an
author-cadence run, use 10 kimg ticks, snapshots every 50 ticks, and state
dumps every 500 ticks. The author's early-snapshot rule additionally evaluates
FID at ticks 10, 20, ..., 100 (roughly 100 to 1000 kimg). The previous full
runs used 50 kimg ticks, snapshots every ten ticks, and state dumps every
twenty ticks; they therefore lack those extra early FIDs. Both OT runs use the
same author checkpoint and seed, each on two B200 GPUs.

```bash
for recipe in exact-1to1 sinkhorn-1to1; do
  sbatch -A hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 1-00:00:00 \
    -J "mgm-$recipe-full" -o "$MGM_ROOT/logs/mgm-$recipe-full-%j.out" \
    "$MGM_JOB" train "$recipe" --gpus 2 --run-label full \
    --checkpoint "$MGM_ROOT/warmup/network-snapshot-050176.pkl" \
    --duration-mimg 20 --tick-kimg 10 --snapshot-ticks 50 --state-dump-ticks 500
done
```

The preview grids use one fixed Gaussian latent grid throughout a run. To show
six stages from initialization through the final snapshot, with the same eight
samples in each row:

```bash
python experiments/cifar10_mgm_ot/plot_sample_progress.py \
  "$MGM_ROOT/runs/exact-1to1-full-seed565548478" \
  --compare-run-dir "$MGM_ROOT/runs/sinkhorn-1to1-full-seed565548478" \
  --rows 8 --stages 6
```

For a four-stage pilot comparison, set `--stages 4` and use its existing run
directories. The plot script selects evenly spaced saved grids and writes a
PNG in the first run directory. Each sample has an exact-OT row immediately
above its Sinkhorn row, with matched latent inputs and training stages. Pass
`--indices 0,1,2,3,4,5` to choose specific tile positions, together with
`--rows 6`.

### Full two-to-one update-ratio comparison

The `author-2to1`, `exact-2to1`, and `sinkhorn-2to1` recipes keep the same
checkpoint, seed, global batch, noise, and FID schedule as the 1:1 runs. The
20 Mimg duration gives 78,125 generator updates and 156,250 critic updates.
The data loader draws about 60 Mimg in total (1,200 CIFAR-10 passes). This is
a matched generator-update budget, with roughly 50% more training steps than
1:1. Each run has its own output directory and requests two B200 GPUs.

```bash
export MGM_PROJECT="$HOME/mgm_2"
export MGM_ROOT="$HOME/cifar10"
export MGM_PYTHON="$MGM_PROJECT/.venv-zhores-b200/bin/python"
export MGM_JOB="$MGM_PROJECT/experiments/cifar10_mgm_ot/slurm/mgm.sbatch"
mkdir -p "$MGM_ROOT/logs"
for recipe in author-2to1 exact-2to1 sinkhorn-2to1; do
  sbatch --account=hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 1-00:00:00 \
    -J "mgm-$recipe-full" -o "$MGM_ROOT/logs/mgm-$recipe-full-%j.out" \
    "$MGM_JOB" train "$recipe" --gpus 2 --run-label full \
    --checkpoint "$MGM_ROOT/warmup/network-snapshot-050176.pkl" \
    --duration-mimg 20 --tick-kimg 10 --snapshot-ticks 50 --state-dump-ticks 500
done
```

The `progress.log` file in each run directory reports both the MGM kimg clock
and the total data drawn. The latter is derived from `training_options.json`;
neither clock deduplicates CIFAR images across repeated passes.

### Independent 2:1 seed-67 screen and extension

The seed-565548478 independent 2:1 run took 20:52:37 for 20 Mimg on two
B200s. A 12 Mimg screen is 60% of that training budget. Request 18 hours to
allow for the author's additional early FID evaluations and runtime variation.
Use a distinct run label and the author's default reporting cadence.

```bash
export MGM_PROJECT="$HOME/mgm_2"
export MGM_ROOT="$HOME/cifar10"
export MGM_PYTHON="$MGM_PROJECT/.venv-zhores-b200/bin/python"
export MGM_JOB="$MGM_PROJECT/experiments/cifar10_mgm_ot/slurm/mgm.sbatch"
mkdir -p "$MGM_ROOT/logs"
sbatch --account=hpc-3058 -p gpu-b200 -c 4 --mem=48G --gres=gpu:2 -t 18:00:00 \
  -J mgm-author-2to1-s67-12m -o "$MGM_ROOT/logs/mgm-author-2to1-s67-12m-%j.out" \
  "$MGM_JOB" train author-2to1 --gpus 2 --seed 67 --run-label pilot12m \
  --checkpoint "$MGM_ROOT/warmup/network-snapshot-050176.pkl" \
  --duration-mimg 12 --tick-kimg 10 --snapshot-ticks 50 --state-dump-ticks 500
```

The completed pilot saves `training-state-012000.pt`. To continue the same
run to 20 Mimg, repeat the command with `--duration-mimg 20 --resume`, keeping
all other training arguments and the run label unchanged. The launcher permits
only a duration increase and records the previous launch settings in
`launch-history.jsonl`. The upstream state contains networks and optimizers but
does not save RNG states, so this continuation is not an exact replay of an
uninterrupted 20 Mimg run.

## Pairing details

At each critic or generator optimizer update, the OT variants gather detached
generated and real images in rank order. Rank 0 solves the global minibatch
problem using mean squared pixel distance in the author's normalized input
space. Exact OT uses SciPy's assignment solver and keeps every real endpoint
once. Sinkhorn uses uniform row and column marginals, log-domain updates, and
a default epsilon of 0.05 in mean squared pixel units. It samples one target
per source row with a separate reproducible random stream. Some real images
can be selected more than once in a batch. The marginal is uniform in
expectation up to the solver tolerance.

Only the target index selection is detached. The generator loss still uses
its original differentiable output, and the upstream hidden flip and losses
operate on the paired endpoints. OT makes the endpoints dependent, so the
published independent-endpoint divergence theorem does not directly justify
this ablation.

References: [authors' source](https://github.com/daniil-shlenskii/mgm) and
[MGM paper, Table 2 and Appendices C/D](https://arxiv.org/pdf/2605.29920v3).
