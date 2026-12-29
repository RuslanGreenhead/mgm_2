# Discrete CIFAR-10 R-MGM and matched R-WGF

The source is the official CIFAR-10 Python `.tar.gz`. The loader preserves raw
RGB bytes. A fixed 1,000-image subset of the training archive is reserved for
warmup validation; both methods train on the same remaining images. This pilot
setup is **not** a paper-faithful reproduction of R-WGF's global batch or DINO
features. The shared generator is a 128-base U-Net with a truncated logistic
head. The time-conditioned denoiser evaluates at `sigma_init` for one-step
generation; the critic is initialized from its backbone and predicts tangent
velocities with a trainable residual head.

Run local smoke tests with the repository's PyTorch environment:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.discrete_cifar10.warmup \
  --config experiments/discrete_cifar10/configs/smoke.json \
  --archive data/raw/cifar10/cifar-10-python.tar.gz --out /tmp/cifar-warmup --steps 1 --device cpu
PYTHONPATH=src:. .venv/bin/python -m experiments.discrete_cifar10.train \
  --method rmgm --config experiments/discrete_cifar10/configs/smoke.json \
  --archive data/raw/cifar10/cifar-10-python.tar.gz --out /tmp/cifar-rmgm \
  --denoiser-init /tmp/cifar-warmup/denoiser_0000001.pt --steps 1 --device cpu
PYTHONPATH=src:. .venv/bin/python -m experiments.discrete_cifar10.train \
  --method rwgf --config experiments/discrete_cifar10/configs/smoke.json \
  --archive data/raw/cifar10/cifar-10-python.tar.gz --out /tmp/cifar-rwgf --steps 1 --device cpu
```

For an HPC warmup, set `WARMUP_STEPS` and submit `slurm/warmup.sbatch` after
confirming the archive and Python environment. The default Python is
`$HOME/cifar10/venv-b200/bin/python`, following the earlier MGM/OT runbook;
set `CIFAR_PYTHON` to another CUDA-enabled Python if that environment is absent.
The Slurm scripts check the selected interpreter before starting. The warmup script
uses `torchrun` on two B200 GPUs; `batch_size` is **global** and is split between
the two ranks. `--resume` accepts `last.pt`; checkpoints contain model,
optimizer, per-rank RNG and exact update count. Resume with the same rank count.
Start with a short two-GPU smoke run before choosing the long warmup budget.
`configs/pilot_b128.json` tests global batch 128 (64 per GPU); use a separate
`OUT` directory for it. The first nominal training pass is 383 updates over
the 49,000-image training subset. A 20-update sizing run is enough to check
memory and step time before resuming to a longer budget.
`configs/pilot_b256.json` tests global batch 256 (128 per GPU), matching the
earlier Euclidean MGM joint-training batch. It needs 192 updates for one
nominal pass over the 49,000-image subset. Size it with 20 steps first.

The current warmup adds Gaussian noise to normalized 3-channel RGB values and
uses EDM preconditioning. It trains the categorical logistic head through an
additional likelihood term. This preserves the same generator architecture for
R-MGM and the matched R-WGF run, but is not the FANTOM DNA warmup's ambient
Gaussian corruption of square-root one-hot coordinates. That alternative needs
a separate input adapter and a downstream FID comparison before selecting a
full CIFAR warmup formulation.
Joint training uses `train.py --method rmgm --denoiser-init ...`; an otherwise
identical no-warmup run is the control. R-WGF uses `train.py --method rwgf`.

`evaluate.py` requires a pinned local TorchScript Inception detector and
training-set FID `.npz` with `mu` and `sigma`. It argmax decodes EMA samples.
It also accepts a warmup `denoiser_*.pt` checkpoint and evaluates its direct
one-step generator output at `sigma_init`. This warmup FID describes sample
quality before R-MGM training; use downstream R-MGM FID to select warmup length.
Use 5,000 fixed-seed draws for checkpoint selection and five *new* 50,000-draw
seeds for final FID and IS. Record the exact detector and reference checksums.
`sample_grid.py` makes checkpoint columns with the same selected image indices
as rows. FID and grid sampling use an independent NumPy PCG64 stream for each
`(seed, index)` pair, so an index from an evaluated panel can be regenerated
without depending on batch size. For example:

```bash
PYTHONPATH=src:. python -m experiments.discrete_cifar10.sample_grid \
  --checkpoints /path/to/denoiser_0002000.pt /path/to/denoiser_0004000.pt \
  --indices 0,7,42,105 --seed 2024 --out /path/to/warmup_grid.png \
  --save-images
```

The command also writes a JSON manifest with the seed, indices, and checkpoint
steps. These indices refer to **our discrete sampler**; they do not identify
tiles in the older continuous MGM/OT grids, which used a different generator.

## One-allocation generation screen

`slurm/compare.sbatch` requests two B200s under account `hpc-3058`. It makes
one warmup grid and 5k-sample FID/IS measurements at 1, 2, and 4 Mimg. It then
runs **three sequential** R-MGM pilots from scratch, 1 Mimg, and 4 Mimg, all
with the same 128-base generator, global batch 64, seed, 3,000 joint iterations,
and 500 critic-only steps. Finally it makes a joint grid and evaluates each
pilot's final EMA with the same 5k-sample FID/IS protocol. This is an early
screen (0.192 Mimg presented per joint pilot), not a full-budget comparison.

The job resolves MGM's retained Inception detector and CIFAR training-set FID
statistics through its existing `dnnlib` cache. `DETECTOR` and `REFERENCE`
environment variables may point to verified local copies. This reuses MGM's
feature extractor, real statistics, and FID formula; generated discrete RGB
bytes are argmax decoded, while MGM's continuous sampler has a different
decoder. The selection FIDs are therefore internally matched for discrete
methods, but warmup and Euclidean MGM budgets are distinct. The job records
asset hashes in `run.json` and writes metric JSONs plus fixed-index grids.
Each new R-MGM arm runs 20 GPU updates before continuing to the pilot target;
this checks memory and gradients inside the same allocation. The three pilots
still run sequentially and use both GPUs through DDP.
Rerunning the job resumes incomplete pilots from `last.pt` and skips completed
stages. All three pilots run within one allocation rather than three jobs.
On ZHORES, after the 4 Mimg warmup checkpoint exists, submit with:

```bash
mkdir -p "$HOME/cifar10/discrete/logs"
sbatch --output="$HOME/cifar10/discrete/logs/generation-compare-%j.out" \
  --export=ALL,CIFAR_PYTHON="$HOME/mgm_2/.venv-zhores-b200/bin/python" \
  experiments/discrete_cifar10/slurm/compare.sbatch
```

The output directory is `$HOME/cifar10/discrete/generation-compare/`. Its
`summary.json` contains six FID/IS rows; `warmup_grid.png` and
`joint_grid_step3000.png` show the same eight image indices across columns.
Only `hellinger` and `rgb` R-WGF features are enabled in the pilot config;
the `dino` feature requires a local frozen TorchScript DINOv2 extractor and
must be configured before a paper-faithful baseline run.
