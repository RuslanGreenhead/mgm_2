# Conditional R-MGM on human promoters

This experiment uses the sorted FANTOM-CAT Level 3 Robust TSS table and GRCh38
genome and CAGE BigWigs distributed in [Zenodo 7943307](https://zenodo.org/records/7943307).
The archive stores the TSS table, genome, CAGE tracks, and Sei checkpoint as
gzip-compressed files; `download.py` extracts and decompresses inputs needed by
the loader and evaluator.
The first 100,000 TSS rows define the cohort. chr10 is validation; chr8/9 are
test; remaining chromosomes train. The archived table's first 100,000 rows
yield 88,570/3,933/7,497 records. RMF Appendix F.1 reports 88,470/3,933/7,497;
the 100-record train discrepancy should be reported alongside comparisons.
The official RMF loader applies a +1 genomic
offset for minus-strand TSSs, reverses and complements their DNA, reverses the
matched minus CAGE track, and zeros intervals from both supplied blacklists.
We prepare a 10-base flank on each side so train batches can shift sequence and
signal together by an integer from -10 through +10. Validation and test are
fixed at the centered crop.

The source BigWigs already contain the aggregate CAGE signal. Do not apply
another `log1p` transform. Unknown bases are represented by label 4 and map to
the uniform categorical point for training and Sei. K-mer windows containing
an unknown base are excluded and the count is reported in the manifest.

From the repository root, with the project virtual environment active:

```bash
PYTHONPATH=src python experiments/dna/download.py
PYTHONPATH=src python experiments/dna/prepare.py
PYTHONPATH=src python experiments/dna/train.py --config configs/dna/rmgm.json --output outputs/dna/seed0
PYTHONPATH=src python experiments/dna/train.py --config configs/dna/rmgm.json --output outputs/dna/seed0 --resume outputs/dna/seed0/last.pt
PYTHONPATH=src:. python experiments/dna/evaluate.py outputs/dna/seed0/best.pt --split test --output outputs/dna/seed0/test.json
PYTHONPATH=src:. python experiments/dna/summarize.py outputs/dna/seed{0,1,2} --output outputs/dna/three_seeds.json
```

All data paths can be outside the repository. For a cluster data directory,
pass `--data`, `--output`, and, when using Sei, `--sei-data-dir` explicitly.
For example:

```bash
PYTHONPATH=src python experiments/dna/train.py --config configs/dna/rmgm.json \
  --data /absolute/path/processed/promoters_rmf10 \
  --output /absolute/path/runs/rmgm/seed0 \
  --eval-sei --sei-data-dir /absolute/path/raw/promoter_design
```

If the full archive is downloaded manually, save it as `data/raw/data.tar.gz`
and run `PYTHONPATH=src python experiments/dna/download.py --extract-only`.
That command checks the published MD5 before extracting the promoter files.
The required preparation readers are listed in `requirements-prepare.txt`.
For the optional Sei metric, install its small dependency list. On older HPC
systems, require wheels to avoid building pandas or scipy from source:

```bash
python -m pip install --only-binary=:all: -r experiments/dna/requirements-sei.txt
```

The vendored Sei evaluator implements Selene's 1D mean-mode strand averaging
locally, so it does not import Selene's training and genome dependencies. Run a
small GPU Sei forward on the target cluster before relying on that metric in a
full training run.

For a short local test after preparation, use `--max-steps 3` and a smaller
configuration. The default 20-block networks are intended for a GPU. Add
`--eval-sei` only after the PyTorch Sei checkpoint and `target.sei.names` are
available in `sei_data_dir`. `--test` evaluates the selected checkpoint on chr8/9.

## Optional EDM-style denoising initialization

The original Gaussian and spherical warmups remain in `warmup_generator.py`.
The separate `warmup_edm.py` path trains a CAGE-conditional denoiser on
`x + sigma * noise`, with EDM input/output scaling, loss weighting, and MGM's
reflected log-normal noise distribution capped at `sigma=2.5`. Its raw output
is Euclidean; the one-step generator maps it to the positive nucleotide sphere
with a smooth positive projection. The generator always evaluates the denoiser
at `sigma=2.5`, so its public `G(noise, signal)` API does not change. The critic
reuses all denoiser weights and predicts the tangent projection of
`D(point, time+0.002, signal)-point`. This is a DNA adaptation of the MGM
handoff, not the unchanged EDM image architecture.

Use `configs/dna/rmgm_b128_edm_warmup_pilot.json` for both stages. The warmup
stores `history.jsonl`, `run.json`, a resumable `last.pt`, and immutable
`denoiser_5000.pt`, `denoiser_20000.pt`, and `denoiser_50000.pt` milestones:

```bash
PYTHONPATH=src python experiments/dna/warmup_edm.py \
  --config configs/dna/rmgm_b128_edm_warmup_pilot.json \
  --data /path/to/promoters_rmf10 --output /path/to/edm-init \
  --steps 50000
PYTHONPATH=src python experiments/dna/train.py \
  --config configs/dna/rmgm_b128_edm_warmup_pilot.json \
  --data /path/to/promoters_rmf10 --output /path/to/edm-rmgm \
  --edm-denoiser-init /path/to/edm-init/denoiser_5000.pt
```

To continue denoising from a checkpoint, pass `--resume /path/to/edm-init/last.pt`
and a larger total `--steps`. Keep the generator type and sigma parameters
unchanged when resuming R-MGM. Uninitialized R-MGM runs still use the original
generator and critic unless their config explicitly sets `generator_type=edm`.
For multi-GPU warmup, launch this script with `torchrun`; `batch_size` remains
the global batch and must divide the rank count. Validation and checkpoint
writing occur on rank zero. A resumed warmup must use the same rank count.
Sei uses a separate evaluation batch size of one by default to fit alongside
the R-MGM networks on 11 GB GPUs. A runner smoke test may use
`--max-valid-examples 32`; omit that flag for a full validation run.

The metric code computes pooled six-mer Pearson correlation and the vendored
KGDM Sei evaluator's paired H3K4me3 mean squared error. The latter pads each
1024-base sequence to 4096 bases with 0.25 and averages Sei's H3K4me3 outputs.
The selected checkpoint uses validation Sei MSE when `--eval-sei` is enabled,
otherwise validation six-mer correlation. Do not compare the two selection
rules as though they were the same published protocol.

The training objective is the maintained R-MGM hidden-flip objective. The critic
sees time `t` in [0, 0.5] and a path point at either `t` or `1-t`; it predicts a
product-manifold tangent velocity. The generator minimizes `2<f,a>-<f,f>`
through the frozen critic. Loss inner products use the unit-sphere metric,
averaged over bases and batch. Fisher-Rao distances are twice the product-
sphere distance; this uniform factor would scale both losses by four.

For the critic-only noise ablation, set `critic_noise_angle` in the configuration
(for example, `configs/dna/rmgm_b128_noisy_critic_pilot.json`). Each nucleotide's
clean critic path point receives a random unit tangent direction with angle
`critic_noise_angle * sqrt(4*t*(1-t))`. The perturbed point is folded into the
positive orthant so it remains a square-root probability; the clean path
velocity is parallel transported to that actual point. Generator observations
remain clean. This parameter is an angular scale in radians, not the Euclidean
Gaussian variance parameter used in the original MGM image experiments.

An exploratory generator initialization is available through
`warmup_generator.py --steps 1000`, followed by `train.py --generator-init
PATH/generator_warmup.pt`. It trains the same conditional generator to map
tangent-perturbed real promoters and their CAGE profiles back to the real
sequence with a positionwise squared chordal loss. The regular generator
optimizer starts fresh, and the EMA is initialized from the warmup weights.
Warmup inputs differ from the Gaussian latent used at generation time; this
adaptation must be compared against a no-warmup run for both quality and
sequence diversity before it becomes the default protocol.

### Batch-128 pilot with denoiser initialization

The pilot trains one denoiser on Gaussian-corrupted sequence inputs and their
matching CAGE profiles. Some inputs are pure Gaussian draws, matching the
generator's input distribution. The denoiser saves weights at step 1,000 and
at the final step. It measures reconstruction error on up to 512 fixed
validation examples at noise fractions 0.25, 0.75, and 1.0.

Use the setup below in both Slurm jobs and submit the pilot with an `afterok`
dependency on the denoising job.

```bash
cd "$HOME/mgm_2"
export PYTHONPATH="$PWD/src:$PWD"
PYTHON="$PWD/.venv-zhores-b200/bin/python"
FANTOM="$HOME/fantom"
RUN="$FANTOM/runs/rmgm/seed0_b128_warm5000"
CONFIG=configs/dna/rmgm_b128_warmup_pilot.json
```

```bash
# Denoising job
"$PYTHON" -u experiments/dna/warmup_generator.py --mode gaussian --steps 5000 \
  --config "$CONFIG" --data "$FANTOM/processed/promoters_rmf10" --output "$RUN/init"
```

```bash
# R-MGM pilot job
"$PYTHON" -u experiments/dna/train.py --config "$CONFIG" \
  --data "$FANTOM/processed/promoters_rmf10" --output "$RUN" \
  --denoiser-init "$RUN/init/denoiser_5000.pt" --device cuda --eval-sei \
  --sei-data-dir "$FANTOM/raw/promoter_design"
```

The generator and its EMA inherit the full denoiser. The critic inherits the
shared input filters and residual blocks. Its time input weights start at zero,
and it keeps a fresh output head. Both optimizers start fresh. In the R-MGM
history, `valid_initial` at step zero records the initial validation metrics.
The subsequent `valid` entries determine the best checkpoints.

For a local smoke test, copy the config to a temporary directory and set
`width` and `critic_width` to 8, `blocks` to 1, `batch_size` to 4, and
`critic_warmup` and `critic_steps` to 1. Use your local Python environment,
prepared data path, a fresh output directory, and `--device cpu` for both
commands. Use `--steps 2 --valid-examples 8` for denoising and pass
`denoiser_2.pt`, `--max-steps 2`, and `--max-valid-examples 8` to the pilot.
Omit `--eval-sei` for this quick CPU check.

Use `--seed 0`, `--seed 1`, and `--seed 2` with distinct output directories for
the three full runs. The runner uses plain PyTorch and JSON configuration, so the same command can
be placed in a Slurm job once cluster paths, GPU limits, and environment modules
are known. It writes `best.pt`, `last.pt`, `history.jsonl`, `run.json`, and
optionally `test.json` under the selected output directory.
