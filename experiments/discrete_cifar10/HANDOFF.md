# Discrete CIFAR-10 R-MGM: research handoff

This note is for a **new discrete CIFAR-10 R-MGM experiment**. The existing
`experiments/cifar10_mgm_ot/` experiment trains the original, Euclidean MGM
image model with independent/exact/Sinkhorn minibatch pairings. Its 50 Mimg
DDPM++ denoiser checkpoint and FID results are useful comparison context, but
they are not a warmup checkpoint for the proposed discrete model.

## Current state and data

- **No discrete CIFAR-10 training or denoising pipeline has been implemented in
  this checkout.** The current CIFAR code is the Euclidean MGM + OT extension.
- The planned representation treats each of the 3,072 RGB channel values in a
  32 × 32 image as a category in `{0, …, 255}`. Following the R-WGF setup, each
  category is a 256-way simplex, represented by square-root probabilities on
  the positive sphere with the Fisher–Rao geometry; decode via per-site argmax.
  See `final_paper_1/sections/planned_experiments.tex`. This is a *plan*, not
  implemented code.
- CIFAR-10 has 50,000 training and 10,000 test images. The raw Python archive
  was uploaded to the cluster's `$HOME/cifar10/raw/` area during the Euclidean
  MGM work; the prepared image zip used there is
  `$HOME/cifar10/cifar10-32x32.zip`. Verify the raw archive's exact filename and
  contents before writing a discrete loader. Do not assume the prepared zip is
  the best input for categorical training. Local raw-archive location also
  needs verification in the new chat.
- On ZHORES, the B200 jobs in this project used Slurm account `hpc-3058`
  (ZHORES-1), partition `gpu-b200`. Resource availability must be checked when
  launching a new job.

## FANTOM DNA warmup that should inform the adaptation

The **later EDM-style warmup**, rather than the earlier simplified Gaussian
warmup, is the relevant template. It lives on branch `codex/fantom-hpc`:

- `experiments/dna/warmup_edm.py`
- `src/rmgm/dna/networks.py` (`EDMGenerator`, `EDMCritic`)
- `src/rmgm/dna/method.py` (`initialize_from_edm`)
- `experiments/dna/train.py` (`--edm-denoiser-init`)
- `configs/dna/rmgm_b128_edm_warmup_pilot.json`
- `experiments/dna/README.md`, “Optional EDM-style denoising initialization”

The DNA targets are four-category one-hot vectors (unknown bases use the
uniform square-root vector). For each training example the warmup samples a
noise level from MGM's reflected log-normal distribution: sample
`log(sigma) ~ Normal(-1.2, 1.2²)` and reflect values above `log(2.5)`. It forms
`x_noisy = x_clean + sigma * epsilon`, and trains a noise-conditioned denoiser
`D(x_noisy, sigma, condition)` using EDM input/output preconditioning. With
`sigma_data = 0.5`, the weighted objective is

```text
mean_over_batch_and_sites [ ((sigma² + sigma_data²) / (sigma*sigma_data)²)
                            * ||D(x_clean + sigma*epsilon, sigma, condition)
                                 - x_clean||² ]
```

DNA uses the CAGE signal as a condition. **Discrete CIFAR generation is
unconditional**, so its denoiser should not include that signal.

The DNA warmup validates at fixed `sigma = 0.1, 1.0, 2.5` and saves resumable
state plus 5k, 20k, and 50k **optimizer-step** milestones. Its pilot used
global batch 128. These numbers are DNA pilot choices, not an established
optimal CIFAR warmup length. Compare downstream generation quality at several
warmup milestones; denoising error alone does not select the best `K`.

At the R-MGM handoff, the same denoiser weights initialize the generator, its
EMA, and the critic's internal denoiser; the generator and critic then train
with **fresh optimizers**. The generator takes Gaussian latent `z`, evaluates
`D(2.5*z, 2.5)`, and maps the ambient output to the positive sphere (DNA code:
smooth positive projection followed by normalization). The critic starts as
the tangent projection of `D(x, t + 0.002) - x` and is trained against the
R-MGM geodesic-path velocity. This lets both networks inherit the same
noise-conditioned backbone. It is a DNA-specific adaptation of MGM's denoiser
handoff, not an off-the-shelf EDM image model.

The FANTOM pilot also used 500 critic-only warmup steps and five critic updates
per generator update. Treat those as FANTOM choices; determine CIFAR settings
experimentally.

## Proposed discrete CIFAR warmup and handoff

1. Load raw CIFAR bytes as integer labels `[B, 3, 32, 32]` in `0..255`. Convert
   to one-hot/square-root coordinates only where necessary. A fully dense
   `[B, 3, 32, 32, 256]` float32 tensor has **786,432 values (3 MiB) per
   image**, before activations, so benchmark memory and throughput first.
2. Implement an **unconditional** noise-conditioned denoiser whose input and
   output match the chosen 256-category geometric representation. Start from
   the FANTOM ambient-Gaussian/EDM-style objective above, then verify whether
   its noise scale and preconditioning remain sensible at 256 categories.
3. Use a generator and critic with compatible denoiser backbones so a single
   warmup checkpoint can initialize both. The generator produces a valid point
   on each positive sphere; the critic outputs a tangent vector at each site.
   Architecture details, including an efficient image backbone and heads,
   still need to be chosen and tested. Do not load the author's Euclidean CIFAR
   DDPM++ `network-snapshot-050176.pkl` into this discrete architecture.
4. Save a resumable warmup checkpoint and several milestone weights. Record
   optimizer step, global batch, images presented, wall time, validation error
   at fixed noise levels, code revision, and architecture. Define `K` in
   **optimizer steps** and report image presentations separately; DNA's 50k
   steps and Euclidean MGM's 50 Mimg are different budgets.
5. Initialize generator, critic, and generator EMA from each candidate
   milestone; start joint R-MGM with fresh optimizers. Include an identical
   architecture with no denoising warmup as a control. Choose `K` using a
   fixed-budget downstream pilot and image-quality/diversity metrics, not
   solely the warmup loss.

## Evaluation and boundaries

- First run loader/geometry checks and a small GPU memory/throughput smoke
  test. Then run a short warmup and a short joint-training pilot before fixing
  the full budget. Check valid manifold points and tangent critic outputs.
- The paper draft proposes checkpoint selection by FID on 5,000 draws and
  final evaluation with 50,000 fresh samples per sampling seed, using the
  training-set CIFAR reference statistics for comparability with R-WGF. Freeze
  the exact selection and final FID/IS protocol before comparing methods.
- Keep the discrete R-MGM baseline separate from Euclidean MGM OT pairing.
  Independent/exact/Sinkhorn pairing can be studied later as a distinct
  variable, once the discrete baseline and warmup work.
- The central unresolved design issue is **how to represent and process 3,072
  sites × 256 categories efficiently** while retaining the R-WGF product
  geometry and a shared warmup-compatible generator/critic architecture.

The immediate next task in the new chat is to inspect the FANTOM branch's EDM
warmup and geometric code, choose a memory-feasible discrete CIFAR model, then
implement the loader, denoising warmup, checkpoint handoff, and a small smoke
run. No discrete CIFAR code or cluster job has been started yet.
