# Public ACRONYM Mug/Table comparison

This experiment uses the two matched public Mug and Table examples. It tests
held-out **poses of known objects**, not unseen-object transfer or physical
grasp success. The raw data stay outside Git under `~/acronym/data/` on the
cluster; code and the frozen configuration are tracked in this repository.

## Layout

```
~/acronym/
  download_manifest.json
  data/examples/grasps/{Mug,Table}_*.h5
  data/examples/meshes/{Mug,Table}/*.obj
  data/franka_gripper_collision_mesh.stl
  prepared/
  runs/{smoke,pilot,full}/{method}/seed{0,1,2}/
```

Set `RMGM_ACRONYM_ROOT` if the raw files are elsewhere. Install PyTorch, NumPy,
SciPy, RoMa, h5py, requests, trimesh, python-fcl, rtree and Matplotlib in the
project environment. Run commands from the repository root with `PYTHONPATH=src:.`.

```
PYTHONPATH=src:. python -m experiments.acronym.run prepare
PYTHONPATH=src:. python -m experiments.acronym.run train --stage smoke --method mgm_ot_exact --seed 0
PYTHONPATH=src:. python -m experiments.acronym.run evaluate --stage smoke --method mgm_ot_exact --seed 0 --split val
```

The smoke stage is two joint updates and one warmup step per kind; it checks
execution only. `pilot` uses 2,000 joint updates, and `full` uses 50,000. All
settings are in `config.json`. To run on a cluster GPU after allocation, add
`--device cuda --gpu-release` to a train or evaluate command. The GPU guard
checks NVIDIA processes before entering the run. Each method/seed is a separate
job, resumable by rerunning the same command. Test evaluation should be run
only after freezing choices on validation.

## Method contract

`mgm`, `mgm_ot_exact`, and `mgm_ot_sinkhorn` share one generator and critic
architecture. They differ only in endpoint pairing. For each object separately,
the cost is `theta(R_generated^T R_real)^2 + w ||p_generated-p_real||^2`, with
mesh-normalized translation and `w=1` by default. Exact OT uses minimum-cost
one-to-one assignment. Sinkhorn uses the entropy-regularized plan with uniform
row and column mass `1/n`, epsilon 0.5, log-domain scaling, and a relative
marginal tolerance of 0.001. Each generated row samples a real endpoint from
its conditional plan; this Monte Carlo choice means the empirical target
marginal of one update is not exactly uniform. Pair choices are detached.

Critic-only noise perturbs each path point by `R exp(delta_omega)` and
`p+delta_p`, where both three-vectors are independent standard Gaussian times
`0.02 sqrt(4u(1-u))` and `u` is folded time in `[0,0.5]`. The target angular
velocity is parallel-transported in body coordinates as
`exp(-delta_omega/2) omega`; translational velocity is unchanged. Generator
updates use clean observations. The generator denoising warmup uses a training
pose with a rotation displacement whose angle is uniform in `[0.1,1.5]`
radians and translation Gaussian standard deviation 0.5 in normalized units.
It minimizes squared product geodesic error before critic warmup and joint
training. The 500 critic-only warmup updates are followed by five critic
updates per generator update.

RFM uses the same encoder and six-vector field architecture as the critic and
is evaluated at 1, 50, and 100 field calls. RMF-MT uses the pinned author loss
tail and PCGrad with that local architecture. It remains an adaptation, not
the original SDF-network grasp system.

## Evaluation

For each object and seed, 512 unfiltered proposals are compared with a fixed
subsample of held-out positive poses. The unbiased two-sample MMD uses four
fixed Gaussian kernels on half squared Frobenius rotation distance plus squared
mesh-normalized translation distance, with bandwidths 0.5, 1, 2, and 4. It
can be negative. Nearest-reference rotation and metric translation errors are
reported separately. Rotation orthogonality/determinant errors, 100-pose static
thin-gripper/box proxy, 100-pose full-Franka collision fraction, any-proxy-hit
among the first 20, sampling time, and model/critic update counts are recorded.
Static geometry is not closing, lifting, scene safety, or physical success.
