# mjwayfast

A MuJoCo implementation of the full **WayFAST-style pipeline**: collect navigation
experience, estimate traction, project self-supervised labels, train an RGB-D
traversability network, and use its predictions in receding-horizon navigation.

Based on [WayFAST: Navigation with Predictive Traversability in the Field](https://arxiv.org/abs/2203.12071)
(Gasparino et al., RA-L 2022). This is an independent implementation of the paper's
method with the MjSpec rover from [mjsim](https://github.com/vmstavens/mjsim), rather
than a port of its ROS stack or a claim of reproduced field results.

**Training has not been run.** Collection, estimation, projection, controller
checks, and untrained network forward passes work on CPU. Learned navigation
requires a trained checkpoint and does not silently substitute random weights.

```mermaid
flowchart LR
    A[MuJoCo rover and terrain] --> B[RGB-D, IMU, noisy GNSS and heading]
    B --> C[NMHE traction and EKF pose]
    C --> D[Future path projection and sparse labels]
    B --> D
    D --> E[Explicit TravNet training]
    E --> F[RGB-D traversability prediction]
    F --> G[Image-space traction NMPC]
    C --> G
    G --> A
```

## Install

Python 3.11+, MuJoCo 4.x. The package is standalone: the parent `mjsim` repository
is not an import dependency. A snapshot of its rover builders is included in
`src/mjwayfast/rover.py`, with MIT attribution.

```bash
cd mjwayfast
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Collection and the controller need no PyTorch. For CPU network checks:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For future GPU training, install the PyTorch build appropriate to your driver
using the [official installer](https://pytorch.org/get-started/locally/), then
`python -m pip install -e '.[learn,dev]'`. No command selects CUDA automatically;
`--device cpu` is the default. The `gl` renderer and interactive viewer explicitly
use a graphics context; the default `ray` renderer uses only CPU MuJoCo ray queries.

## Check the pipeline without training

```bash
mjwayfast smoke --output /tmp/mjwayfast-smoke --check-network
pytest -q
```

Use a fresh smoke output directory. This creates three tiny four-second episodes,
prepares masks, checks an NMPC command, and optionally runs an **untrained CPU
forward pass** at the paper's 424×240 image size. It never calls backward or an
optimizer step. Without PyTorch, omit `--check-network`; the network tests skip.
These short episodes test plumbing, not training-data quality.

See [CPU validation results and a label preview](docs/VALIDATION.md).

## Collect a dataset

```bash
mjwayfast collect --output data/forest --seeds 0:20 --duration 60
mjwayfast prepare --data data/forest
mjwayfast inspect --data data/forest
```

`0:20` means seeds 0 through 19. Each world contains the four-wheel skid-steer
rover with passive spring/damper suspension, the original shallow ramp and logs,
seeded low-friction surface patches, and blocking rocks. Trees have collidable
trunks; their foliage and small roadside stones are decorative. Patch collision
priority overrides tire friction so low-friction patches actually change contact
traction. Wheel motors remain limited to 1.2 N m, with command ramping and no
scripted chassis forces.

The deterministic collection driver pursues alternating goals with lateral/turn
excitation. It deliberately does not avoid all obstacles, allowing stalled and
low-traction experiences to enter the dataset. It reads estimated state, not
terrain identities or simulation truth. Repeated seeds recreate the same world
and sensor-noise sequence. Existing episodes are never overwritten.

Defaults: physics 1 kHz, IMU 100 Hz, navigation observations/NMHE 10 Hz, camera
2 Hz; 424×240 aligned front-left RGB and metric optical-Z depth, range 5 m. The
stereo bar is tilted down 15° relative to the original rover for terrain coverage.
`--stereo` also records front-right and rear RGB-D. Direct simulated depth is used;
it is not reconstructed by stereo matching. Sensors have configured Gaussian
noise, and compass observations have a fixed bias estimated by NMHE.

The CPU ray renderer supplies geometry colors with diffuse shading. To explicitly
use MuJoCo's raster renderer instead:

```bash
MUJOCO_GL=egl mjwayfast collect --output data/raster --seeds 0:20 --renderer gl
```

This command can use your GPU. Keep training, validation, and deployment rendering
consistent; changing rendering backends introduces an appearance-domain change.

### Files and conventions

```text
data/forest/seed_000000/
  metadata.json       # scene/config, calibration, split and frame timestamps
  imu.npz             # time, accel [m/s²], gyro [rad/s]
  navigation.npz      # observations, commands, encoders, EKF states, mu/nu, validity
  ground_truth.npz    # evaluation ONLY: pose, velocity, contacts
  frames/000000.npz   # rgb uint8 HWC, depth float32 meters; optional other cameras
  labels/000000.npz   # label float32 [0,1], mask bool
  labels.json         # projection configuration and usable-frame counts
```

Navigation state is `[x, y, vx, vy, roll, pitch, yaw]`; traction is `[mu, nu]`.
Commands are `[linear m/s, angular rad/s]`; recorded `command` is the mean applied
slewed command over the preceding observation interval, while `target` is the next
requested command. Wheel speeds are ordered front-left, front-right, rear-left,
rear-right in rad/s. Body axes are X forward, Y left, Z up. Camera optical axes
are X right, Y down, Z forward; extrinsics map optical coordinates to the rover
body frame. Timestamps are seconds after the initial one-second settling period.

The estimator consumes noisy position/heading and IMU measurements; it never
reads contact friction or simulator velocity. Label preparation never opens
`ground_truth.npz`. World seed modulo 10 determines the split: 0–7 train, 8
validation, 9 test. Re-recordings of one world cannot cross splits. Validation and
test scenes therefore differ from training scenes; adjacent frames from a single
recording are not randomly distributed across splits.

## Train later, when the GPU is free

**This is a separate, explicit action; it has not been executed.**

The RGB branch can load an official torchvision-compatible ResNet-18 ImageNet
state dict from a local file. No weights are downloaded implicitly. Supply that
file for the paper's pretrained initialization; omitting it trains from scratch.

```bash
mjwayfast train --data data/forest --output runs/forest \
  --imagenet-weights /path/to/resnet18-imagenet.pth \
  --device cuda --epochs 30 --batch-size 4

mjwayfast train --data data/forest --output runs/forest \
  --resume runs/forest/last.pt --device cuda --epochs 10
```

The network has dual ResNet-18 encoders, additive fusion at each scale, a
512-channel bottleneck, and four transposed-convolution decoder blocks with skip
connections. A sigmoid produces the scalar traversability map. RGB is ImageNet
normalized; depth is clipped/scaled by 5 m, with zero for invalid depth.

The loss is masked L1 with the paper's five-bin weights `(1-P_bin)/4`, normalized
by all image pixels. Pixels outside the driven path are **unknown**, not negative
labels. Distribution weights and mean angular traction `nu` use training data
only. Validation MAE chooses `best.pt`; `last.pt` also stores optimizer/RNG state
for resuming. No test data is used for checkpoint selection. Horizontal flips
apply together to RGB, depth, labels and masks.

Inspect the label histogram first: successful driving alone is insufficient.
Collection needs diverse traction and failure experiences, not just more copies
of one short course. Training rejects a single occupied label bin because the
paper's weighting would give those samples zero loss.

## Evaluate and navigate

```bash
mjwayfast evaluate --data data/forest --checkpoint runs/forest/best.pt \
  --split test --output runs/test_metrics.json

mjwayfast navigate --checkpoint runs/forest/best.pt --seed 29 \
  --goal 2.5 0 --duration 30 --output runs/navigation_seed29

# Explicit interactive viewer, when a graphics context is available:
mjwayfast navigate --checkpoint runs/forest/best.pt --seed 29 --viewer

# CPU-only blind-pursuit diagnostic; this does NOT use learned traversability:
mjwayfast navigate --perception blind --seed 29 --duration 3
```

Evaluation reports masked MAE overall and by traction bin. Navigation runs the
same sensor estimator online and feeds RGB-D predictions into the controller.
Its report separates estimated goal attainment from ground-truth goal distance
and records tilt and chassis contact diagnostics. Controller and evaluation truth
are saved to separate NPZ files. No trained checkpoint is included.

## Method choices and departures from the paper

| Component | Implementation |
| --- | --- |
| Kinodynamic model | `xdot=mu*v*cos(yaw)`, `ydot=mu*v*sin(yaw)`, `yawdot=nu*omega`; mu/nu are command-response factors, **not Coulomb friction**. |
| NMHE | SciPy bounded nonlinear least squares; single shooting enforces dynamics exactly. A rolling 1.5 s window estimates initial pose, mu, nu and compass offset with arrival/parameter priors. Unexcited or poor-fit estimates are excluded from labels. |
| EKF | Seven-state planar position/velocity and full attitude, with 100 Hz IMU prediction and 10 Hz NMHE/roll-pitch corrections; a compact adaptation of the paper's 2.5D fusion. |
| Labels | Future estimated swept contact footprints projected into the current camera for 5 s; depth gates occluded pixels. Conservative overlapping labels retain the lower coefficient. |
| NMPC | CPU L-BFGS-B single shooting with multiple warm/curved starts, bounded controls, goal/effort/clearance costs and bilinear image traction lookup. This replaces the paper's GPU MPPI acceleration of its NMPC objective. Default horizon 12×0.2 s, control at 5 Hz. |
| Visibility | Outside-image traction is zero except within a 0.6 m near-field cache using current NMHE traction, to bridge the camera's blind region under the chassis. Visible occlusions always remain zero. |
| Terrain model | Rigid geometry and variable friction; no deformable soil, snow compaction or sinking dynamics. |
| Pose/projection | Noisy synthetic GNSS/compass; projection assumes a ground plane and fixed nominal chassis height. Large slopes, roll and altitude changes require a terrain-aware projection extension. |
| Appearance | Procedural synthetic woodland. The CPU ray renderer has simple surface shading, not photorealism. No real-world transfer or paper benchmark performance is claimed. |

The method is locally goal-directed; its short camera field of view and local
optimizer cannot guarantee escape from every trap or route around large obstacles.
Learned navigation performance remains unmeasured until representative data are
collected and the network is trained.

## Source layout

- `rover.py`, `simulation.py`: MjSpec vehicle, terrain, sensor observations, RGB-D.
- `estimation.py`: NMHE and EKF, independent of simulator truth.
- `collection.py`, `labels.py`: synchronized recording, projection and split handling.
- `network.py`, `learning.py`: TravNet, sparse loss, training, checkpoints and metrics.
- `control.py`, `navigation.py`: image traction field, NMPC and closed-loop runner.
- `tests/`: CPU physical/estimator/projection/control checks and optional network checks.

Paper: [arXiv:2203.12071](https://arxiv.org/abs/2203.12071).
Authors' reference repository: [matval/WayFAST](https://github.com/matval/WayFAST).
