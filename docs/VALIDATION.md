# CPU-only validation

Validated 2026-11-10 with Python 3.12, MuJoCo 4.0.0, NumPy 2.5.4,
SciPy 1.18.1 and CPU-only PyTorch 2.15.0. PyTorch was installed into an
isolated temporary validation environment, not the parent project's environment.
No CUDA context, training, gradient backward pass or optimizer step was run.

- **13 tests passed**: constrained traction recovery; stalled versus unexcited
  estimates; EKF gravity/heading wrapping; projection, masks and occlusion;
  seeded MjSpec scenes; physical contact friction; ride-height calibration;
  contact-driven movement; split isolation; dataset-to-network evaluation;
  sparse loss; checkpoint serialization/guards; controller progress, clearance
  and zero-traction behavior; online network-to-controller wiring.
- The runtime wiring test injects an untrained CPU predictor. It verifies data
  flow and finite commands, not learned navigation quality.
- The smoke command completed a 424×240 untrained CPU forward pass, plus small
  collection/label/control checks in train, validation and test worlds.
- The package installed successfully in editable mode and its CLI ran from that
  installation without the parent source directory on the Python import path.
- Longer CPU collection recorded seeds 0, 8 and 9 for 24 seconds each at 212×120:
  147 RGB-D frames total, with 27/33/19 usable labeled frames respectively.
  Traction estimates included partial motion and a near-zero stalled case.
- A short blind-pursuit run exercised the estimator/controller/physical-wheel
  loop. This was a wiring check, not a goal-reaching benchmark.
- Ruff and whitespace checks passed.

Reproduce with a fresh output location:

```bash
pytest -q
mjwayfast smoke --output /tmp/mjwayfast-check --check-network
mjwayfast collect --output /tmp/mjwayfast-course --seeds 0,8,9 \
  --duration 24 --width 212 --height 120
mjwayfast prepare --data /tmp/mjwayfast-course
mjwayfast inspect --data /tmp/mjwayfast-course
```

Training and trained-model evaluation are intentionally unrun. They remain
necessary before assessing learned navigation or comparing against paper results.

![RGB and estimated trajectory-label overlay](labels.png)

A held-out world, 7.5 seconds into an episode. Green indicates high estimated
traction; red indicates low estimated traction near a blocking rock. Uncolored
pixels are unknown and excluded from the loss. This is a projection of navigation
experience, not a neural-network prediction or hand-labeled semantic mask.
