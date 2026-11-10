"""Closed-loop sensor estimator -> RGB-D prediction -> NMPC -> physical wheel motors."""

import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .collection import write_json
from .config import SceneConfig
from .control import NMPC, ConstantField, ImageField
from .estimation import StateEstimator
from .geometry import estimated_camera
from .simulation import World, make_renderer


def navigate(
    *,
    checkpoint=None,
    seed=9,
    duration=30.0,
    goal=(2.5, 0),
    device="cpu",
    renderer="ray",
    viewer=False,
    perception="learned",
    output=None,
    control_hz=5,
    width=424,
    height=240,
):
    if duration <= 0 or control_hz not in (2, 5, 10):
        raise ValueError("duration must be positive; control_hz must be 2, 5 or 10")
    if output is not None and Path(output).exists():
        raise FileExistsError(f"Navigation output already exists: {output}")
    predictor = None
    if perception == "learned":
        if checkpoint is None:
            raise ValueError(
                "Learned navigation requires --checkpoint; use --perception blind for diagnostics"
            )
        from .network import Predictor

        predictor = Predictor(checkpoint, device)
    elif perception != "blind":
        raise ValueError("perception must be learned or blind")
    world = World(SceneConfig(seed=seed))
    for _ in range(1000):
        world.step([0, 0])
    observation, rp = world.navigation_observation()
    estimator = StateEstimator(observation, rp)
    controller = NMPC(nu=predictor.metadata["nu"] if predictor else 0.6)
    camera_extrinsic = world.extrinsic("front_left")
    sensor_renderer = make_renderer(world, width, height, renderer) if predictor else None
    handle_context = nullcontext(None)
    if viewer:
        import mujoco.viewer

        handle_context = mujoco.viewer.launch_passive(world.model, world.data)
    rows, actual = [], []
    command_sum, command_steps = np.zeros(2), 0
    reached, tilt, collisions = False, 0.0, 0
    try:
        with handle_context as handle:
            if handle:
                handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = 2.0, 115, -25
            for step in range(round(duration / 0.001) + 1):
                wall_start = time.monotonic()
                t = step * 0.001
                if step % 10 == 0:
                    accel, gyro = world.imu()
                    if step:
                        estimator.ekf.predict(accel, gyro, 0.01)
                if step % 100 == 0:
                    observation, rp = world.navigation_observation()
                    command = command_sum / max(command_steps, 1)
                    estimator.observe(t, command, observation, rp)
                    command_sum, command_steps = np.zeros(2), 0
                if step % round(1000 / control_hz) == 0:
                    state = estimator.ekf.x
                    if predictor:
                        rgb, depth = sensor_renderer.render()
                        prediction = predictor(rgb, depth)
                        camera = estimated_camera(
                            state,
                            world.chassis_height,
                            camera_extrinsic,
                            width,
                            height,
                            world.model.cam_fovy[0],
                        )
                        field = ImageField(
                            prediction, depth, camera, state[:2], estimator.latest.traction[0]
                        )
                    else:
                        field = ConstantField()
                    result = controller.solve(state[[0, 1, 6]], goal, field)
                    world.target[:] = result.command
                    rows.append(
                        [
                            t,
                            *state,
                            *result.command,
                            *estimator.latest.traction,
                            result.cost,
                            float(result.optimizer_success),
                        ]
                    )
                    # Evaluation truth is isolated from inference, estimation and control.
                    pose = world.pose()
                    actual.append([t, *pose])
                    if np.linalg.norm(state[:2] - goal) < 0.20:
                        reached = True
                        break
                    if np.max(abs(state[4:6])) > np.radians(45):
                        break
                if handle and step % 16 == 0:
                    if not handle.is_running():
                        break
                    with handle.lock():
                        handle.cam.lookat[:] = world.data.xpos[world.rover]
                    handle.sync()
                if handle:
                    with handle.lock():
                        world.step()
                else:
                    world.step()
                # These truth diagnostics do not affect controller inputs or targets.
                tilt = max(tilt, float(np.max(abs(world.pose()[3:5]))))
                collisions += sum(
                    world.model.geom_bodyid[c.geom[0]] == world.rover
                    or world.model.geom_bodyid[c.geom[1]] == world.rover
                    for c in world.data.contact
                )
                command_sum += world.command
                command_steps += 1
                if handle:
                    time.sleep(max(0, 0.001 - (time.monotonic() - wall_start)))
    finally:
        if sensor_renderer:
            sensor_renderer.close()
    truth_distance = float(np.linalg.norm(world.pose()[:2] - goal))
    report = {
        "perception": perception,
        "seed": seed,
        "goal": list(goal),
        "estimated_goal_reached": reached,
        "ground_truth_goal_distance_m": truth_distance,
        "ground_truth_success": truth_distance < 0.25,
        "peak_tilt_deg": float(np.degrees(tilt)),
        "chassis_contact_samples": int(collisions),
        "elapsed_simulation_s": t,
        "control_hz": control_hz,
        "checkpoint": str(checkpoint) if checkpoint else None,
    }
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        rows = np.asarray(rows)
        np.savez_compressed(
            output / "navigation.npz",
            time=rows[:, 0],
            state=rows[:, 1:8],
            command=rows[:, 8:10],
            traction=rows[:, 10:12],
            cost=rows[:, 12],
            optimizer_success=rows[:, 13].astype(bool),
        )
        actual = np.asarray(actual)
        np.savez_compressed(output / "evaluation_truth.npz", time=actual[:, 0], pose=actual[:, 1:])
        write_json(output / "report.json", report)
    return report
