"""Synchronized episodes: observations/estimates, RGB-D frames, and separate truth."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import CollectionConfig, SceneConfig, split_for_seed
from .estimation import StateEstimator
from .geometry import wrap
from .simulation import World, make_renderer

SCHEMA_VERSION = 1


def exploration(time, state, seed):
    """Repeatable goal pursuit with lateral excitation; does not read scene/truth."""
    leg = int(time // 24)
    goal_x = 2.8 if leg % 2 == 0 else -2.8
    goal_y = 0.45 * np.sin(0.16 * time + seed)
    delta = np.array([goal_x, goal_y]) - state[:2]
    heading_error = wrap(np.arctan2(delta[1], delta[0]) - state[6])
    speed = min(0.48, np.linalg.norm(delta)) * max(0.0, np.cos(heading_error))
    turn = np.clip(1.8 * heading_error + 0.15 * np.sin(1.3 * time), -1.2, 1.2)
    return np.array([speed, turn])


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def collect(root, scene=SceneConfig(), config=CollectionConfig(), episode=None):
    config.validate(scene.timestep)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    episode = episode or f"seed_{scene.seed:06d}"
    if Path(episode).name != episode:
        raise ValueError("episode must be a simple directory name")
    output = root / episode
    partial = root / f".{episode}.partial"
    if output.exists() or partial.exists():
        raise FileExistsError(f"Episode already exists or is incomplete: {output}")
    partial.mkdir()
    renderer = None
    try:
        (partial / "frames").mkdir()
        world = World(scene)
        # Settle with wheel motors braking before observations start.
        for _ in range(round(1 / scene.timestep)):
            world.step([0, 0])
        renderer = make_renderer(world, config.width, config.height, config.renderer)
        observation, rp = world.navigation_observation()
        estimator = StateEstimator(observation, rp, scene.gnss_std, scene.compass_std)
        nav = {
            name: []
            for name in [
                "time",
                "observation",
                "roll_pitch",
                "command",
                "target",
                "wheel_speed",
                "state",
                "traction",
                "valid",
                "residual",
            ]
        }
        imu = {name: [] for name in ["time", "accel", "gyro"]}
        truth = {name: [] for name in ["time", "pose", "velocity", "wheel_velocity", "collision"]}
        frames = []
        count = round(config.duration / scene.timestep)
        imu_period = round(1 / config.imu_hz / scene.timestep)
        nav_period = round(1 / config.nav_hz / scene.timestep)
        camera_period = round(1 / config.camera_hz / scene.timestep)
        command_sum, command_steps = np.zeros(2), 0
        for step in range(count + 1):
            t = step * scene.timestep
            if step % imu_period == 0:
                accel, gyro = world.imu()
                if step:
                    estimator.ekf.predict(accel, gyro, 1 / config.imu_hz)
                imu["time"].append(t)
                imu["accel"].append(accel)
                imu["gyro"].append(gyro)
            if step % nav_period == 0:
                observation, rp = world.navigation_observation()
                command = command_sum / max(command_steps, 1)
                estimate = estimator.observe(t, command, observation, rp)
                target = exploration(t, estimator.ekf.x, scene.seed) if t > 0.5 else np.zeros(2)
                values = [
                    t,
                    observation,
                    rp,
                    command,
                    target,
                    world.data.qvel[world.wheel_dofs].copy(),
                    estimator.ekf.x.copy(),
                    estimate.traction.copy(),
                    estimate.valid.copy(),
                    estimate.residual,
                ]
                for key, value in zip(nav, values, strict=True):
                    nav[key].append(value)
                actual_pose = world.pose()
                collision = any(
                    world.model.geom_bodyid[c.geom[0]] == world.rover
                    or world.model.geom_bodyid[c.geom[1]] == world.rover
                    for c in world.data.contact
                )
                values = [
                    t,
                    actual_pose,
                    world.data.qvel[:6].copy(),
                    world.data.qvel[world.wheel_dofs].copy(),
                    collision,
                ]
                for key, value in zip(truth, values, strict=True):
                    truth[key].append(value)
                command_sum, command_steps = np.zeros(2), 0
                world.target[:] = target
            if step % camera_period == 0:
                rgb, depth = renderer.render()
                arrays = {"rgb": rgb, "depth": depth}
                if config.stereo:
                    arrays["right_rgb"], arrays["right_depth"] = renderer.render("front_right")
                    arrays["rear_rgb"], arrays["rear_depth"] = renderer.render("rear")
                frame_id = len(frames)
                np.savez_compressed(partial / "frames" / f"{frame_id:06d}.npz", **arrays)
                frames.append({"id": frame_id, "time": t, "nav_index": len(nav["time"]) - 1})
            if step < count:
                world.step()
                command_sum += world.command
                command_steps += 1
        np.savez_compressed(
            partial / "navigation.npz", **{k: np.asarray(v) for k, v in nav.items()}
        )
        np.savez_compressed(partial / "imu.npz", **{k: np.asarray(v) for k, v in imu.items()})
        np.savez_compressed(
            partial / "ground_truth.npz", **{k: np.asarray(v) for k, v in truth.items()}
        )
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "split": split_for_seed(scene.seed),
            "collection": asdict(config),
            "frames": frames,
            **world.metadata(),
        }
        metadata["camera_extrinsics"] = {
            name: world.extrinsic(name).tolist() for name in ["front_left", "front_right", "rear"]
        }
        write_json(partial / "metadata.json", metadata)
        partial.rename(output)
        return output
    except BaseException:
        shutil.rmtree(partial)
        raise
    finally:
        if renderer is not None:
            renderer.close()


def episodes(root):
    for path in sorted(Path(root).glob("*/metadata.json")):
        metadata = json.loads(path.read_text())
        if metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported episode schema: {path}")
        expected = split_for_seed(metadata["scene"]["seed"])
        if metadata["split"] != expected:
            raise ValueError(f"World seed split mismatch: {path}")
        yield path.parent, metadata
