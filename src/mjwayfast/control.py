"""CPU nonlinear receding-horizon controller with image-space traction lookup."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .estimation import advance
from .geometry import bilinear, wrap


class ImageField:
    def __init__(self, prediction, depth, camera, robot_xy, recent_mu=0.8, near_radius=0.6):
        self.prediction, self.depth, self.camera = prediction, depth, camera
        self.robot_xy = np.asarray(robot_xy)
        self.recent_mu = float(np.clip(recent_mu, 0, 1))
        self.near_radius = near_radius

    def __call__(self, xy):
        xy = np.asarray(xy)
        points = np.concatenate([xy, np.full((*xy.shape[:-1], 1), 0.015)], axis=-1)
        pixels, z, inside = self.camera.project(points)
        predicted = bilinear(self.prediction, pixels)
        depth = bilinear(self.depth, pixels)
        visible = inside & (depth > 0) & (abs(depth - z) < 0.10 + 0.03 * z)
        mu = np.where(visible, predicted, 0.0)
        # The camera cannot see under the chassis. Reuse current NMHE traction only
        # in the small near field outside the image; never override an occlusion.
        near = np.linalg.norm(xy - self.robot_xy, axis=-1) < self.near_radius
        return np.clip(np.where(near & ~inside, self.recent_mu, mu), 0, 1)


class ConstantField:
    """Explicit blind-pursuit baseline and CPU controller diagnostic, never learned."""

    def __init__(self, value=1.0):
        self.value = value

    def __call__(self, xy):
        return np.full(np.asarray(xy).shape[:-1], self.value)


@dataclass
class ControlResult:
    command: np.ndarray
    trajectory: np.ndarray
    cost: float
    optimizer_success: bool


class NMPC:
    def __init__(self, horizon=12, timestep=0.2, nu=0.6, max_iterations=25):
        if horizon < 2 or timestep <= 0 or not 0 < nu <= 1:
            raise ValueError("Invalid controller horizon, timestep or angular traction")
        self.horizon, self.dt, self.nu = horizon, timestep, nu
        self.max_iterations = max_iterations
        self.previous = np.zeros((horizon, 2))
        self.applied = np.zeros(2)
        rng = np.random.default_rng(17)
        angle = rng.uniform(0, 2 * np.pi, 16)
        radius = 0.24 * np.sqrt(rng.uniform(0, 1, 16))
        self.clearance_offsets = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])

    def rollout(self, pose, controls, field):
        states = [np.array(pose)]
        for command in controls:
            mu = float(field(states[-1][:2]))
            states.append(advance(states[-1], command, self.dt, mu, self.nu))
        return np.array(states)

    def solve(self, pose, goal, field):
        pose, goal = np.array(pose), np.array(goal)
        if np.linalg.norm(goal - pose[:2]) < 0.20:
            self.previous[:] = 0
            self.applied[:] = 0
            return ControlResult(np.zeros(2), np.tile(pose, (self.horizon + 1, 1)), 0, True)
        direction = goal - pose[:2]
        distance = np.linalg.norm(direction)
        desired_heading = np.arctan2(direction[1], direction[0])
        lengths = np.minimum(np.arange(1, self.horizon + 1) * self.dt * 0.45, distance)
        reference = pose[:2] + lengths[:, None] * direction / distance

        def objective(flat):
            controls = flat.reshape(-1, 2)
            states = self.rollout(pose, controls, field)[1:]
            error = states[:, :2] - reference
            tracking = 4 * np.sum(error**2) + 0.15 * np.sum(
                wrap(states[:, 2] - desired_heading) ** 2
            )
            effort = np.sum(controls**2 * [0.08, 0.025])
            smooth = np.sum(np.diff(np.vstack([self.applied, controls]), axis=0) ** 2 * [0.5, 0.15])
            # Cost around the full footprint, not just along the centerline.
            sampled = states[:, None, :2] + self.clearance_offsets
            clearance = 1.8 * np.sum(1 - np.mean(field(sampled), axis=1))
            terminal = 8 * np.sum((states[-1, :2] - reference[-1]) ** 2)
            return float(tracking + effort + smooth + clearance + terminal)

        warm = np.vstack([self.previous[1:], self.previous[-1]])
        heading = float(np.clip(wrap(desired_heading - pose[2]) / self.nu, -1.2, 1.2))
        speed = 0.45 * max(0, np.cos(wrap(desired_heading - pose[2])))
        seeds = [warm, np.tile([speed, heading], (self.horizon, 1))]
        # Nonconvex fields require more than a straight/warm initial trajectory.
        for turn in [-0.8, 0.8]:
            seed = np.tile([0.35, turn], (self.horizon, 1))
            seeds.append(seed)
        best = None
        bounds = [(0, 0.6), (-1.2, 1.2)] * self.horizon
        for seed in seeds:
            result = minimize(
                objective,
                seed.ravel(),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": self.max_iterations, "ftol": 1e-5, "eps": 1e-4},
            )
            if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
                best = result
        if best is None:
            self.previous[:] = 0
            self.applied[:] = 0
            return ControlResult(
                np.zeros(2), self.rollout(pose, self.previous, field), float("inf"), False
            )
        self.previous = best.x.reshape(-1, 2)
        self.applied = self.previous[0].copy()
        return ControlResult(
            self.applied.copy(),
            self.rollout(pose, self.previous, field),
            float(best.fun),
            bool(best.success),
        )
