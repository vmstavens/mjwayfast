"""Constrained single-shooting NMHE and a high-rate planar/attitude EKF.

The equality dynamics are eliminated by rollout, not relaxed as residuals.
No contact, friction, or simulator velocity/pose truth is accepted by this module.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .geometry import rotation, wrap


def advance(pose, command, dt, mu, nu):
    v, omega = command
    delta = nu * omega * dt
    mid = pose[2] + delta / 2
    distance = mu * v * dt * np.sinc(delta / (2 * np.pi))
    return pose + [distance * np.cos(mid), distance * np.sin(mid), delta]


@dataclass
class Estimate:
    pose: np.ndarray
    traction: np.ndarray
    valid: np.ndarray
    residual: float
    success: bool


class NMHE:
    def __init__(self, horizon=15, position_std=0.02, heading_std=0.02):
        self.samples = deque(maxlen=horizon + 1)
        self.params = np.array([0.85, 0.6, 0.0])  # mu, nu, compass offset
        self.position_std = max(position_std, 0.005)
        self.heading_std = max(heading_std, 0.005)
        self.solution = None
        self.last_time = None

    def update(self, time, command, observation):
        if self.last_time is not None and time <= self.last_time:
            raise ValueError("NMHE timestamps must strictly increase")
        self.last_time = time
        self.samples.append((time, np.array(command), np.array(observation)))
        times, commands, observed = map(np.asarray, zip(*self.samples, strict=True))
        observed[:, 2] = np.unwrap(observed[:, 2])
        if len(times) < 4:
            return Estimate(observed[-1], self.params[:2].copy(), np.zeros(2, bool), 0, False)
        dt = np.diff(times)
        # Commands at sample i describe the interval [i-1, i].
        inputs = commands[1:]
        initial = observed[0].copy()
        if self.solution is not None:
            old_times, old_path = self.solution
            nearest = np.argmin(abs(old_times - times[0]))
            initial = old_path[nearest].copy()
            initial[2] = observed[0, 2] + wrap(initial[2] - observed[0, 2])
        prior = initial.copy()
        param_prior = self.params.copy()

        def rollout(z):
            path = [z[:3]]
            for u, step in zip(inputs, dt, strict=True):
                path.append(advance(path[-1], u, step, z[3], z[4]))
            return np.array(path)

        def residual(z):
            path = rollout(z)
            error = path - observed
            error[:, 2] = wrap(error[:, 2] - z[5])
            error /= [self.position_std, self.position_std, self.heading_std]
            arrival = (z[:3] - prior) / [0.08, 0.08, 0.12]
            regularizer = (z[3:] - param_prior) / [0.8, 0.8, 0.08]
            return np.concatenate([error.ravel(), arrival, regularizer])

        result = least_squares(
            residual,
            np.r_[initial, self.params],
            bounds=([-np.inf] * 3 + [0, 0, -np.pi], [np.inf] * 3 + [1, 1, np.pi]),
            loss="soft_l1",
            max_nfev=60,
        )
        path = rollout(result.x)
        self.solution = times, path
        rms = float(np.sqrt(np.mean((path[:, :2] - observed[:, :2]) ** 2)))
        excitation = np.sum(inputs**2 * dt[:, None], axis=0)
        valid = (excitation > [0.012, 0.025]) & (len(times) >= 6)
        valid &= result.success & (rms < max(0.08, 4 * self.position_std))
        # Unexcited parameters are retained, but cannot generate training labels.
        self.params[:2] = np.where(valid, result.x[3:5], self.params[:2])
        self.params[2] = result.x[5]
        return Estimate(path[-1].copy(), self.params[:2].copy(), valid, rms, result.success)


class PlanarEKF:
    """[x,y,vx,vy,roll,pitch,yaw], high-rate body IMU prediction and NMHE correction."""

    def __init__(self, xy, rpy):
        self.x = np.r_[xy, [0.0, 0.0], rpy].astype(float)
        self.P = np.diag([0.02, 0.02, 0.1, 0.1, 0.02, 0.02, 0.03]) ** 2

    @staticmethod
    def dynamics(x, accel, gyro, dt):
        result = x.copy()
        roll, pitch, _ = x[4:7]
        c = max(np.cos(pitch), 0.15)
        rates = (
            np.array(
                [
                    [1, np.sin(roll) * np.tan(pitch), np.cos(roll) * np.tan(pitch)],
                    [0, np.cos(roll), -np.sin(roll)],
                    [0, np.sin(roll) / c, np.cos(roll) / c],
                ]
            )
            @ gyro
        )
        acceleration = (rotation(x[4:7]) @ accel + [0, 0, -9.81])[:2]
        result[:2] += x[2:4] * dt + 0.5 * acceleration * dt**2
        result[2:4] += acceleration * dt
        result[4:7] = wrap(result[4:7] + rates * dt)
        return result

    def predict(self, accel, gyro, dt):
        before = self.x.copy()
        predicted = self.dynamics(before, accel, gyro, dt)
        jac = np.empty((7, 7))
        for j in range(7):
            perturbed = before.copy()
            perturbed[j] += 1e-5
            delta = self.dynamics(perturbed, accel, gyro, dt) - predicted
            delta[4:7] = wrap(delta[4:7])
            jac[:, j] = delta / 1e-5
        self.x = predicted
        self.P = (
            jac @ self.P @ jac.T + np.diag([1e-6, 1e-6, 0.08, 0.08, 0.004, 0.004, 0.006]) ** 2 * dt
        )

    def correct(self, pose, roll_pitch):
        indices = [0, 1, 4, 5, 6]
        H = np.eye(7)[indices]
        measurement = np.r_[pose[:2], roll_pitch, pose[2]]
        error = measurement - H @ self.x
        error[2:] = wrap(error[2:])
        R = np.diag([0.025, 0.025, 0.02, 0.02, 0.025]) ** 2
        gain = np.linalg.solve(H @ self.P @ H.T + R, H @ self.P).T
        self.x += gain @ error
        self.x[4:7] = wrap(self.x[4:7])
        identity = np.eye(7) - gain @ H
        self.P = identity @ self.P @ identity.T + gain @ R @ gain.T


class StateEstimator:
    def __init__(self, observation, roll_pitch, position_std=0.02, heading_std=0.02):
        self.mhe = NMHE(position_std=position_std, heading_std=heading_std)
        self.ekf = PlanarEKF(observation[:2], np.r_[roll_pitch, observation[2]])
        self.latest = Estimate(
            np.array(observation), np.array([0.85, 0.6]), np.zeros(2, bool), 0, False
        )

    def observe(self, time, command, observation, roll_pitch):
        self.latest = self.mhe.update(time, command, observation)
        self.ekf.correct(self.latest.pose, roll_pitch)
        return self.latest
