"""Explicit optical convention: X right, Y down, Z forward; pixel centers at integers."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def wrap(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def rotation(rpy):
    return Rotation.from_euler("xyz", rpy).as_matrix()


@dataclass
class Camera:
    width: int
    height: int
    fovy: float
    position: np.ndarray
    optical_to_world: np.ndarray

    @property
    def K(self):
        f = self.height / (2 * np.tan(np.radians(self.fovy) / 2))
        return np.array([[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1]])

    def project(self, points):
        local = (np.asarray(points) - self.position) @ self.optical_to_world
        z = local[..., 2]
        pixels = local[..., :2] / np.maximum(z[..., None], 1e-9)
        pixels = pixels * self.K[0, 0] + self.K[:2, 2]
        valid = (z > 0.02) & (pixels[..., 0] >= 0) & (pixels[..., 0] < self.width - 1)
        valid &= (pixels[..., 1] >= 0) & (pixels[..., 1] < self.height - 1)
        return pixels, z, valid

    def rays(self):
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        optical = np.stack(
            [(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u)],
            -1,
        )
        norms = np.linalg.norm(optical, axis=-1)
        return (optical / norms[..., None]) @ self.optical_to_world.T, 1 / norms


def estimated_camera(state, height, extrinsic, width, image_height, fovy):
    """Pose uses only estimated XY/RPY and a fixed chassis height (planar assumption)."""
    body_rotation = rotation(state[4:7])
    position = np.array([state[0], state[1], height]) + body_rotation @ extrinsic[:3, 3]
    return Camera(width, image_height, fovy, position, body_rotation @ extrinsic[:3, :3])


def bilinear(image, pixels, default=0.0):
    pixels = np.asarray(pixels)
    height, width = image.shape
    valid = np.isfinite(pixels).all(-1)
    valid &= (pixels[..., 0] >= 0) & (pixels[..., 0] < width - 1)
    valid &= (pixels[..., 1] >= 0) & (pixels[..., 1] < height - 1)
    safe = np.where(valid[..., None], pixels, 0)
    x, y = safe[..., 0], safe[..., 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - x0, y - y0
    result = (
        (1 - dx) * (1 - dy) * image[y0, x0]
        + dx * (1 - dy) * image[y0, x0 + 1]
        + (1 - dx) * dy * image[y0 + 1, x0]
        + dx * dy * image[y0 + 1, x0 + 1]
    )
    return np.where(valid, result, default)
