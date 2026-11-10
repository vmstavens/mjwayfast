"""Project future estimated swept footprints, retaining sparse supervision masks."""

import cv2
import numpy as np

from .collection import episodes, write_json
from .geometry import estimated_camera


def project_labels(camera, depth, future_states, coefficients, valid, footprint=(0.20, 0.20)):
    height, width = depth.shape
    labels = np.ones((height, width), np.float32)
    mask = np.zeros((height, width), bool)
    # Ray/ground-plane intersection gives correct optical Z for occlusion checks.
    rays, zscale = camera.rays()
    dz = rays[..., 2]
    distance = np.divide(
        -camera.position[2] + 0.015, dz, out=np.full_like(dz, -1.0), where=abs(dz) > 1e-8
    )
    plane_depth = distance * zscale
    visible = (distance > 0) & (depth > 0) & (abs(depth - plane_depth) < 0.09 + 0.02 * depth)
    half_length, half_width = footprint
    corners = np.array(
        [
            [-half_length, -half_width],
            [half_length, -half_width],
            [half_length, half_width],
            [-half_length, half_width],
        ]
    )
    for state, coefficient, is_valid in zip(future_states, coefficients, valid, strict=True):
        if not is_valid:
            continue
        yaw = state[6]
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        # Front contact region also labels the base of obstacles when motion is blocked.
        xy = (corners + [0.15, 0]) @ R.T + state[:2]
        points = np.column_stack([xy, np.full(4, 0.015)])
        pixels, z, _ = camera.project(points)
        if np.any(z <= 0.02):
            continue
        polygon = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(polygon, np.clip(np.round(pixels), -10000, 10000).astype(np.int32), 1)
        selected = polygon.astype(bool) & visible
        labels[selected] = np.minimum(labels[selected], coefficient)
        mask |= selected
    labels[~mask] = 0  # These zeros never participate in the loss.
    return labels, mask


def prepare(root, future_seconds=5.0):
    if future_seconds <= 0:
        raise ValueError("future_seconds must be positive")
    summary = {}
    for episode, metadata in episodes(root):
        folder = episode / "labels"
        folder.mkdir(exist_ok=True)
        with np.load(episode / "navigation.npz") as nav:
            counts, usable = [], 0
            for frame in metadata["frames"]:
                index, time = frame["nav_index"], frame["time"]
                calibration = metadata["collection"]
                camera = estimated_camera(
                    nav["state"][index],
                    metadata["chassis_height"],
                    np.array(metadata["camera_extrinsic"]),
                    calibration["width"],
                    calibration["height"],
                    metadata["camera_fovy"],
                )
                future = (nav["time"] > time) & (nav["time"] <= time + future_seconds)
                with np.load(episode / "frames" / f"{frame['id']:06d}.npz") as image:
                    label, mask = project_labels(
                        camera,
                        image["depth"],
                        nav["state"][future],
                        nav["traction"][future, 0],
                        nav["valid"][future, 0],
                    )
                np.savez_compressed(folder / f"{frame['id']:06d}.npz", label=label, mask=mask)
                counts.append(int(mask.sum()))
                usable += int(mask.any())
        report = {
            "future_seconds": future_seconds,
            "valid_pixels": counts,
            "usable_frames": usable,
            "source": "NMHE traction and EKF trajectory; no simulator truth",
        }
        write_json(episode / "labels.json", report)
        summary[episode.name] = {"split": metadata["split"], "usable_frames": usable}
    if not summary:
        raise ValueError("No collected episodes found")
    return summary


def label_distribution(root, split="train"):
    histogram = np.zeros(5, dtype=np.int64)
    nu = []
    for path, meta in episodes(root):
        if meta["split"] != split:
            continue
        for label_path in sorted((path / "labels").glob("*.npz")):
            with np.load(label_path) as data:
                histogram += np.histogram(data["label"][data["mask"]], bins=np.linspace(0, 1, 6))[0]
        with np.load(path / "navigation.npz") as nav:
            nu.extend(nav["traction"][nav["valid"][:, 1], 1])
    if not histogram.sum():
        raise ValueError(f"No valid labeled pixels in {split}; collect/prepare more episodes")
    probability = histogram / histogram.sum()
    weights = (1 - probability) / 4
    return histogram, weights.astype(np.float32), float(np.mean(nu)) if len(nu) else 0.6
