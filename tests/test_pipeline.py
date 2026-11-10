"""Physics, estimator identifiability, projection, split isolation and controller checks."""

import json

import mujoco as mj
import numpy as np
import pytest

from mjwayfast.collection import collect, episodes
from mjwayfast.config import CollectionConfig, SceneConfig, split_for_seed
from mjwayfast.control import NMPC, ConstantField, ImageField
from mjwayfast.estimation import NMHE, PlanarEKF, advance
from mjwayfast.geometry import Camera, bilinear
from mjwayfast.labels import label_distribution, prepare, project_labels
from mjwayfast.simulation import RayRenderer, World, make_spec


def test_nmhe_recovers_traction_and_rejects_unexcited_labels():
    estimator = NMHE(horizon=20, position_std=0.005, heading_std=0.005)
    pose = np.zeros(3)
    command = np.array([0.4, 0.7])
    for i in range(45):
        if i:
            pose = advance(pose, command, 0.1, 0.63, 0.47)
        observation = pose + [0, 0, 0.025]
        estimate = estimator.update(i * 0.1, command, observation)
    assert estimate.valid.all()
    assert estimate.traction == pytest.approx([0.63, 0.47], abs=0.035)
    assert np.linalg.norm(estimate.pose[:2] - pose[:2]) < 0.025
    assert estimate.residual < 0.01
    with pytest.raises(ValueError, match="timestamps"):
        estimator.update(4.4, command, observation)
    stationary = NMHE()
    for i in range(20):
        result = stationary.update(i * 0.1, [0, 0], [0, 0, 0])
    assert not result.valid.any()
    blocked = NMHE()
    for i in range(25):
        result = blocked.update(i * 0.1, [0.4, 0], [0, 0, 0])
    assert result.valid[0] and not result.valid[1]
    assert result.traction[0] < 0.04


def test_ekf_rest_gravity_and_heading_wrap():
    ekf = PlanarEKF([0, 0], [0, 0, np.pi - 0.01])
    for _ in range(100):
        ekf.predict([0, 0, 9.81], [0, 0, 0], 0.01)
    ekf.correct([0, 0, -np.pi + 0.01], [0, 0])
    assert np.linalg.norm(ekf.x[:4]) < 1e-5
    assert abs(ekf.x[6]) > 3
    assert np.linalg.eigvalsh(ekf.P).min() > 0
    assert ekf.P == pytest.approx(ekf.P.T, abs=1e-10)


def ground_camera():
    return Camera(
        106, 60, 65, np.array([0, 0, 0.5]), np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    )


def test_depth_projection_sparse_labels_and_occlusion():
    camera = ground_camera()
    rays, zscale = camera.rays()
    distance = np.divide(-0.485, rays[..., 2], out=np.zeros((60, 106)), where=rays[..., 2] < -1e-8)
    depth = (distance * zscale).astype(np.float32)
    future = np.zeros((1, 7))
    future[0, 0] = 1.2
    labels, mask = project_labels(camera, depth, future, [0.3], [True])
    assert mask.sum() > 10
    assert np.all(labels[mask] == np.float32(0.3))
    assert not mask[0, 0] and labels[0, 0] == 0
    _, occluded = project_labels(camera, depth * 0.5, future, [0.3], [True])
    assert not occluded.any()
    pixels, z, valid = camera.project([[1.2, 0, 0.015], [-1, 0, 0]])
    assert valid.tolist() == [True, False]
    assert z[0] == pytest.approx(1.2)
    assert bilinear(np.ones((60, 106)), pixels).tolist() == [1.0, 0.0]
    field = ImageField(np.full((60, 106), 0.75), depth, camera, [0, 0])
    assert field(np.array([1.2, 0])) == pytest.approx(0.75)
    assert field(np.array([-3, 0])) == 0


def test_scene_is_spec_seeded_and_traction_patches_have_priority():
    spec = make_spec(SceneConfig(seed=0))
    assert isinstance(spec, mj.MjSpec)
    a, b = spec.compile(), make_spec(SceneConfig(seed=0)).compile()
    assert a.geom_pos == pytest.approx(b.geom_pos)
    c = make_spec(SceneConfig(seed=1)).compile()
    assert not np.array_equal(a.geom_friction, c.geom_friction)
    patch = a.geom("traction_patch_0_0").id
    assert a.geom_priority[patch] > a.geom_priority[a.geom("tire_front_left").id]
    assert a.geom_contype[a.geom("trunk_1_0").id] == 1


def test_physical_rover_and_cpu_depth():
    world = World(SceneConfig(seed=2, obstacles=False, patches=False))
    for _ in range(1000):
        world.step([0, 0])
    renderer = RayRenderer(world, 106, 60)
    rgb, depth = renderer.render()
    assert rgb.shape == (60, 106, 3)
    assert rgb.dtype == np.uint8
    assert np.isfinite(depth).all() and depth.max() <= 5
    camera = world.camera("front_left", 106, 60)
    rays, zscale = camera.rays()
    # A center-column ray in the lower image sees the flat ground ahead.
    y, x = 55, 53
    point = camera.position + rays[y, x] * depth[y, x] / zscale[y, x]
    assert abs(point[2]) < 0.015
    start = world.pose()[0]
    for _ in range(2000):
        world.step([0.35, 0])
    assert world.pose()[0] > start + 0.35
    assert not np.any(world.data.xfrc_applied)
    assert np.max(abs(world.data.actuator_force)) <= 1.20001


def test_contact_uses_patch_friction_and_nominal_ride_height():
    world = World(SceneConfig(obstacles=False))
    world.data.qpos[0] = -2.05
    for i in range(world.model.ngeom):
        if world.model.geom(i).name.startswith("traction_patch"):
            world.model.geom_friction[i, 0] = 0.03
    for _ in range(1500):
        world.step([0, 0])
    contacts = list(world.data.contact)
    assert len(contacts) >= 4
    for contact in contacts:
        names = [world.model.geom(int(i)).name for i in contact.geom]
        assert any(name.startswith("traction_patch") for name in names)
        assert contact.friction[0] == pytest.approx(0.03)
    assert world.pose()[2] == pytest.approx(world.chassis_height + 0.002, abs=0.002)


def test_collect_prepare_and_world_split_without_truth(tmp_path):
    config = CollectionConfig(duration=3, width=106, height=60, stereo=True)
    path = collect(tmp_path, SceneConfig(seed=0), config)
    collect(tmp_path, SceneConfig(seed=8), config)
    with pytest.raises(FileExistsError):
        collect(tmp_path, SceneConfig(seed=0), config)
    metadata = json.loads((path / "metadata.json").read_text())
    assert metadata["split"] == "train"
    with np.load(path / "imu.npz") as imu, np.load(path / "navigation.npz") as nav:
        assert len(imu["time"]) == 301 and len(nav["time"]) == 31
        assert np.all(np.diff(nav["time"]) > 0)
        assert nav["valid"][:, 0].any()
        assert np.isfinite(nav["state"]).all()
    with np.load(path / "frames" / "000000.npz") as frame:
        assert all(name in frame for name in ["rgb", "depth", "right_rgb", "rear_rgb"])
    (path / "ground_truth.npz").unlink()
    result = prepare(tmp_path)
    assert result[path.name]["usable_frames"] > 0
    histogram, weights, nu = label_distribution(tmp_path)
    assert histogram.sum() > 0 and weights.shape == (5,)
    assert 0 < nu <= 1
    assert {meta["split"] for _, meta in episodes(tmp_path)} == {"train", "val"}
    assert [split_for_seed(i) for i in [0, 7, 8, 9, 18, 19]] == [
        "train",
        "train",
        "val",
        "test",
        "val",
        "test",
    ]


def test_controller_goal_progress_bounds_and_zero_traction():
    controller = NMPC(horizon=6, max_iterations=15)
    result = controller.solve([0, 0, 0], [1, 0], ConstantField())
    assert result.command[0] > 0.1
    assert result.trajectory[-1, 0] > 0.3
    assert np.max(controller.previous[:, 0]) <= 0.6
    stopped = controller.solve([0, 0, 0], [1, 0], ConstantField(0))
    assert np.allclose(stopped.trajectory[:, :2], 0)
    finished = controller.solve([1, 0, 0], [1, 0], ConstantField())
    assert np.allclose(finished.command, 0)


def test_controller_prefers_clearance_around_low_traction():
    def field(points):
        points = np.asarray(points)
        return 1 - 0.98 * np.exp(
            -(((points[..., 0] - 0.65) / 0.24) ** 2) - (points[..., 1] / 0.22) ** 2
        )

    result = NMPC(horizon=12).solve([0, 0, 0], [1.4, 0], field)
    assert abs(result.trajectory[:, 1]).max() > 0.15
    assert result.trajectory[-1, 0] > 0.7
