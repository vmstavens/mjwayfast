"""MjSpec scene variation and contact-driven rover dynamics, independent of learning."""

from dataclasses import asdict

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .config import SceneConfig
from .geometry import Camera, rotation, wrap
from .rover import TRACK, WHEEL_RADIUS, WHEELS, build_spec


def make_spec(config: SceneConfig):
    spec = build_spec("course")
    spec.option.timestep = config.timestep
    rng = np.random.default_rng(config.seed)
    rover = spec.body("rover")
    # Lower the stereo view by 15 degrees to observe terrain close to the robot.
    tilt = np.radians(15)
    for camera in spec.cameras:
        if camera.name.startswith("front_"):
            optical = np.column_stack(
                ([0, -1, 0], [-np.sin(tilt), 0, -np.cos(tilt)], [np.cos(tilt), 0, -np.sin(tilt)])
            )
            gl_rotation = optical @ np.diag([1, -1, -1])
            quat = Rotation.from_matrix(gl_rotation).as_quat()
            camera.alt.type = mj.mjtOrientation.mjORIENTATION_QUAT
            camera.quat = quat[[3, 0, 1, 2]]
    for geom in spec.geoms:
        if geom.name.startswith(("tire_", "hub_", "spoke_", "strut_")) or geom.parent == rover:
            geom.group = 2  # CPU ray renderer excludes all rover geometry.
        if geom.name.startswith("trunk_") and config.obstacles:
            geom.contype, geom.conaffinity = 1, 2
        if geom.name.startswith("bump_"):
            geom.pos[0] += rng.uniform(-0.12, 0.12)
            geom.pos[2] += rng.uniform(-0.007, 0.007)
        if geom.name.startswith("foliage_"):
            geom.rgba[:3] *= rng.uniform(0.85, 1.08)
    if config.patches:
        colors = [[0.42, 0.48, 0.29, 1], [0.39, 0.29, 0.18, 1], [0.63, 0.58, 0.43, 1]]
        coefficients = [0.85, 0.045, 0.30]
        for i, x in enumerate(np.arange(-2, 3.1, 0.6)):
            for j, y in enumerate([-0.65, 0, 0.65]):
                material = int(rng.integers(3))
                spec.worldbody.add_geom(
                    name=f"traction_patch_{i}_{j}",
                    type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[x, y, -0.009],
                    size=[0.299, 0.324, 0.011],
                    rgba=colors[material],
                    friction=[coefficients[material], 0.005, 0.0001],
                    priority=2,
                    contype=1,
                    conaffinity=2,
                )
    if config.obstacles:
        for i, x in enumerate([-0.15, 1.65]):
            y = rng.uniform(-0.6, 0.6)
            spec.worldbody.add_geom(
                name=f"blocking_rock_{i}",
                type=mj.mjtGeom.mjGEOM_ELLIPSOID,
                pos=[x + rng.uniform(-0.12, 0.12), y, 0.085],
                size=[0.15, 0.17, 0.14],
                rgba=[0.43, 0.44, 0.36, 1],
                contype=1,
                conaffinity=2,
            )
    # Physical pose observation anchors to the free body, IMU to its original site.
    return spec


class World:
    def __init__(self, config=SceneConfig()):
        self.config = config
        self.spec = make_spec(config)
        self.model = self.spec.compile()
        self.data = mj.MjData(self.model)
        self.rover = self.model.body("rover").id
        self.wheel_dofs = [self.model.joint(f"axle_{name}").dofadr[0] for name in WHEELS]
        self.rng = np.random.default_rng(config.seed + 100_003)
        self.command = np.zeros(2)
        self.target = np.zeros(2)
        mj.mj_forward(self.model, self.data)
        # Nominal flat-ground ride height from geometry and spring equilibrium.
        # Calibration uses known vehicle parameters, not the true pose at each frame.
        springs = sum(
            self.model.jnt_stiffness[self.model.joint(f"suspension_{w}").id] for w in WHEELS
        )
        mount_z = self.model.body_pos[self.model.body("suspension_front_left").id, 2]
        self.chassis_height = float(
            WHEEL_RADIUS - mount_z - self.model.body_mass[self.rover] * 9.81 / springs
        )

    def pose(self):
        quaternion = self.data.xquat[self.rover]
        rpy = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_euler("xyz")
        return np.r_[self.data.xpos[self.rover], rpy]

    def step(self, target=None):
        if target is not None:
            self.target[:] = np.clip(target, [-0.6, -1.4], [0.6, 1.4])
        dt = self.model.opt.timestep
        self.command += np.clip(
            self.target - self.command, -np.array([0.6, 1.8]) * dt, np.array([0.6, 1.8]) * dt
        )
        left, right = (
            self.command[0] + np.array([-1, 1]) * self.command[1] * TRACK / 2
        ) / WHEEL_RADIUS
        self.data.ctrl[:] = [left, right, left, right]
        mj.mj_step(self.model, self.data)
        if np.any(self.data.warning.number) or not np.isfinite(self.data.qpos).all():
            raise RuntimeError(f"Invalid simulation state at {self.data.time:.3f}s")

    def imu(self):
        return (
            self.data.sensor("imu_accel").data.copy()
            + self.rng.normal(0, self.config.accel_std, 3),
            self.data.sensor("imu_gyro").data.copy() + self.rng.normal(0, self.config.gyro_std, 3),
        )

    def navigation_observation(self):
        pose = self.pose()
        xy = pose[:2] + self.rng.normal(0, self.config.gnss_std, 2)
        heading = wrap(
            pose[5] + self.config.compass_bias + self.rng.normal(0, self.config.compass_std)
        )
        rp = pose[3:5] + self.rng.normal(0, self.config.compass_std / 2, 2)
        return np.r_[xy, heading], rp

    def camera(self, name, width, height):
        cid = self.model.camera(name).id
        return Camera(
            width,
            height,
            self.model.cam_fovy[cid],
            self.data.cam_xpos[cid].copy(),
            self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1]),
        )

    def extrinsic(self, name):
        camera = self.camera(name, 424, 240)
        body_rotation = rotation(self.pose()[3:])
        matrix = np.eye(4)
        matrix[:3, :3] = body_rotation.T @ camera.optical_to_world
        matrix[:3, 3] = body_rotation.T @ (camera.position - self.data.xpos[self.rover])
        return matrix

    def metadata(self):
        return {
            "scene": asdict(self.config),
            "chassis_height": self.chassis_height,
            "camera_extrinsic": self.extrinsic("front_left").tolist(),
            "camera_fovy": float(self.model.cam_fovy[self.model.camera("front_left").id]),
        }


class RayRenderer:
    """CPU-only MuJoCo ray RGB-D, with surface colors and diffuse shading; no GL/CUDA.

    Depth is optical Z in meters, not ray length. Zero denotes invalid/out of range.
    This is deliberately a simple synthetic appearance, not a photorealistic camera.
    """

    def __init__(self, world, width, height, max_depth=5.0):
        self.world, self.width, self.height = world, width, height
        self.max_depth = max_depth
        self.groups = np.ones(6, dtype=np.uint8)
        self.groups[2] = 0

    def render(self, name="front_left"):
        camera = self.world.camera(name, self.width, self.height)
        directions, z_scale = camera.rays()
        count = self.width * self.height
        ids = np.full(count, -1, dtype=np.int32)
        distances = np.empty(count)
        normals = np.empty((count, 3))
        mj.mj_multiRay(
            self.world.model,
            self.world.data,
            camera.position,
            np.ascontiguousarray(directions.reshape(-1)),
            self.groups,
            True,
            -1,
            ids,
            distances,
            normals.reshape(-1),
            count,
            self.max_depth,
        )
        valid = (ids >= 0) & (distances > 0) & (distances * z_scale.ravel() <= self.max_depth)
        rgb = np.tile([0.74, 0.79, 0.73], (count, 1))
        light = np.array([-0.3, -0.4, 1.0])
        light /= np.linalg.norm(light)
        shade = 0.48 + 0.52 * np.maximum(0, normals @ light)
        rgb[valid] = self.world.model.geom_rgba[ids[valid], :3] * shade[valid, None]
        depth = np.where(valid, distances * z_scale.ravel(), 0)
        return (
            np.clip(rgb.reshape(self.height, self.width, 3) * 255, 0, 255).astype(np.uint8),
            depth.reshape(self.height, self.width).astype(np.float32),
        )

    def close(self):
        pass


class GLRenderer:
    """Optional MuJoCo raster renderer; constructing this is always explicit."""

    def __init__(self, world, width, height):
        self.world = world
        self.renderer = mj.Renderer(world.model, height=height, width=width)

    def render(self, name="front_left"):
        self.renderer.update_scene(self.world.data, camera=name)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        depth[(depth <= 0) | (depth > 5)] = 0
        return rgb, depth

    def close(self):
        self.renderer.close()


def make_renderer(world, width, height, backend="ray"):
    return {"ray": RayRenderer, "gl": GLRenderer}[backend](world, width, height)
