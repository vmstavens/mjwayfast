"""MjSpec rover from mjsim/examples/mobile_robot.py (2026-11-10).

Standalone snapshot of the shared rover, suspension, IMU and camera builders.
Source: https://github.com/vmstavens/mjsim, MIT license.
"""

import mujoco as mj
import numpy as np


def rgba(value):
    return np.array([int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0])


# This outdoor example uses its own woodland palette.
FOREST = rgba("43533a")
MOSS = rgba("63734b")
EARTH = rgba("82684a")
BARK = rgba("55432f")
FOLIAGE = rgba("304c35")
SAGE = rgba("89977c")
SKY = rgba("bdcabb")
OLIVE = rgba("596747")
SAND = rgba("b8ab87")
RUBBER = rgba("242924")
METAL = rgba("7b8479")
LENS = rgba("193d49")

WHEEL_RADIUS = 0.09
TRACK = 0.41
MAX_DRIVE_TORQUE = 1.2
SPAWN = [-2.6, 0, 0.20]
GOAL_X = 2.45
WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
BUMPS = ((0.15, 0.018, 0.0), (0.70, 0.025, 0.20), (1.25, 0.032, -0.15))


def build_terrain(spec, terrain="course"):
    """Fixed, repeatable course. Use flat terrain to isolate vehicle behavior."""
    world = spec.worldbody
    world.add_geom(
        name="ground",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[4, 2, 0.1],
        rgba=FOREST,
        friction=[0.9, 0.005, 0.0001],
    )
    world.add_geom(
        name="lane",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0, 0, 0.0005],
        size=[3.3, 0.64, 0.0005],
        rgba=EARTH,
        contype=0,
        conaffinity=0,
    )
    for y in [-0.65, 0.65]:
        world.add_geom(
            name=f"lane_edge_{y}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0, y, 0.002],
            size=[3.3, 0.006, 0.001],
            rgba=MOSS,
            contype=0,
            conaffinity=0,
        )
    for x in [SPAWN[0], GOAL_X]:
        world.add_geom(
            name=f"marker_{x}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[x, 0, 0.002],
            size=[0.012, 0.64, 0.001],
            rgba=SAND,
            contype=0,
            conaffinity=0,
        )
    if terrain == "flat":
        return
    if terrain != "course":
        raise ValueError("terrain must be 'flat' or 'course'")
    # Two convex wedges form a shallow, six-centimetre-high ramp.
    for name, x0, x1, z0, z1 in [
        ("ramp_up", -1.4, -0.95, 0, 0.06),
        ("ramp_down", -0.95, -0.5, 0.06, 0),
    ]:
        vertices = [
            (x, y, z)
            for y in [-0.55, 0.55]
            for x, z in [(x0, -0.02), (x1, -0.02), (x1, z1), (x0, z0)]
        ]
        spec.add_mesh(name=name, uservert=np.asarray(vertices).ravel())
        world.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, rgba=EARTH)
    for i, (x, height, yaw) in enumerate(BUMPS):
        axis = [-np.sin(yaw), np.cos(yaw), 0]
        world.add_geom(
            name=f"bump_{i}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[x, 0, height - 0.04],
            size=[0.04, 0.53, 0],
            zaxis=axis,
            rgba=BARK,
        )


def build_woodland(spec):
    """Decorative trees and rocks outside the corridor, without collisions."""
    rng = np.random.default_rng(12)
    world = spec.worldbody
    for side in [-1, 1]:
        for i, x in enumerate(np.linspace(-4.2, 4.2, 12)):
            y = side * rng.uniform(1.15, 2.5)
            height = rng.uniform(0.9, 1.6)
            world.add_geom(
                name=f"trunk_{side}_{i}",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                pos=[x, y, height / 2],
                size=[0.045, height / 2, 0],
                rgba=BARK,
                contype=0,
                conaffinity=0,
            )
            for layer in range(3):
                radius = 0.32 - layer * 0.065
                world.add_geom(
                    name=f"foliage_{side}_{i}_{layer}",
                    type=mj.mjtGeom.mjGEOM_ELLIPSOID,
                    pos=[x, y, height * 0.65 + layer * 0.23],
                    size=[radius, radius, 0.32],
                    rgba=FOLIAGE if i % 2 else MOSS,
                    contype=0,
                    conaffinity=0,
                )
        for i in range(14):
            world.add_geom(
                name=f"rock_{side}_{i}",
                type=mj.mjtGeom.mjGEOM_ELLIPSOID,
                pos=[rng.uniform(-3.5, 3.5), side * rng.uniform(0.8, 1.15), 0.015],
                size=[rng.uniform(0.035, 0.09), 0.045, rng.uniform(0.025, 0.055)],
                rgba=SAGE,
                contype=0,
                conaffinity=0,
            )


def build_sensors(spec, rover):
    """Body-frame IMU (X forward, Y left, Z up) and stereo/rear RGB cameras."""
    visual = {"contype": 0, "conaffinity": 0}
    rover.add_geom(
        name="imu_housing",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.06, 0, 0.11],
        size=[0.026, 0.022, 0.009],
        mass=0.025,
        rgba=SAND,
        **visual,
    )
    rover.add_site(name="imu", pos=[-0.06, 0, 0.11], size=[0.005, 0, 0], rgba=[0, 0, 0, 0])
    for name, sensor_type in [
        ("imu_accel", mj.mjtSensor.mjSENS_ACCELEROMETER),
        ("imu_gyro", mj.mjtSensor.mjSENS_GYRO),
        ("body_velocity", mj.mjtSensor.mjSENS_VELOCIMETER),
        ("imu_orientation", mj.mjtSensor.mjSENS_FRAMEQUAT),
    ]:
        spec.add_sensor(name=name, type=sensor_type, objtype=mj.mjtObj.mjOBJ_SITE, objname="imu")
    rover.add_geom(
        name="camera_mast",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.16, 0, 0.05, 0.16, 0, 0.17],
        size=[0.009, 0, 0],
        mass=0.025,
        rgba=METAL,
        **visual,
    )
    rover.add_geom(
        name="stereo_bar",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.16, 0, 0.17],
        size=[0.025, 0.09, 0.022],
        mass=0.06,
        rgba=RUBBER,
        **visual,
    )
    rover.add_geom(
        name="rear_camera_housing",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.248, 0, 0.025],
        size=[0.014, 0.024, 0.02],
        mass=0.015,
        rgba=RUBBER,
        **visual,
    )
    for name, x, y, z, direction in [
        ("front_left", 0.191, 0.065, 0.17, 1),
        ("front_right", 0.191, -0.065, 0.17, 1),
        ("rear", -0.265, 0, 0.025, -1),
    ]:
        rover.add_geom(
            name=f"camera_{name}_lens",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[x - direction * 0.003, y, z],
            size=[0.014, 0.006, 0],
            zaxis=[direction, 0, 0],
            mass=0.005,
            rgba=LENS,
            **visual,
        )
        rover.add_camera(
            name=name,
            pos=[x + direction * 0.004, y, z],
            xyaxes=[0, -direction, 0, 0, 0, 1],
            fovy=65,
            resolution=[640, 480],
        )


def build_robot(spec):
    rover = spec.worldbody.add_body(name="rover", pos=SPAWN)
    rover.add_freejoint(name="rover_free")
    rover.add_geom(
        name="chassis",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.25, 0.15, 0.045],
        mass=2.5,
        rgba=SAND,
        contype=2,
        conaffinity=1,
    )
    rover.add_geom(
        name="battery_cover",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[-0.025, 0, 0.073],
        size=[0.16, 0.13, 0.028],
        mass=0.3,
        rgba=OLIVE,
        contype=0,
        conaffinity=0,
    )
    rover.add_geom(
        name="front_arrow",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.205, 0, 0.048],
        size=[0.018, 0.06, 0.003],
        mass=0,
        rgba=OLIVE,
        contype=0,
        conaffinity=0,
    )
    build_sensors(spec, rover)
    for i, name in enumerate(WHEELS):
        x = 0.17 if i < 2 else -0.17
        y = TRACK / 2 if i % 2 == 0 else -TRACK / 2
        suspension = rover.add_body(name=f"suspension_{name}", pos=[x, y, -0.08])
        suspension.add_joint(
            name=f"suspension_{name}",
            type=mj.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            limited=True,
            range=[-0.03, 0.035],
            stiffness=[450, 0, 0],
            damping=[10, 0, 0],
            armature=0.002,
        )
        suspension.add_geom(
            name=f"strut_{name}",
            type=mj.mjtGeom.mjGEOM_CAPSULE,
            fromto=[0, 0, 0, 0, 0, 0.075],
            size=[0.012, 0, 0],
            mass=0.02,
            rgba=METAL,
            contype=0,
            conaffinity=0,
        )
        wheel = suspension.add_body(name=f"wheel_{name}")
        wheel.add_joint(
            name=f"axle_{name}",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            damping=[0.008, 0, 0],
            armature=0.001,
        )
        wheel.add_geom(
            name=f"tire_{name}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[WHEEL_RADIUS, 0.025, 0],
            zaxis=[0, 1, 0],
            mass=0.18,
            rgba=RUBBER,
            contype=2,
            conaffinity=1,
            friction=[1.0, 0.005, 0.0001],
            condim=4,
        )
        # Off-axis spokes make wheel rotation visible without extra collisions.
        sign = 1 if y > 0 else -1
        wheel.add_geom(
            name=f"hub_{name}",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            pos=[0, sign * 0.026, 0],
            size=[0.035, 0.002, 0],
            zaxis=[0, 1, 0],
            mass=0,
            rgba=OLIVE,
            contype=0,
            conaffinity=0,
        )
        wheel.add_geom(
            name=f"spoke_{name}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.025, sign * 0.0285, 0],
            size=[0.035, 0.001, 0.006],
            mass=0,
            rgba=SAND,
            contype=0,
            conaffinity=0,
        )
        spec.add_actuator(
            name=f"drive_{name}",
            target=f"axle_{name}",
            trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-12, 12],
            forcelimited=True,
            forcerange=[-MAX_DRIVE_TORQUE, MAX_DRIVE_TORQUE],
        ).set_to_velocity(kv=1.0)


def build_spec(terrain="course"):
    spec = mj.MjSpec()
    spec.modelname = "Mobile rover"
    spec.compiler.degree = False
    spec.option.timestep = 0.001
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0, 0, -9.81]
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.default.geom.contype = 1
    spec.default.geom.conaffinity = 2
    spec.default.geom.solref = [0.012, 1]
    spec.default.geom.friction = [0.9, 0.005, 0.0001]
    spec.stat.center = [0, 0, 0.2]
    spec.stat.extent = 7
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.add_texture(
        name="sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=SKY[:3],
        width=32,
        height=32,
    )
    spec.visual.rgba.haze[:] = SKY
    spec.worldbody.add_light(pos=[-2, -3, 5], dir=[0.3, 0.4, -1], diffuse=[0.8, 0.78, 0.70])
    build_terrain(spec, terrain)
    build_robot(spec)
    build_woodland(spec)
    return spec
