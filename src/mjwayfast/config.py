"""Serializable configuration; seeds identify worlds and their dataset split."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SceneConfig:
    seed: int = 0
    obstacles: bool = True
    patches: bool = True
    gnss_std: float = 0.02
    compass_std: float = 0.015
    compass_bias: float = 0.025
    gyro_std: float = 0.003
    accel_std: float = 0.03
    timestep: float = 0.001


@dataclass(frozen=True)
class CollectionConfig:
    duration: float = 30.0
    imu_hz: int = 100
    nav_hz: int = 10
    camera_hz: int = 2
    width: int = 424
    height: int = 240
    renderer: str = "ray"
    stereo: bool = False

    def validate(self, timestep):
        if self.duration <= 0 or min(self.width, self.height) < 16:
            raise ValueError("duration must be positive and image dimensions at least 16")
        for hz in [self.imu_hz, self.nav_hz, self.camera_hz]:
            if hz <= 0 or abs(round(1 / timestep / hz) * timestep * hz - 1) > 1e-8:
                raise ValueError("sensor periods must be integer multiples of the physics timestep")
        if self.imu_hz % self.nav_hz or self.nav_hz % self.camera_hz:
            raise ValueError("IMU, navigation and camera rates must divide each other")
        if self.renderer not in ("ray", "gl"):
            raise ValueError("renderer must be ray or gl")


def split_for_seed(seed):
    """All episodes of a world belong to one split, including repeated recordings."""
    return "train" if seed % 10 < 8 else "val" if seed % 10 == 8 else "test"
