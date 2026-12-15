"""Forward corner primitives with bounded linear and angular motion."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad

from .scenario import EPS


def parameter(t):
    u = t**3 * (10 + t * (-15 + 6 * t))
    du = 30 * t**2 * (1 - t)**2
    ddu = 60 * t * (1 - t) * (1 - 2 * t)
    return u, du, ddu


@dataclass(frozen=True)
class Quadratic:
    points: np.ndarray

    @property
    def first(self):
        return 2 * (self.points[1] - self.points[0])

    @property
    def second(self):
        return 2 * (self.points[2] - 2 * self.points[1] + self.points[0])

    def at(self, u):
        u = np.asarray(u)[..., None]
        position = self.points[0] + u * (self.first + 0.5 * u * self.second)
        tangent = self.first + u * self.second
        return position, tangent

    def tangent_bounds(self, low, high):
        _, left = self.at(low)
        _, right = self.at(high)
        second = self.second
        nearest = np.clip(-np.dot(self.first, second) / np.dot(second, second), low, high)
        _, closest = self.at(nearest)
        return (np.linalg.norm(closest, axis=-1),
                np.maximum(np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)))

    def yaw_at(self, u):
        _, tangent = self.at(u)
        return np.arctan2(tangent[..., 1], tangent[..., 0])

    @property
    def cross(self):
        a, b = self.first, self.second
        return abs(float(a[0] * b[1] - a[1] * b[0]))

    def footprint_speed_bound(self, radius):
        minimum, maximum = self.tangent_bounds(0.0, 1.0)
        return maximum + radius * self.cross / minimum**2


@dataclass(frozen=True)
class Curve:
    geometry: Quadratic
    ticks: int
    tick: float
    length: float
    speed_bound: float
    angular_bound: float

    @property
    def times(self):
        return np.array([0.0, self.ticks * self.tick])

    def _parameter(self, time):
        duration = self.ticks * self.tick
        u, speed, _ = parameter(np.clip(np.asarray(time) / duration, 0, 1))
        return u, speed / duration

    def at(self, time):
        u, du = self._parameter(time)
        position, tangent = self.geometry.at(u)
        return position, np.linalg.norm(tangent, axis=-1) * du

    def yaw_at(self, time):
        u, _ = self._parameter(time)
        return self.geometry.yaw_at(u)


def curve_geometry(start, corner, end):
    geometry = Quadratic(np.array([start, corner, end]))
    if geometry.cross < EPS:
        return None
    minimum, _ = geometry.tangent_bounds(0.0, 1.0)
    if minimum < EPS:
        return None
    return geometry


def curve_profile(geometry, robot, speed_cap, tick):
    """Use interval bounds of the smooth timing law to avoid limit violations."""
    q = np.linspace(0.0, 1.0, 33)
    u, du, ddu = parameter(q)
    minimum, maximum = geometry.tangent_bounds(u[:-1], u[1:])
    phase_speed = np.maximum(du[:-1], du[1:])
    phase_accel = np.maximum(np.abs(ddu[:-1]), np.abs(ddu[1:]))
    phase_speed[(q[:-1] <= 0.5) & (0.5 <= q[1:])] = 1.875
    for critical in ((3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6):
        phase_accel[(q[:-1] <= critical) & (critical <= q[1:])] = 10 / np.sqrt(3)

    curvature = geometry.cross / minimum**2  # absolute heading change per unit u
    curvature_rate = 2 * geometry.cross * np.linalg.norm(geometry.second) / minimum**3
    omega = float(np.max(curvature * phase_speed))
    alpha = float(np.max(curvature_rate * phase_speed**2 + curvature * phase_accel))
    velocity = float(np.max(maximum * phase_speed))
    acceleration = float(np.max(np.linalg.norm(geometry.second) * phase_speed**2 + maximum * phase_accel))
    angular_speed, angular_accel, angular_brake = robot.angular_limits
    lateral = float(np.max(maximum * phase_speed**2 * curvature))
    minimum_time_from_turn = np.sqrt(lateral / robot.centripetal_limit) if robot.centripetal_limit else 0.0
    duration = max(minimum_time_from_turn, velocity / speed_cap, np.sqrt(acceleration / min(robot.acceleration, robot.deceleration)),
                   omega / angular_speed, np.sqrt(alpha / min(angular_accel, angular_brake)))
    ticks = max(1, int(np.ceil(duration / tick)))
    length = quad(lambda value: np.linalg.norm(geometry.at(value)[1]), 0, 1)[0]
    return Curve(geometry, ticks, tick, length, velocity / (ticks * tick), omega / (ticks * tick))
