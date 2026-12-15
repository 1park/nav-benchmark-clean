"""Rest-to-rest edge profiles with asymmetric longitudinal acceleration limits."""

from dataclasses import dataclass, replace

import numpy as np
import shapely as sh

from .scenario import EPS


def minkowski(a, b):
    return sh.MultiPoint((a[:, None] + b).reshape(-1, 2)).convex_hull


def expand_zones(robot, zones):
    return [(minkowski(np.asarray(sh.box(*box).exterior.coords)[:-1], -robot.vertices), limit)
            for box, limit in zones]


def zone_intervals(start, end, zones):
    line = sh.LineString([start, end])
    direction = end - start
    length = line.length
    intervals = []
    for expanded, limit in zones:
        crossing = sh.intersection(line, expanded)
        if crossing.is_empty:
            continue
        points = sh.get_coordinates(crossing)
        projected = np.clip((points - start) @ direction / length, 0, length)
        intervals.append((float(projected.min()), float(projected.max()), limit))
    return intervals


@dataclass(frozen=True)
class Motion:
    start: np.ndarray
    end: np.ndarray
    times: np.ndarray
    distances: np.ndarray
    speeds: np.ndarray
    accelerations: np.ndarray
    ticks: int

    @property
    def duration(self):
        return self.times[-1]

    @property
    def length(self):
        return self.distances[-1]

    def at(self, time):
        times = np.clip(np.asarray(time, dtype=float), 0, self.duration)
        i = np.clip(np.searchsorted(self.times, times, side="right") - 1, 0, len(self.accelerations) - 1)
        dt = times - self.times[i]
        distance = self.distances[i] + self.speeds[i] * dt + 0.5 * self.accelerations[i] * dt**2
        speed = self.speeds[i] + self.accelerations[i] * dt
        return self.start + (distance / self.length)[..., None] * (self.end - self.start), np.maximum(speed, 0)


def profile(start, end, robot, zones, tick):
    """Propagate speed bounds in both directions, then insert accel/cruise/brake phases."""
    length = float(np.linalg.norm(end - start))
    restrictions = zone_intervals(start, end, zones)
    marks = sorted({0.0, length, *(s for lo, hi, _ in restrictions for s in (lo, hi))})
    point_caps = [min([robot.speed] + [v for lo, hi, v in restrictions if lo - EPS <= s <= hi + EPS])
                  for s in marks]
    speeds = np.square(point_caps)
    speeds[0] = speeds[-1] = 0
    for i, distance in enumerate(np.diff(marks)):
        speeds[i + 1] = min(speeds[i + 1], speeds[i] + 2 * robot.acceleration * distance)
    for i in range(len(marks) - 2, -1, -1):
        speeds[i] = min(speeds[i], speeds[i + 1] + 2 * robot.deceleration * (marks[i + 1] - marks[i]))
    times, distances, velocities, accelerations = [0.0], [0.0], [0.0], []

    def phase(duration, distance, speed, acceleration):
        if duration <= 1e-12:
            return
        times.append(times[-1] + duration)
        distances.append(distance)
        velocities.append(speed)
        accelerations.append(acceleration)

    accel, brake = robot.acceleration, robot.deceleration
    for i, (left, right) in enumerate(zip(marks[:-1], marks[1:], strict=True)):
        if right - left <= 1e-12:
            continue
        middle = (left + right) / 2
        cap = min([robot.speed] + [v for lo, hi, v in restrictions if lo <= middle <= hi])
        v0, v1 = np.sqrt(speeds[i:i + 2])
        peak = min(cap, np.sqrt((2 * accel * brake * (right - left) + brake * v0**2 + accel * v1**2)
                                / (accel + brake)))
        up_end = left + (peak**2 - v0**2) / (2 * accel)
        down_start = right - (peak**2 - v1**2) / (2 * brake)
        phase((peak - v0) / accel, up_end, peak, accel)
        phase((down_start - up_end) / peak, down_start, peak, 0.0)
        phase((peak - v1) / brake, right, v1, -brake)
    # Fit the synchronized schedule by stretching time, which reduces speed and acceleration.
    ticks = max(1, int(np.ceil(times[-1] / tick - EPS)))
    scale = ticks * tick / times[-1]
    return Motion(start, end, np.array(times) * scale, np.array(distances), np.array(velocities) / scale,
                  np.array(accelerations) / scale**2, ticks)


@dataclass(frozen=True)
class Turn:
    position: np.ndarray
    yaw: float
    angle: float
    angular: Motion

    length = 0.0

    @property
    def times(self):
        return self.angular.times

    @property
    def ticks(self):
        return self.angular.ticks

    def at(self, time):
        return np.broadcast_to(self.position, (len(time), 2)), np.zeros(len(time))

    def yaw_at(self, time):
        displacement, _ = self.angular.at(time)
        return self.yaw + displacement[:, 0]


def turn_profile(position, yaw, angle, robot, tick):
    speed, acceleration, deceleration = robot.angular_limits
    angular_robot = replace(robot, speed=speed, acceleration=acceleration, deceleration=deceleration)
    angular = profile(np.zeros(2), np.array([angle, 0.0]), angular_robot, [], tick)
    return Turn(position, yaw, angle, angular)
