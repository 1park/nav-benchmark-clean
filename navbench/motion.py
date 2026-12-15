"""Rest-to-rest edge profiles with asymmetric longitudinal acceleration limits."""

from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import shapely as sh
from scipy.optimize import brentq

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


def fastest_profile(length, robot, restrictions, initial, final):
    """Propagate boundary and zone speed bounds, then insert accel/cruise/brake phases."""
    marks = sorted({0.0, length, *(s for lo, hi, _ in restrictions for s in (lo, hi))})
    point_caps = [min([robot.speed] + [v for lo, hi, v in restrictions if lo - EPS <= s <= hi + EPS])
                  for s in marks]
    speeds = np.square(point_caps)
    endpoints = np.square([initial, final])
    if np.any(endpoints > speeds[[0, -1]] + EPS):
        return None
    speeds[[0, -1]] = endpoints
    for i, distance in enumerate(np.diff(marks)):
        speeds[i + 1] = min(speeds[i + 1], speeds[i] + 2 * robot.acceleration * distance)
    for i in range(len(marks) - 2, -1, -1):
        speeds[i] = min(speeds[i], speeds[i + 1] + 2 * robot.deceleration * (marks[i + 1] - marks[i]))
    if np.any(speeds[[0, -1]] < endpoints - EPS):
        return None
    times, distances, velocities, accelerations = [0.0], [0.0], [initial], []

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
    return np.array(times), np.array(distances), np.array(velocities), np.array(accelerations)


def profile(start, end, robot, zones, tick):
    length = float(np.linalg.norm(end - start))
    times, distances, velocities, accelerations = fastest_profile(length, robot, zone_intervals(start, end, zones), 0, 0)
    # A rest-to-rest action may stretch time without changing either endpoint speed.
    ticks = max(1, int(np.ceil(times[-1] / tick - EPS)))
    scale = ticks * tick / times[-1]
    return Motion(start, end, times * scale, distances, velocities / scale, accelerations / scale**2, ticks)


def straight_lattice_profile(start, end, robot, restrictions, initial, final, tick, horizon):
    length = float(np.linalg.norm(end - start))
    fastest = fastest_profile(length, robot, restrictions, initial, final)
    if fastest is None:
        return None
    times, distances, speeds, accelerations = fastest
    ticks = max(1, int(np.ceil((times[-1] - EPS) / tick)))
    if ticks > horizon:
        return None
    duration = ticks * tick
    if abs(times[-1] - duration) < EPS:
        return Motion(start, end, times, distances, speeds, accelerations, ticks)

    a, b = robot.acceleration, robot.deceleration

    def slowest_marks(span, v0, v1):
        return np.clip([v0 / (2 * b), span - v1 / (2 * a),
                        (v0 - v1 + 2 * a * span) / (2 * (a + b))], 0, span)

    def fit(marks, fast, slow, desired):
        ds = np.diff(marks)

        def timing(weight):
            speed = np.sqrt(np.maximum((1 - weight) * fast + weight * slow, 0))
            denom = speed[:-1] + speed[1:]
            segments = np.divide(2 * ds, denom, out=np.full_like(ds, np.inf), where=denom > 0)
            return segments, speed

        if timing(1)[0].sum() < desired:
            return None
        weight = brentq(lambda value: timing(value)[0].sum() - desired, 0, 1, xtol=1e-12, rtol=1e-14)
        return timing(weight)[1]

    # Put the clock-alignment slack in only part of a cruise phase when possible.
    # The rest of the edge can still cruise at its physical speed limit.
    delay = duration - times[-1]
    order = np.argsort(-np.diff(distances))
    for i in order:
        if abs(accelerations[i]) > EPS:
            continue
        width = distances[i + 1] - distances[i]
        lo = distances[i] + width / 4
        span = width / 2
        if span < EPS or speeds[i] < EPS:
            continue
        v = speeds[i] ** 2
        local = np.unique(np.r_[0, span, slowest_marks(span, v, v)])
        local = local[np.r_[True, np.diff(local) > 1e-12]]
        local[-1] = span
        slow = np.maximum.reduce((np.zeros_like(local), v - 2 * b * local, v - 2 * a * (span - local)))
        fitted = fit(local, np.full(len(local), v), slow, span / speeds[i] + delay)
        if fitted is not None:
            marks = np.r_[distances[:i + 1], lo + local, distances[i + 1:]]
            velocity = np.r_[speeds[:i + 1], fitted, speeds[i + 1:]]
            break
    else:
        v0, v1 = initial**2, final**2
        marks = np.unique(np.r_[distances, slowest_marks(length, v0, v1)])
        marks = marks[np.r_[True, np.diff(marks) > 1e-12]]
        marks[-1] = length
        fast = np.interp(marks, distances, speeds**2)
        slow = np.maximum.reduce((np.zeros_like(marks), v0 - 2 * b * marks, v1 - 2 * a * (length - marks)))
        velocity = fit(marks, fast, slow, duration)
        if velocity is None:
            return None

    ds = np.diff(marks)
    segments = 2 * ds / (velocity[:-1] + velocity[1:])
    return Motion(start, end, np.r_[0, np.cumsum(segments)], marks, velocity,
                  np.diff(velocity**2) / (2 * ds), ticks)


@dataclass(frozen=True)
class Turn:
    position: np.ndarray
    yaw: float
    angle: float
    angular: Motion
    circle_gap: float | None = None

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


@lru_cache(maxsize=4096)
def angular_profile(limits, angle, tick):
    speed, acceleration, deceleration = limits
    angular = SimpleNamespace(speed=speed, acceleration=acceleration, deceleration=deceleration)
    return profile(np.zeros(2), np.array([angle, 0.0]), angular, [], tick)


def turn_profile(position, yaw, angle, robot, tick, circle_gap=None):
    return Turn(position, yaw, angle, angular_profile(robot.angular_limits, angle, tick), circle_gap)
