"""Time-quantized velocity lattice transitions with continuous endpoint poses and speeds."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import comb

import numpy as np
from scipy.integrate import quad

from .scenario import EPS, Robot


def evaluate(control, u):
    u = np.asarray(u)[..., None]
    degree = len(control) - 1
    i = np.arange(degree + 1)
    weights = np.array([comb(degree, k) for k in i]) * u**i * (1 - u)**(degree - i)
    return weights @ control


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def magnitude(vector):
    return np.linalg.norm(vector, axis=-1)


def multiply_bounds(a, b, c, d):
    products = np.stack((a * c, a * d, b * c, b * d))
    return products.min(axis=0), products.max(axis=0)


@dataclass(frozen=True)
class Geometry:
    control: np.ndarray
    reverse: bool = False

    @cached_property
    def derivatives(self):
        parts = [self.control]
        for _ in range(4):
            previous = parts[-1]
            parts.append((len(previous) - 1) * np.diff(previous, axis=0) if len(previous) > 1
                         else np.zeros((1, 2)))
        return parts

    @cached_property
    def extremes(self):
        return np.asarray([magnitude(control).max() for control in self.derivatives])

    @cached_property
    def endpoint_slopes(self):
        return magnitude(evaluate(self.derivatives[1], [0.0, 1.0]))

    @cached_property
    def length(self):
        if len(self.control) == 2:
            return float(magnitude(self.control[1] - self.control[0]))
        return quad(lambda u: magnitude(evaluate(self.derivatives[1], u)), 0, 1, epsabs=1e-9)[0]

    def yaw_at(self, u):
        tangent = evaluate(self.derivatives[1], u)
        direction = -tangent if self.reverse else tangent
        return np.arctan2(direction[..., 1], direction[..., 0])

    def interval_bounds(self, u0, u1):
        """Bound the norm of p', tangential p'', and the first two yaw derivatives."""
        midpoint = (u0 + u1) / 2
        width = (u1 - u0) / 2
        a, b, c = (evaluate(control, midpoint) for control in self.derivatives[1:4])
        na, nb, nc = magnitude(a), magnitude(b), magnitude(c)
        ea, eb, ec = (width * maximum for maximum in self.extremes[2:5])
        lo = na - ea
        hi = na + ea
        # The derivative-control hull stays in this positive projection half-space.
        axis = self.control[-1] - self.control[0]
        projection = min(self.derivatives[1] @ (axis / magnitude(axis)))
        lo = np.maximum(lo, projection)
        if np.any(lo <= EPS):
            return None
        dot = np.sum(a * b, axis=-1)
        uncertainty = ea * nb + na * eb + ea * eb
        tangent_low, tangent_high = multiply_bounds(dot - uncertainty, dot + uncertainty, 1 / hi, 1 / lo)
        cross_ab = np.abs(cross(a, b)) + uncertainty
        cross_ac = np.abs(cross(a, c)) + ea * nc + na * ec + ea * ec
        yaw_rate = cross_ab / lo**2
        yaw_accel = cross_ac / lo**2 + 2 * cross_ab * (np.abs(dot) + uncertainty) / lo**4
        return lo, hi, tangent_low, tangent_high, yaw_rate, yaw_accel

    def swept_samples(self, radius, clearance):
        u = np.linspace(0, 1, 65)
        bounds = self.interval_bounds(u[:-1], u[1:])
        if bounds is None:
            return None
        _, position_rate, _, _, yaw_rate, _ = bounds
        rate = float(np.max(position_rate + radius * yaw_rate))
        intervals = int(np.clip(np.ceil(rate / clearance), 32, 512))
        u = np.linspace(0, 1, intervals + 1)
        return evaluate(self.control, u), self.yaw_at(u), rate / (2 * intervals)


def smooth_geometry(a, corner, b):
    """Quintic Bézier corner with zero curvature where it meets straight travel."""
    incoming, outgoing = corner - a, b - corner
    if abs(cross(incoming, outgoing)) <= EPS:
        return None
    if np.dot(incoming, outgoing) < -0.5 * magnitude(incoming) * magnitude(outgoing):
        return None
    control = np.array([a, a + 0.4 * incoming, a + 0.8 * incoming,
                        b - 0.8 * outgoing, b - 0.4 * outgoing, b])
    return Geometry(control)


def timing_coefficients(start_slope, end_slope):
    return np.array([start_slope, 3 - 2 * start_slope - end_slope, start_slope + end_slope - 2])


def timing_at(q, coefficients):
    a, b, c = coefficients
    return q * (a + q * (b + c * q)), a + q * (2 * b + 3 * c * q), 2 * b + 6 * c * q


@dataclass(frozen=True)
class VelocityMove:
    geometry: Geometry
    coefficients: np.ndarray
    ticks: int
    tick: float
    speed_bound: float
    angular_bound: float

    @property
    def duration(self):
        return self.ticks * self.tick

    @property
    def length(self):
        return self.geometry.length

    @property
    def times(self):
        return np.array([0.0, self.duration])

    def at(self, time):
        q = np.clip(np.asarray(time) / self.duration, 0, 1)
        u, rate, _ = timing_at(q, self.coefficients)
        u = np.clip(u, 0, 1)
        position = evaluate(self.geometry.control, u)
        speed = magnitude(evaluate(self.geometry.derivatives[1], u)) * np.maximum(rate, 0) / self.duration
        return position, speed

    def yaw_at(self, time):
        q = np.clip(np.asarray(time) / self.duration, 0, 1)
        u = timing_at(q, self.coefficients)[0]
        return self.geometry.yaw_at(np.clip(u, 0, 1))

    def straight_acceleration(self, time):
        q = np.clip(np.asarray(time) / self.duration, 0, 1)
        rate = timing_at(q, self.coefficients)[2] / self.duration**2
        return rate[:, None] * (self.geometry.control[-1] - self.geometry.control[0])


def certify(geometry, coefficients, duration, limits):
    """Test limits for whole intervals using derivative bounds of geometry and timing."""
    cap, acceleration, brake, angular_speed, angular_accel = limits
    curved = len(geometry.control) > 2
    q = np.linspace(0, 1, 33) if curved else np.array([0.0, 1.0])
    _, b, c = coefficients
    vertex = np.clip(-b / (3 * c), q[:-1], q[1:]) if c else q[:-1]
    u, rate, accel = timing_at(q, coefficients)
    middle = timing_at(vertex, coefficients)[1]
    low = np.minimum(np.minimum(rate[:-1], rate[1:]), middle)
    high = np.maximum(np.maximum(rate[:-1], rate[1:]), middle)
    if low.min() < -EPS:
        return None
    rate_low, rate_high = np.maximum(low, 0) / duration, high / duration
    accel_low = np.minimum(accel[:-1], accel[1:]) / duration**2
    accel_high = np.maximum(accel[:-1], accel[1:]) / duration**2
    if curved:
        bounds = geometry.interval_bounds(np.clip(u[:-1], 0, 1), np.clip(u[1:], 0, 1))
        if bounds is None:
            return None
        speed_low, speed_high, tangent_low, tangent_high, yaw_rate, yaw_accel = bounds
    else:
        speed_low = speed_high = geometry.length
        tangent_low = tangent_high = yaw_rate = yaw_accel = np.zeros_like(rate_low)
    speed = float(np.max(speed_high * rate_high))
    omega = float(np.max(yaw_rate * rate_high))
    if speed > cap + EPS or omega > angular_speed + EPS:
        return None
    a0, a1 = multiply_bounds(tangent_low, tangent_high, rate_low**2, rate_high**2)
    b0, b1 = multiply_bounds(speed_low, speed_high, accel_low, accel_high)
    alpha = yaw_accel * rate_high**2 + yaw_rate * np.maximum(-accel_low, accel_high)
    if ((a0 + b0).min() < -brake - EPS or (a1 + b1).max() > acceleration + EPS
            or alpha.max() > angular_accel + EPS):
        return None
    return speed, omega


@lru_cache(maxsize=65_536)
def schedule(relative, v0, v1, tick, horizon, limits):
    geometry = Geometry(np.asarray(relative))
    slopes = np.array([v0, v1]) / geometry.endpoint_slopes
    start = max(1, int(np.ceil(geometry.length / (limits[0] * tick) - EPS)))
    end = min(horizon, int(np.floor(6 / (slopes.sum() * tick) + EPS))) if slopes.sum() else horizon
    for ticks in range(start, end + 1):
        duration = ticks * tick
        coefficients = timing_coefficients(*(slopes * duration))
        bounds = certify(geometry, coefficients, duration, limits)
        if bounds is not None:
            return tuple(coefficients), ticks, *bounds
    return None


@dataclass(frozen=True)
class VelocityEdge:
    """An untimed graph edge with an admissible duration bound for A*."""

    geometry: Geometry
    robot: Robot
    cap: float
    start: float
    end: float
    tick: float
    horizon: int

    @property
    def length(self):
        return self.geometry.length

    @property
    def ticks(self):
        return max(1, int(np.ceil(self.length / (self.cap * self.tick) - EPS)))

    def resolve(self):
        return velocity_profile(self.geometry, self.robot, self.cap, self.start, self.end, self.tick, self.horizon)


def velocity_profile(geometry, robot, cap, start, end, tick, horizon):
    limits = (cap, robot.acceleration, robot.deceleration, robot.angular_limits[0], min(robot.angular_limits[1:]))
    relative = tuple(map(tuple, geometry.control - geometry.control[0]))
    result = schedule(relative, abs(start), abs(end), tick, horizon, limits)
    if result is None:
        return None
    coefficients, ticks, speed_bound, angular_bound = result
    return VelocityMove(geometry, np.array(coefficients), ticks, tick, speed_bound, angular_bound)
