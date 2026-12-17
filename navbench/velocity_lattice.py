"""Time-quantized velocity lattice transitions with continuous endpoint poses and speeds."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import ceil, comb, sqrt

import numpy as np
from scipy.integrate import quad

from .motion import straight_lattice_profile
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
    def chord(self):
        return float(magnitude(self.control[-1] - self.control[0]))

    @cached_property
    def heading_change(self):
        yaw = self.yaw_at(np.array([0.0, 1.0]))
        return abs(float(np.arctan2(np.sin(yaw[1] - yaw[0]), np.cos(yaw[1] - yaw[0]))))

    @cached_property
    def length(self):
        if len(self.control) == 2:
            return self.chord
        return quad(lambda u: magnitude(evaluate(self.derivatives[1], u)), 0, 1, epsabs=1e-9)[0]

    def yaw_at(self, u):
        tangent = evaluate(self.derivatives[1], u)
        direction = -tangent if self.reverse else tangent
        return np.arctan2(direction[..., 1], direction[..., 0])

    def interval_bounds(self, u0, u1, bound_jerk=False):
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
        cross_ab = cross(a, b)
        cross_ac = cross(a, c)
        error_ac = ea * nc + na * ec + ea * ec
        yaw_low, yaw_high = multiply_bounds(cross_ab - uncertainty, cross_ab + uncertainty, 1 / hi**2, 1 / lo**2)
        alpha_low, alpha_high = multiply_bounds(cross_ac - error_ac, cross_ac + error_ac, 1 / hi**2, 1 / lo**2)
        product_low, product_high = multiply_bounds(cross_ab - uncertainty, cross_ab + uncertainty,
                                                    dot - uncertainty, dot + uncertainty)
        correction_low, correction_high = multiply_bounds(product_low, product_high, 2 / hi**4, 2 / lo**4)
        speed_second = None
        if bound_jerk:
            # Bound the second derivative of ||p'(u)||.
            speed_second = ((nb + eb)**2 + hi * (nc + ec)) / lo + (np.abs(dot) + uncertainty)**2 / lo**3
        return (lo, hi, tangent_low, tangent_high, yaw_low, yaw_high,
                alpha_low - correction_high, alpha_high - correction_low, speed_second)

    def swept_samples(self, radius, clearance):
        u = np.linspace(0, 1, 65)
        bounds = self.interval_bounds(u[:-1], u[1:])
        if bounds is None:
            return None
        _, position_rate, _, _, yaw_low, yaw_high, _, _, _ = bounds
        rate = float(np.max(position_rate + radius * np.maximum(-yaw_low, yaw_high)))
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


def zero_acceleration_timing(start_slope, end_slope):
    return np.array([start_slope, 0.0,
                     10 - 6 * start_slope - 4 * end_slope,
                     -15 + 8 * start_slope + 7 * end_slope,
                     6 - 3 * start_slope - 3 * end_slope])


def timing_at(q, coefficients):
    if len(coefficients) == 3:
        a, b, c = coefficients
        return q * (a + q * (b + c * q)), a + q * (2 * b + 3 * c * q), 2 * b + 6 * c * q
    a, b, c, d, e = coefficients
    return (q * (a + q * (b + q * (c + q * (d + e * q)))),
            a + q * (2 * b + q * (3 * c + q * (4 * d + 5 * e * q))),
            2 * b + q * (6 * c + q * (12 * d + 20 * e * q)))


def timing_extrema(q, coefficients):
    _, speed, acceleration = timing_at(q, coefficients)
    vmin = np.minimum(speed[:-1], speed[1:])
    vmax = np.maximum(speed[:-1], speed[1:])
    amin = np.minimum(acceleration[:-1], acceleration[1:])
    amax = np.maximum(acceleration[:-1], acceleration[1:])
    if len(coefficients) == 3:
        _, b, c = coefficients
        if c:
            critical = timing_at(np.clip(-b / (3 * c), q[:-1], q[1:]), coefficients)[1]
            vmin = np.minimum(vmin, critical)
            vmax = np.maximum(vmax, critical)
    else:
        _, b, c, d, e = coefficients
        for polynomial, derivative, low, high in (([2 * b, 6 * c, 12 * d, 20 * e], 1, vmin, vmax),
                                                    ([6 * c, 24 * d, 60 * e], 2, amin, amax)):
            for root in np.polynomial.polynomial.polyroots(polynomial):
                if abs(root.imag) < EPS and 0 < root.real < 1:
                    point = float(root.real)
                    index = np.searchsorted(q, point, side="right") - 1
                    value = timing_at(point, coefficients)[derivative]
                    low[index] = min(low[index], value)
                    high[index] = max(high[index], value)
    return vmin, vmax, amin, amax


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



def required_duration(geometry, coefficients, limits, restrictions=()):
    """Bound whole-interval motion limits in normalized time."""
    cap, acceleration, brake, angular_speed, angular_accel, lateral, jerk = limits
    q = np.linspace(0, 1, 33)
    u = timing_at(q, coefficients)[0]
    low, high, accel_low, accel_high = timing_extrema(q, coefficients)
    if low.min() < -EPS:
        return np.inf, 0.0, 0.0
    rate_low, rate_high = np.maximum(low, 0), high
    bound_jerk = np.isfinite(jerk)
    bounds = geometry.interval_bounds(np.clip(u[:-1], 0, 1), np.clip(u[1:], 0, 1), bound_jerk)
    if bounds is None:
        return np.inf, 0.0, 0.0
    speed_low, speed_high, tangent_low, tangent_high, yaw_low, yaw_high, alpha_low, alpha_high, speed_second = bounds
    yaw_rate = np.maximum(-yaw_low, yaw_high)
    normalized_speeds = speed_high * rate_high
    speed = float(np.max(normalized_speeds))
    local_caps = np.full_like(normalized_speeds, cap)
    for start, end, limit in restrictions:
        covered = (u[:-1] <= end + EPS) & (u[1:] >= start - EPS)
        local_caps[covered] = np.minimum(local_caps[covered], limit)
    omega = float(np.max(yaw_rate * rate_high))
    centripetal = float(np.max(speed_high * yaw_rate * rate_high**2))
    a0, a1 = multiply_bounds(tangent_low, tangent_high, rate_low**2, rate_high**2)
    b0, b1 = multiply_bounds(speed_low, speed_high, accel_low, accel_high)
    alpha0, alpha1 = multiply_bounds(alpha_low, alpha_high, rate_low**2, rate_high**2)
    alpha2, alpha3 = multiply_bounds(yaw_low, yaw_high, accel_low, accel_high)
    alpha = float(np.max(np.maximum(-(alpha0 + alpha2), alpha1 + alpha3)))
    elapsed = max(float(np.max(normalized_speeds / local_caps)), omega / angular_speed, sqrt(centripetal / lateral),
                  sqrt(max(0, float((a1 + b1).max())) / acceleration),
                  sqrt(max(0, -float((a0 + b0).min())) / brake), sqrt(alpha / angular_accel))
    if bound_jerk:
        _, _, cubic, quartic, quintic = coefficients
        extrema = (q[:-1], q[1:])
        if quintic:
            extrema += (np.clip(-quartic / (5 * quintic), q[:-1], q[1:]),)
        time_jerk = np.maximum.reduce([np.abs(6 * cubic + t * (24 * quartic + 60 * quintic * t))
                                      for t in extrema])
        a_bound = np.maximum(-accel_low, accel_high)
        tangent_bound = np.maximum(-tangent_low, tangent_high)
        longitudinal = (speed_second * rate_high**3 + 3 * tangent_bound * rate_high * a_bound
                        + speed_high * time_jerk)
        elapsed = max(elapsed, float(np.cbrt(longitudinal.max() / jerk)))
    return elapsed, speed, omega


def certify(geometry, coefficients, duration, limits, restrictions=()):
    cap, acceleration, brake, angular_speed, angular_accel, lateral, jerk = limits
    # Reject infeasible candidates cheaply before computing whole-interval bounds.
    q = np.linspace(0, 1, 9)
    u, rate, change = timing_at(q, coefficients)
    if rate.min() < -EPS:
        return None
    r, s, j = (evaluate(control, np.clip(u, 0, 1)) for control in geometry.derivatives[1:4])
    n = magnitude(r)
    if n.min() <= EPS:
        return None
    rate, change = rate / duration, change / duration**2
    speed = n * rate
    dot = np.sum(r * s, axis=1)
    turn = cross(r, s)
    omega = turn * rate / n**2
    linear = dot / n * rate**2 + n * change
    angular = (cross(r, j) / n**2 - 2 * turn * dot / n**4) * rate**2 + turn / n**2 * change
    if (speed.max() > cap + EPS or np.abs(omega).max() > angular_speed + EPS
            or np.abs(omega * speed).max() > lateral + EPS or linear.max() > acceleration + EPS
            or linear.min() < -brake - EPS or np.abs(angular).max() > angular_accel + EPS):
        return None
    required, max_speed, max_omega = required_duration(geometry, coefficients, limits, restrictions)
    if required > duration + EPS:
        return None
    return max_speed / duration, max_omega / duration


@lru_cache(maxsize=65_536)
def schedule(relative, v0, v1, tick, horizon, limits, restrictions=()):
    geometry = Geometry(np.asarray(relative))
    slopes = np.array([v0, v1]) / geometry.endpoint_slopes
    def candidates(duration):
        if np.isfinite(limits[-1]):
            return (zero_acceleration_timing(*(slopes * duration)),)
        cubic = timing_coefficients(*(slopes * duration))
        padded = np.r_[cubic, 0, 0]
        # Two asymmetric timing laws reach the same endpoint positions and speeds.
        bias = np.array([0.0, 0.8, -1.6, 0.8, 0.0])
        return cubic, padded + bias, padded - bias

    if not slopes.sum():
        feasible = []
        for candidate in candidates(0.0):
            required, speed, omega = required_duration(geometry, candidate, limits, restrictions)
            if np.isfinite(required):
                ticks = max(1, ceil((required - EPS) / tick))
                if ticks <= horizon:
                    feasible.append((ticks, tuple(candidate), speed / (ticks * tick), omega / (ticks * tick)))
        if feasible:
            ticks, candidate, speed, omega = min(feasible, key=lambda result: result[0])
            return candidate, ticks, speed, omega
        return None

    start = max(1, int(np.ceil(geometry.length / (limits[0] * tick) - EPS)))
    end = min(horizon, int(np.floor(6 / (slopes.sum() * tick) + EPS)))
    for ticks in range(start, end + 1):
        duration = ticks * tick
        for candidate in candidates(duration):
            bounds = certify(geometry, candidate, duration, limits, restrictions)
            if bounds is not None:
                return tuple(candidate), ticks, *bounds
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
    restrictions: tuple = ()

    @property
    def length(self):
        return self.geometry.chord

    @cached_property
    def ticks(self):
        distance = self.length
        v0, v1 = abs(self.start), abs(self.end)
        a, b = self.robot.acceleration, self.robot.deceleration
        peak = min(self.cap, sqrt((2 * a * b * distance + b * v0**2 + a * v1**2) / (a + b)))
        duration = max(distance / self.cap, (v1 - v0) / a, (v0 - v1) / b)
        if peak >= max(v0, v1):
            ramp_distance = (peak**2 - v0**2) / (2 * a) + (peak**2 - v1**2) / (2 * b)
            duration = max(duration, (peak - v0) / a + (peak - v1) / b + max(0, distance - ramp_distance) / peak)
        if len(self.geometry.control) > 2:
            delta = self.geometry.heading_change
            omega_cap, alpha, braking = self.robot.angular_limits
            omega = min(omega_cap, sqrt(2 * alpha * braking * delta / (alpha + braking)))
            if omega > EPS:
                remaining = max(0, delta - omega**2 / (2 * alpha) - omega**2 / (2 * braking))
                duration = max(duration, omega / alpha + omega / braking + remaining / omega)
        return max(1, ceil(duration / self.tick - EPS))

    def resolve(self):
        if len(self.geometry.control) == 2 and self.robot.max_jerk is None:
            start, end = self.geometry.control
            return straight_lattice_profile(start, end, self.robot, self.restrictions, abs(self.start), abs(self.end),
                                            self.tick, self.horizon)
        return velocity_profile(self.geometry, self.robot, self.cap, self.start, self.end, self.tick, self.horizon, self.restrictions)


def velocity_profile(geometry, robot, cap, start, end, tick, horizon, restrictions=()):
    limits = (cap, robot.acceleration, robot.deceleration, robot.angular_limits[0],
              min(robot.angular_limits[1:]), robot.centripetal_limit or np.inf, robot.max_jerk or np.inf)
    zone_fractions = tuple((lo / geometry.chord, hi / geometry.chord, limit) for lo, hi, limit in restrictions)
    timing = zero_acceleration_timing if robot.max_jerk is not None else timing_coefficients
    points = geometry.control - geometry.control[0]
    direction = points[1] / magnitude(points[1])
    normal = np.array([-direction[1], direction[0]])
    canonical = np.column_stack((points @ direction, points @ normal))
    if canonical[-1, 1] < 0:
        canonical[:, 1] *= -1
    relative = tuple(map(tuple, np.round(canonical, 10)))
    speeds = np.array([abs(start), abs(end)])
    result = schedule(relative, *speeds, tick, horizon, limits, zone_fractions)
    if result is not None:
        coefficients, ticks, _, _ = result
        elapsed = ticks * tick
        canonical_end = Geometry(np.asarray(relative)).endpoint_slopes
        correction = timing(speeds[0] * elapsed / geometry.endpoint_slopes[0],
                                         speeds[1] * elapsed / geometry.endpoint_slopes[1])
        baseline = timing(speeds[0] * elapsed / canonical_end[0],
                                       speeds[1] * elapsed / canonical_end[1])
        coefficients = np.array(coefficients)
        coefficients[:len(correction)] += correction - baseline
        bounds = certify(geometry, coefficients, elapsed, limits, zone_fractions)
        if bounds is not None:
            return VelocityMove(geometry, coefficients, ticks, tick, *bounds)

    # The cache only suggests a candidate; use the original geometry near a bound.
    result = schedule(tuple(map(tuple, points)), *speeds, tick, horizon, limits, zone_fractions)
    if result is None:
        return None
    coefficients, ticks, speed_bound, angular_bound = result
    return VelocityMove(geometry, np.array(coefficients), ticks, tick, speed_bound, angular_bound)
