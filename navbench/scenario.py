"""JSON scenario files and their geometry."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import shapely as sh

EPS = 1e-9
MIN_COLLISION_GAP = 10 * EPS


def positive(value, name):
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def point(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must have two finite coordinates")
    return tuple(result)


def rectangle(value, name):
    if len(value) != 4:
        raise ValueError(f"{name} must be [min_x, min_y, max_x, max_y]")
    lower = point(value[:2], name)
    upper = point(value[2:], name)
    if any(a >= b for a, b in zip(lower, upper, strict=True)):
        raise ValueError(f"{name} has nonpositive width or height")
    return (*lower, *upper)


@dataclass(frozen=True)
class Robot:
    name: str
    vertices: np.ndarray
    yaw: float
    start: tuple
    goal: tuple
    speed: float
    acceleration: float
    deceleration: float
    drive: str = "holonomic"
    allow_reverse: bool = False
    angular_limits: tuple | None = None
    smooth_corners: bool = False
    centripetal_limit: float | None = None
    goal_yaw: float | None = None
    max_jerk: float | None = None
    mass_kg: float | None = None
    max_centripetal_force_n: float | None = None

    def vertices_at(self, yaw):
        angle = np.asarray(yaw) - self.yaw
        c, s = np.cos(angle), np.sin(angle)
        x, y = self.vertices.T
        return np.stack((c[..., None] * x - s[..., None] * y, s[..., None] * x + c[..., None] * y), axis=-1)

    @property
    def radius(self):
        return float(np.linalg.norm(self.vertices, axis=1).max())

    @property
    def polygon(self):
        return sh.Polygon(self.vertices)


@dataclass(frozen=True)
class Track:
    name: str
    radius: float
    samples: np.ndarray

    def at(self, times):
        return np.column_stack([np.interp(times, self.samples[:, 0], self.samples[:, axis])
                                for axis in (1, 2)])


@dataclass(frozen=True)
class AdaptiveClearance:
    path_count: int = 5
    min_step_m: float = 0.005
    max_trials: int = 20


@dataclass(frozen=True)
class Scenario:
    name: str
    bounds: tuple
    obstacles: tuple
    zones: tuple
    robots: tuple
    tracks: tuple
    waypoints: np.ndarray
    edges: np.ndarray | None
    grid_step: float | None
    connection_radius: float | None
    tick: float
    verification_step: float
    max_ticks: int
    clearances: tuple
    objective: str
    planner: str = "rest_to_rest"
    speed_fractions: tuple = (0.0, 0.35, 0.65, 1.0)
    adaptive_clearance: AdaptiveClearance | None = None


def robot_from_json(spec):
    shape = spec["shape"]
    if shape["type"] == "ellipse":
        axes = np.array([positive(shape["length_m"], "ellipse length"),
                         positive(shape["width_m"], "ellipse width")]) / 2
        sides = 72
        theta = np.arange(sides) * 2 * np.pi / sides
        vertices = np.column_stack((np.cos(theta), np.sin(theta))) * axes / np.cos(np.pi / sides)
    elif shape["type"] == "polygon":
        vertices = np.array([point(p, "shape vertex") for p in shape["vertices_m"]])
    else:
        raise ValueError("shape.type must be ellipse or polygon")
    polygon = sh.Polygon(vertices)
    if polygon.is_empty or not polygon.is_valid or polygon.area <= EPS or not polygon.equals(polygon.convex_hull):
        raise ValueError("The footprint must be a valid convex polygon with positive area")
    if not polygon.covers(sh.Point(0, 0)):
        raise ValueError("The robot reference point (0, 0) must be inside the footprint")
    yaw = np.deg2rad(float(spec.get("yaw_deg", 0)))
    if not np.isfinite(yaw):
        raise ValueError("yaw_deg must be finite")
    drive = spec.get("motion_model", "holonomic")
    if drive not in ("holonomic", "differential"):
        raise ValueError("motion_model must be holonomic or differential")
    reverse = spec.get("allow_reverse", False)
    if type(reverse) is not bool:
        raise ValueError("allow_reverse must be true or false")
    smooth_corners = spec.get("smooth_corners", False)
    if type(smooth_corners) is not bool:
        raise ValueError("smooth_corners must be true or false")
    angular = None
    if drive == "differential":
        angular = tuple(positive(spec[key], key) for key in
                        ("max_angular_velocity_radps", "max_angular_acceleration_radps2",
                         "max_angular_deceleration_radps2"))
    elif "allow_reverse" in spec or "smooth_corners" in spec:
        raise ValueError("allow_reverse and smooth_corners require motion_model: differential")
    goal_yaw = np.deg2rad(float(spec["goal_yaw_deg"])) if "goal_yaw_deg" in spec else None
    if goal_yaw is not None and (drive != "differential" or not np.isfinite(goal_yaw)):
        raise ValueError("goal_yaw_deg requires differential motion and a finite angle")
    lateral = spec.get("max_accel_centripetal")
    force = spec.get("max_centripetal_force_n")
    mass = spec.get("mass_kg")
    jerk = spec.get("max_jerk_mps3")
    if drive != "differential" and any(value is not None for value in (lateral, force, jerk)):
        raise ValueError("Centripetal limits and max_jerk_mps3 require differential motion")
    lateral = positive(lateral, "max_accel_centripetal") if lateral is not None else None
    mass = positive(mass, "mass_kg") if mass is not None else None
    jerk = positive(jerk, "max_jerk_mps3") if jerk is not None else None
    if force is not None:
        force = positive(force, "max_centripetal_force_n")
        if mass is None:
            raise ValueError("max_centripetal_force_n requires total mass_kg")
        force_acceleration = positive(force / mass, "force-derived centripetal acceleration")
        lateral = force_acceleration if lateral is None else min(lateral, force_acceleration)
    c, s = np.cos(yaw), np.sin(yaw)
    return Robot(str(spec["id"]), vertices @ np.array([[c, s], [-s, c]]), float(yaw),
                 point(spec["start_m"], "start_m"), point(spec["goal_m"], "goal_m"),
                 positive(spec["max_velocity_mps"], "max_velocity_mps"),
                 positive(spec["max_acceleration_mps2"], "max_acceleration_mps2"),
                 positive(spec["max_deceleration_mps2"], "max_deceleration_mps2"), drive, reverse, angular, smooth_corners, lateral, goal_yaw, jerk, mass, force)


def cell_boxes(mask, scale, offset):
    """Merge identical horizontal runs on adjacent rows without changing occupancy."""
    active, rectangles = {}, []
    for row, occupied in enumerate(np.vstack((mask, np.zeros(mask.shape[1], bool)))):
        edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
        runs = set(zip(edges[::2], edges[1::2], strict=True))
        for x1, x2 in sorted(active.keys() - runs):
            rectangles.append((x1, active.pop((x1, x2)), x2, row))
        for run in runs:
            active.setdefault(run, row)
    return np.asarray(rectangles).reshape(-1, 4) * scale + np.tile(offset, 2)


def occupancy_obstacles(spec, root):
    source = root / spec["path"]
    scale = positive(spec["resolution_m"], "occupancy resolution")
    origin = np.array(point(spec.get("origin_m", [0, 0]), "occupancy origin"))
    if source.suffix.lower() == ".map":
        rows = source.read_text().splitlines()
        if len(rows) < 5 or rows[3].strip().lower() != "map":
            raise ValueError("Invalid Moving AI .map header")
        mask = np.array([list(row) for row in rows[4:]]) != "."
    else:
        rows = json.loads(source.read_text())
        mask = np.asarray(rows)
        if mask.ndim != 2 or not np.all(np.isin(mask, [0, 1])):
            raise ValueError("Occupancy JSON must be a rectangular matrix of 0 and 1")
        mask = mask.astype(bool)
    if spec.get("first_row_is_north", False):
        mask = mask[::-1]
    return [tuple(box) for box in cell_boxes(mask, scale, origin)]


def load(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    layout = doc["map"]
    bounds = rectangle(layout["bounds_m"], "map bounds")
    obstacles = [rectangle(box, "obstacle") for box in layout.get("obstacles_m", [])]
    if "occupancy" in layout:
        obstacles += occupancy_obstacles(layout["occupancy"], path.parent)
    zones = tuple((rectangle(zone["bounds_m"], "speed zone"),
                   positive(zone["max_velocity_mps"], "zone max speed"))
                  for zone in layout.get("speed_zones", []))
    robots = tuple(robot_from_json(entry) for entry in doc["robots"])
    if not robots or len({r.name for r in robots}) != len(robots):
        raise ValueError("Specify one or more robots with unique ids")
    options = doc["search"]
    automatic = "edges" not in layout
    step = positive(options["grid_step_m"], "grid step") if automatic else None
    radius = positive(options["connection_radius_m"], "connection radius") if automatic else None
    tick = positive(options["tick_s"], "tick")
    verification_step = positive(options.get("verification_step_s", tick / 10), "verification step")
    horizon = positive(options["horizon_s"], "horizon")
    max_ticks = int(np.floor(horizon / tick + EPS))
    if max_ticks < 1:
        raise ValueError("Planning horizon is shorter than one tick")
    objective = options.get("objective", "length")
    if objective not in ("length", "time"):
        raise ValueError("objective must be length or time")
    planner = options.get("planner", "rest_to_rest")
    if planner not in ("rest_to_rest", "velocity_lattice"):
        raise ValueError("planner must be rest_to_rest or velocity_lattice")
    if planner == "velocity_lattice" and any(robot.drive != "differential" for robot in robots):
        raise ValueError("velocity_lattice requires differential motion on every robot")
    fractions = tuple(sorted({float(value) for value in options.get("speed_fractions", [0, 0.35, 0.65, 1])}))
    if len(fractions) < 2 or fractions[0] != 0 or not all(0 <= value <= 1 for value in fractions):
        raise ValueError("speed_fractions must include 0 and at least one positive fraction up to 1")
    clearances = tuple(sorted({float(value) for value in options["clearance_targets_m"]}))
    if not clearances or not all(np.isfinite(value) and value >= 0 for value in clearances):
        raise ValueError("Specify at least one finite, nonnegative clearance target")
    adaptive = None
    if "adaptive_clearance" in options:
        settings = options["adaptive_clearance"]
        if not isinstance(settings, dict):
            raise ValueError("adaptive_clearance must be an object")
        count, budget = settings.get("path_count", 5), settings.get("max_trials", 20)
        if type(count) is not int or count < 1 or type(budget) is not int or budget < len(clearances):
            raise ValueError("adaptive_clearance needs a positive path_count and max_trials covering all seeds")
        step = positive(settings.get("min_step_m", 0.005), "adaptive clearance min_step_m")
        if step <= EPS:
            raise ValueError("adaptive clearance min_step_m must exceed the numerical tolerance")
        adaptive = AdaptiveClearance(count, step, budget)
    tracks = []
    for track in doc.get("moving_obstacles", []):
        if "csv" in track:
            samples = np.loadtxt(path.parent / track["csv"], delimiter=",", skiprows=1, ndmin=2)
        else:
            samples = np.array(track["samples"], dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < 2 or not np.isfinite(samples).all()
                or np.any(np.diff(samples[:, 0]) <= 0) or samples[0, 0] > 0
                or samples[-1, 0] < max_ticks * tick - EPS):
            raise ValueError("Moving obstacle samples [seconds, x, y] must cover the horizon in time order")
        tracks.append(Track(str(track["id"]), positive(track["radius_m"], "track radius"), samples))
    waypoints = np.array([point(p, "waypoint") for p in layout.get("waypoints_m", [])]).reshape(-1, 2)
    edges = None
    if "edges" in layout:
        edges = np.array(layout["edges"])
        if (edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer)
                or np.any(edges < 0) or np.any(edges >= len(waypoints)) or np.any(edges[:, 0] == edges[:, 1])):
            raise ValueError("edges must contain pairs of distinct waypoint indices")
    return Scenario(str(doc.get("name", path.stem)), bounds, tuple(obstacles), zones, robots, tuple(tracks),
                    waypoints, edges, step, radius, tick, verification_step, max_ticks, clearances, objective, planner, fractions, adaptive)
