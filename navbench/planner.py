"""Joint A* over finite, dynamically feasible motion primitives."""

from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count, product
from time import perf_counter

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .clearance_sweep import sweep
from .curves import Curve, curve_geometry, curve_profile
from .motion import Turn, expand_zones, minkowski, profile, turn_profile, zone_intervals
from .scenario import EPS, MIN_COLLISION_GAP
from .velocity_lattice import Geometry, VelocityEdge, VelocityMove, smooth_geometry

@dataclass(frozen=True)
class Step:
    before: tuple
    after: tuple
    move: int
    elapsed: int
    location: int
    added_length: float
    gap: float


def heading_key(yaw):
    return round(float(yaw % (2 * np.pi)), 10) % round(2 * np.pi, 10)


def oriented_graph(nodes, edges, shortcuts, robot):
    """Use the direction of every incident edge as a candidate body heading."""
    headings = [set() for _ in nodes]
    start_node = int(np.flatnonzero(np.all(nodes == robot.start, axis=1))[0])
    goal_node = int(np.flatnonzero(np.all(nodes == robot.goal, axis=1))[0])
    headings[start_node].add(heading_key(robot.yaw))
    if robot.goal_yaw is not None:
        headings[goal_node].add(heading_key(robot.goal_yaw))

    def oriented(physical_edges):
        for a, b in np.vstack((physical_edges, physical_edges[:, ::-1])):
            dx, dy = nodes[b] - nodes[a]
            yaw = np.arctan2(dy, dx)
            permitted = (yaw, yaw + np.pi) if robot.allow_reverse else (yaw,)
            for theta in permitted:
                key = heading_key(theta)
                headings[a].add(key)
                headings[b].add(key)
                yield (a, key), (b, key)

    translations, long_translations = list(oriented(edges)), list(oriented(shortcuts))
    pose_keys = [(node, yaw) for node, values in enumerate(headings) for yaw in sorted(values)]
    indices = {key: i for i, key in enumerate(pose_keys)}
    sites, yaws = map(np.asarray, zip(*pose_keys, strict=True))
    groups = [[] for _ in nodes]
    for pose, (site, _) in enumerate(pose_keys):
        groups[site].append(pose)
    goals = (tuple(groups[goal_node]) if robot.goal_yaw is None else
             (indices[goal_node, heading_key(robot.goal_yaw)],))

    def index_edges(poses):
        return np.asarray([(indices[a], indices[b]) for a, b in poses], dtype=int).reshape(-1, 2)

    return (nodes[sites], yaws, index_edges(translations), index_edges(long_translations),
            groups, indices[start_node, heading_key(robot.yaw)], goals)


def collinear_links(nodes, edges):
    """Add exact straight links in the direction of an existing collinear chain."""
    successors = {}
    for a, b in np.vstack((edges, edges[:, ::-1])):
        dx, dy = nodes[b] - nodes[a]
        heading = heading_key(np.arctan2(dy, dx))
        key = (a, heading)
        distance = dx * dx + dy * dy
        if key not in successors or distance < successors[key][1]:
            successors[key] = (b, distance)

    tails, links = {}, set()
    for key in successors:
        path = []
        current = key
        while current in successors and current not in tails:
            path.append(current)
            current = (successors[current][0], current[1])
        end = tails.get(current, current[0])
        for item in reversed(path):
            tails[item] = end

    jumps = {key: value[0] for key, value in successors.items()}
    for power in range(3):
        jumps = {(a, h): jumps[b, h] for (a, h), b in jumps.items() if (b, h) in jumps}
        if power >= 1:
            links.update(tuple(sorted((a, b))) for (a, _), b in jumps.items())
    links.update(tuple(sorted((a, b))) for (a, _), b in tails.items())
    return np.array(sorted(links - {tuple(edge) for edge in edges}), dtype=int).reshape(-1, 2)


def forward_corners(nodes, yaws, edges):
    incoming, outgoing = {}, {}
    for a, b in edges:
        direction = np.array([np.cos(yaws[a]), np.sin(yaws[a])])
        if np.dot(direction, nodes[b] - nodes[a]) > EPS:
            outgoing.setdefault(tuple(nodes[a]), []).append((a, b))
            incoming.setdefault(tuple(nodes[b]), []).append((a, b))
    for corner in incoming.keys() & outgoing.keys():
        for (a, b), (_, c) in product(incoming[corner], outgoing[corner]):
            if np.linalg.norm(nodes[a] - nodes[c]) > EPS:
                yield a, b, c


class Roadmap:
    def __init__(self, scenario, robot, nodes, edges):
        self.robot = robot
        self.lattice = scenario.planner == "velocity_lattice"
        walls = sh.box(*scenario.bounds)
        obstacles = np.array([sh.box(*bounds) for bounds in scenario.obstacles] + [walls.boundary])
        tree = sh.STRtree(obstacles)
        self.turns = robot.drive == "differential"
        shortcuts = np.empty((0, 2), dtype=int)
        if self.turns:
            occupied = tree.query(sh.points(nodes), predicate="intersects")[0]
            free = np.ones(len(nodes), dtype=bool)
            free[occupied] = False
            edges = edges[np.all(free[edges], axis=1)]
            if self.lattice:
                shortcuts = collinear_links(nodes, edges)
                if scenario.edges is None and robot.start != robot.goal:
                    direct = np.array([int(np.flatnonzero(np.all(nodes == point, axis=1))[0])
                                       for point in (robot.start, robot.goal)])
                    direct.sort()
                    if not np.any(np.all(edges == direct, axis=1)):
                        shortcuts = np.unique(np.vstack((shortcuts, direct)), axis=0)
            nodes, yaws, edges, shortcuts, groups, self.start, self.goals = oriented_graph(nodes, edges, shortcuts, robot)
        else:
            yaws = np.full(len(nodes), robot.yaw)
            self.start, goal = (int(np.flatnonzero(np.all(nodes == p, axis=1))[0])
                                for p in (robot.start, robot.goal))
            self.goals = (goal,)
            edges = np.vstack((edges, edges[:, ::-1]))
        self.nodes, self.yaws = nodes, yaws
        self.goal_set = frozenset(self.goals)
        self.zone_shapes = [(sh.box(*box), limit) for box, limit in scenario.zones]
        self.zones = {yaw: expand_zones(replace(robot, vertices=robot.vertices_at(yaw)), scenario.zones)
                      for yaw in np.unique(yaws)}

        def gaps_for(geometry):
            distances = sh.distance(geometry, obstacles[tree.nearest(geometry)])
            return np.where(sh.covers(walls, geometry), distances, 0)

        self.clearance_for = gaps_for
        self.curve_clearances = {}
        self.node_gaps = np.empty(len(nodes))
        for index in range(0, len(nodes), 2048):
            batch = slice(index, index + 2048)
            self.node_gaps[batch] = gaps_for(sh.polygons(nodes[batch, None] + robot.vertices_at(yaws[batch])))
        floor = self.clearance_floor = max(min(scenario.clearances), MIN_COLLISION_GAP)
        edges = edges[np.min(self.node_gaps[edges], axis=1) >= floor - EPS]
        straight_edges = np.vstack((edges, shortcuts[np.min(self.node_gaps[shortcuts], axis=1) >= floor - EPS]))
        self.moves, self.ends, self.gaps = [], [], []
        self.outgoing = [[] for _ in nodes]
        self.velocities = np.zeros(len(nodes))
        transitions = []

        def add(a, b, gap, move):
            self.outgoing[a].append(len(self.moves))
            self.ends.append((int(a), int(b)))
            self.gaps.append(float(gap))
            self.moves.append(move)

        for start in range(0, len(straight_edges), 2048):
            batch = straight_edges[start:start + 2048]
            left, right = nodes[batch[:, 0]], nodes[batch[:, 1]]
            vertices = robot.vertices_at(yaws[batch[:, 0]])
            sweeps = sh.convex_hull(sh.multipoints(np.concatenate(
                (left[:, None] + vertices, right[:, None] + vertices), axis=1)))
            for (a, b), gap in zip(batch, gaps_for(sweeps), strict=True):
                if gap >= floor - EPS:
                    if self.lattice:
                        zones = self.zones[yaws[a]]
                        restrictions = tuple(zone_intervals(nodes[a], nodes[b], zones)) if zones else ()
                        direction = np.array([np.cos(yaws[a]), np.sin(yaws[a])])
                        reverse = np.dot(nodes[b] - nodes[a], direction) < 0
                        transitions.append((a, b, gap, Geometry(np.array([nodes[a], nodes[b]]), reverse),
                                            robot.speed, restrictions))
                    else:
                        add(a, b, gap, profile(nodes[a], nodes[b], robot, self.zones[yaws[a]], scenario.tick))

        if self.turns:
            for group in groups:
                valid = [i for i in group if self.node_gaps[i] >= floor - EPS]
                if len(valid) < 2:
                    continue
                position = nodes[valid[0]]
                reference = sh.Point(position)
                circle_gap = float(reference.distance(obstacles[tree.nearest(reference)]) - robot.radius)
                for a, b in combinations(valid, 2):
                    ccw = yaws[b] - yaws[a]
                    for angle in (ccw, ccw - 2 * np.pi):
                        gap, deferred = circle_gap, None
                        if self.lattice and circle_gap < max(scenario.clearances):
                            gap = min(self.node_gaps[a], self.node_gaps[b])
                            deferred = circle_gap
                        elif circle_gap < max(scenario.clearances):
                            pieces = max(1, int(np.ceil(abs(angle) / np.deg2rad(2))))
                            yaw_samples = yaws[a] + np.linspace(0, angle, pieces + 1)
                            shapes = sh.polygons(position + robot.vertices_at(yaw_samples))
                            gap = float(max(circle_gap, gaps_for(shapes).min() -
                                            robot.radius * abs(angle) / (2 * pieces)))
                        if gap >= floor - EPS:
                            add(a, b, gap, turn_profile(position, yaws[a], angle, robot, scenario.tick, deferred))
                            add(b, a, gap, turn_profile(position, yaws[b], -angle, robot, scenario.tick, deferred))

        if self.lattice or robot.smooth_corners:
            for a, b, c in forward_corners(nodes, yaws, edges):
                if self.lattice:
                    geometry = smooth_geometry(nodes[a], nodes[b], nodes[c])
                    if geometry is None:
                        continue
                    gap = min(self.node_gaps[a], self.node_gaps[c])
                else:
                    geometry = curve_geometry(nodes[a], nodes[b], nodes[c])
                    if geometry is None:
                        continue
                    scale = geometry.footprint_speed_bound(robot.radius)
                    intervals = int(np.clip(np.ceil(scale / floor), 32, 512))
                    u = np.linspace(0, 1, intervals + 1)
                    positions, _ = geometry.at(u)
                    headings = geometry.yaw_at(u)
                    margin = scale / (2 * intervals)
                    shapes = sh.polygons(positions[:, None] + robot.vertices_at(headings))
                    gap = float(gaps_for(shapes).min() - margin)
                    if gap < floor - EPS:
                        continue
                cap = robot.speed
                if self.zone_shapes:
                    control = geometry.control if self.lattice else geometry.points
                    hull = sh.MultiPoint(control).convex_hull
                    cap = min([cap] + [limit for zone, limit in self.zone_shapes
                                       if zone.distance(hull) <= robot.radius + EPS])
                if self.lattice:
                    transitions.append((a, c, gap, geometry, cap, ()))
                else:
                    add(a, c, gap, curve_profile(geometry, robot, cap, scenario.tick))

        if self.lattice:
            self.lift_velocities(scenario, transitions)

    def lift_velocities(self, scenario, translations):
        """Lift each physical pose to speed bins and keep valid dynamic transitions."""
        levels = np.array(scenario.speed_fractions) * self.robot.speed
        if self.robot.allow_reverse:
            levels = np.r_[-levels[:0:-1], levels]
        width = len(levels)
        stopped = int(np.flatnonzero(levels == 0)[0])
        self.velocities = np.tile(levels, len(self.nodes))
        self.nodes = np.repeat(self.nodes, width, axis=0)
        self.yaws = np.repeat(self.yaws, width)
        self.node_gaps = np.repeat(self.node_gaps, width)
        self.start = self.start * width + stopped
        self.goals = tuple(goal * width + stopped for goal in self.goals)
        self.goal_set = frozenset(self.goals)

        turns = list(zip(self.ends, self.gaps, self.moves, strict=True))
        self.unavailable = set()
        self.moves, self.ends, self.gaps = [], [], []
        self.outgoing = [[] for _ in self.nodes]

        def add(a, b, gap, move):
            self.outgoing[a].append(len(self.moves))
            self.ends.append((int(a), int(b)))
            self.gaps.append(float(gap))
            self.moves.append(move)

        for (a, b), gap, move in turns:
            add(a * width + stopped, b * width + stopped, gap, move)
        for a, b, gap, geometry, cap, restrictions in translations:
            sign = -1 if geometry.reverse else 1
            admissible = np.flatnonzero((levels * sign >= 0) & (np.abs(levels) <= cap + EPS))
            for u, v in product(admissible, repeat=2):
                edge = VelocityEdge(geometry, self.robot, cap, levels[u], levels[v], scenario.tick,
                                    scenario.max_ticks, restrictions)
                add(a * width + u, b * width + v, gap, edge)

    def lower_bounds(self, gap):
        goals = [goal for goal in self.goals if self.node_gaps[goal] >= gap - EPS]
        if not goals:
            return np.full(len(self.nodes), np.inf), np.full(len(self.nodes), np.inf)
        edges = np.array(self.ends, dtype=int).reshape(-1, 2)
        allowed = np.asarray(self.gaps) >= gap - EPS
        unique, reverse = np.unique(edges[allowed], axis=0, return_inverse=True)
        a, b = unique.T

        def distances(weights):
            best = np.full(len(unique), np.inf)
            np.minimum.at(best, reverse, np.asarray(weights)[allowed])
            matrix = coo_matrix((best, (b, a)),
                                shape=(len(self.nodes), len(self.nodes))).tocsr()
            return dijkstra(matrix, indices=goals, min_only=True)

        return (distances([move.length for move in self.moves]),
                distances([move.ticks for move in self.moves]))

    @staticmethod
    def at_node(node):
        return (-node - 1, 0)

    def choices(self, state, target):
        move, elapsed = state
        if move >= 0:
            yield self.motion_step(state, move, elapsed, 0.0)
            return
        node = -move - 1
        if self.node_gaps[node] < target - EPS:
            return
        if self.velocities[node] == 0:
            yield Step(state, state, -1, 0, node, 0.0, float(self.node_gaps[node]))
        if node not in self.goal_set:
            for i in self.outgoing[node]:
                if self.gaps[i] >= target - EPS and self.resolve(i, target):
                    yield self.motion_step(state, i, 0, self.moves[i].length)

    def resolve(self, index, target):
        move = self.moves[index]
        if isinstance(move, Turn) and move.circle_gap is not None:
            pieces = max(1, int(np.ceil(abs(move.angle) / np.deg2rad(2))))
            headings = move.yaw + np.linspace(0, move.angle, pieces + 1)
            shapes = sh.polygons(move.position + self.robot.vertices_at(headings))
            correction = self.robot.radius * abs(move.angle) / (2 * pieces)
            self.gaps[index] = float(max(move.circle_gap, self.clearance_for(shapes).min() - correction))
            self.moves[index] = replace(move, circle_gap=None)
            return self.gaps[index] >= target - EPS
        if not isinstance(move, VelocityEdge):
            return True
        if index in self.unavailable:
            return False
        if len(move.geometry.control) > 2:
            key = id(move.geometry)
            if key not in self.curve_clearances:
                samples = move.geometry.swept_samples(self.robot.radius, self.clearance_floor)
                gap = -np.inf
                if samples is not None:
                    points, yaw, margin = samples
                    polygons = sh.polygons(points[:, None] + self.robot.vertices_at(yaw))
                    gap = float(self.clearance_for(polygons).min() - margin)
                self.curve_clearances[key] = gap
            self.gaps[index] = min(self.gaps[index], self.curve_clearances[key])
            if self.gaps[index] < target - EPS:
                return False
        certified = move.resolve()
        if certified is None:
            self.unavailable.add(index)
            return False
        self.moves[index] = certified
        return True

    def motion_step(self, before, move, elapsed, length):
        offset = elapsed + 1
        destination = self.ends[move][1]
        after = self.at_node(destination) if offset == self.moves[move].ticks else (move, offset)
        return Step(before, after, move, elapsed, -1, length, self.gaps[move])

    def at(self, step, times, tick):
        if step.move < 0:
            return np.broadcast_to(self.nodes[step.location], (len(times), 2)), np.zeros(len(times))
        return self.moves[step.move].at(np.asarray(times) + step.elapsed * tick)

    def is_goal(self, state):
        move, _ = state
        return move < 0 and -move - 1 in self.goal_set

    def turning(self, step):
        return step.move >= 0 and isinstance(self.moves[step.move], Turn)

    def curving(self, step):
        return step.move >= 0 and isinstance(self.moves[step.move], Curve)

    def velocity_move(self, step):
        return step.move >= 0 and isinstance(self.moves[step.move], VelocityMove)

    def changes_heading(self, step):
        return (self.turning(step) or self.curving(step)
                or (self.velocity_move(step) and len(self.moves[step.move].geometry.control) > 2))

    def yaw_at(self, step, times, tick):
        if self.changes_heading(step) or self.velocity_move(step):
            return self.moves[step.move].yaw_at(np.asarray(times) + step.elapsed * tick)
        node = step.location if step.move < 0 else self.ends[step.move][0]
        return np.full(len(times), self.yaws[node])

    def speed_limits(self, positions, yaws):
        limits = np.full(len(positions), self.robot.speed)
        moving_headings = np.unique(yaws)
        for yaw in moving_headings:
            rows = np.flatnonzero(yaws == yaw)
            zones = self.zones.get(yaw)
            if zones is None:
                footprint = sh.polygons(positions[rows, None] + self.robot.vertices_at(yaw))
                for shape, limit in self.zone_shapes:
                    covered = sh.intersects(shape, footprint)
                    limits[rows[covered]] = np.minimum(limits[rows[covered]], limit)
                continue
            for shape, limit in zones:
                covered = sh.intersects_xy(shape, *positions[rows].T)
                limits[rows[covered]] = np.minimum(limits[rows[covered]], limit)
        return limits

    def position_speed_bound(self, step):
        if self.curving(step) or self.velocity_move(step):
            return self.moves[step.move].speed_bound
        return 0.0 if step.move < 0 or self.turning(step) else self.robot.speed

    def angular_speed_bound(self, step):
        if self.curving(step) or self.velocity_move(step):
            return self.moves[step.move].angular_bound
        return self.robot.angular_limits[0] if self.turning(step) else 0.0

    def breaks(self, step, tick):
        if step.move < 0:
            return []
        phases = self.moves[step.move].times - step.elapsed * tick
        return phases[(phases > EPS) & (phases < tick - EPS)]

    def position_acceleration(self, step, times, tick):
        if step.move < 0 or self.turning(step):
            return np.zeros((len(times), 2))
        motion = self.moves[step.move]
        indices = np.searchsorted(motion.times, times + step.elapsed * tick, side="right") - 1
        direction = (motion.end - motion.start) / motion.length
        indices = np.clip(indices, 0, len(motion.accelerations) - 1)
        return motion.accelerations[indices, None] * direction


def build_graph(scenario):
    starts_goals = np.array([point for robot in scenario.robots for point in (robot.start, robot.goal)])
    if scenario.edges is not None:
        if any(not np.any(np.all(scenario.waypoints == point, axis=1)) for point in starts_goals):
            raise ValueError("Explicit edges require every start and goal in waypoints_m")
        nodes, reverse = np.unique(scenario.waypoints, axis=0, return_inverse=True)
        edges = reverse[scenario.edges]
        if np.any(edges[:, 0] == edges[:, 1]):
            raise ValueError("An edge joins duplicate coordinates")
    else:
        x0, y0, x1, y1 = scenario.bounds
        d = scenario.grid_step
        x, y = np.meshgrid(np.arange(x0 + d / 2, x1, d), np.arange(y0 + d / 2, y1, d))
        base = np.unique(np.vstack((starts_goals, scenario.waypoints,
                                    np.column_stack((x.ravel(), y.ravel())))), axis=0)
        tree = cKDTree(base)
        edges = tree.query_pairs(scenario.connection_radius, output_type="ndarray")
        if scenario.planner == "velocity_lattice":
            groups = []
            for px, py in starts_goals:
                horizontal, vertical = np.unique(np.r_[x.ravel(), px]), np.unique(np.r_[y.ravel(), py])
                groups.extend((np.column_stack((horizontal, np.full(len(horizontal), py))),
                               np.column_stack((np.full(len(vertical), px), vertical))))
            extra = np.vstack(groups)
            nodes, index = np.unique(np.vstack((base, extra)), axis=0, return_inverse=True)
            edge_groups = [index[edges]]
            offset = len(base)
            for group in groups:
                ids = index[offset:offset + len(group)]
                edge_groups.append(np.column_stack((ids[:-1], ids[1:])))
                offset += len(group)
            # Anchor rows and columns are sparse connectors. Dense radius pairing here
            # creates many nearly equivalent headings near the normal grid.
            distances, nearby = tree.query(extra, k=min(3, len(base)), distance_upper_bound=scenario.connection_radius)
            if distances.ndim == 1:
                distances, nearby = distances[:, None], nearby[:, None]
            rows, cols = np.where((distances > EPS) & np.isfinite(distances) & (distances[:, :1] > EPS))
            edge_groups.append(np.column_stack((index[len(base) + rows], index[nearby[rows, cols]])))
            edges = np.vstack(edge_groups)
        else:
            nodes = base
    inside = sh.contains_xy(sh.box(*scenario.bounds), *nodes.T)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return nodes, edges[np.all(inside[edges], axis=1)]


def relative_clearance(first, second, acceleration_bound, times, forbidden, radius=0):
    # A trajectory with bounded acceleration stays within |a|max dt²/8 of its chord.
    relative = first - second
    chords = sh.linestrings(np.stack((relative[:-1], relative[1:]), axis=1))
    error = acceleration_bound * np.diff(times)**2 / 8
    return float(np.min(sh.distance(chords, forbidden) - radius - error))


def sampled_clearance(distances, times, change_rate):
    # Each point between samples is at most half a sample interval from an endpoint.
    bound = change_rate * np.diff(times) / 2
    return float(np.min(np.minimum(distances[:-1], distances[1:]) - bound))


class Planner:
    def __init__(self, scenario):
        self.scenario = scenario
        if scenario.planner != "velocity_lattice" and any(robot.max_jerk is not None for robot in scenario.robots):
            raise ValueError("max_jerk_mps3 requires search.planner: velocity_lattice")
        nodes, edges = build_graph(scenario)
        self.maps = [Roadmap(scenario, robot, nodes, edges) for robot in scenario.robots]
        self.pairs = tuple(combinations(range(len(self.maps)), 2))
        angular_rates = [r.angular_limits[0] for r in scenario.robots if r.angular_limits]
        step = min(scenario.verification_step, np.pi / (2 * max(angular_rates))) if angular_rates else scenario.verification_step
        self.collision_times = np.linspace(0, scenario.tick, max(1, int(np.ceil(scenario.tick / step))) + 1)
        self.pair_polygon = lru_cache(maxsize=8192)(self._pair_polygon)
        self.pair_gap = lru_cache(maxsize=100_000)(self._pair_gap)
        self.track_gap = lru_cache(maxsize=100_000)(self._track_gap)
        self.expanded = 0

    @staticmethod
    def signature(step):
        return (step.move, step.elapsed, step.location)

    @staticmethod
    def for_signature(signature):
        move, elapsed, location = signature
        return Step((), (), move, elapsed, location, 0.0, 0.0)

    def _pair_polygon(self, i, j, left_yaw, right_yaw):
        return minkowski(self.maps[i].robot.vertices_at(left_yaw), -self.maps[j].robot.vertices_at(right_yaw))

    def _pair_gap(self, i, j, left, right):
        first, second = self.maps[i], self.maps[j]
        a, b = self.for_signature(left), self.for_signature(right)
        tick = self.scenario.tick
        times = np.unique(np.r_[self.collision_times, first.breaks(a, tick), second.breaks(b, tick)])
        left_pos, right_pos = first.at(a, times, tick)[0], second.at(b, times, tick)[0]
        left_yaw, right_yaw = first.yaw_at(a, times, tick), second.yaw_at(b, times, tick)
        if first.changes_heading(a) or second.changes_heading(b) or first.velocity_move(a) or second.velocity_move(b):
            left_shape = sh.polygons(left_pos[:, None] + first.robot.vertices_at(left_yaw))
            right_shape = sh.polygons(right_pos[:, None] + second.robot.vertices_at(right_yaw))
            change_rate = (first.position_speed_bound(a) + second.position_speed_bound(b)
                           + first.robot.radius * first.angular_speed_bound(a)
                           + second.robot.radius * second.angular_speed_bound(b))
            return sampled_clearance(sh.distance(left_shape, right_shape), times, change_rate)
        mid = (times[:-1] + times[1:]) / 2
        speed_change = second.position_acceleration(b, mid, tick) - first.position_acceleration(a, mid, tick)
        bound = np.linalg.norm(speed_change, axis=1)
        return relative_clearance(right_pos, left_pos, bound, times,
                                  self.pair_polygon(i, j, left_yaw[0], right_yaw[0]))

    def _track_gap(self, i, signature, tick_index):
        road = self.maps[i]
        step = self.for_signature(signature)
        tick = self.scenario.tick
        start = tick_index * tick
        gap = np.inf
        for track in self.scenario.tracks:
            switches = track.samples[:, 0] - start
            times = np.unique(np.r_[self.collision_times, road.breaks(step, tick),
                                    switches[(switches > 0) & (switches < tick)]])
            obstacle = track.at(start + times)
            position = road.at(step, times, tick)[0]
            yaw = road.yaw_at(step, times, tick)
            if road.changes_heading(step) or road.velocity_move(step):
                footprint = sh.polygons(position[:, None] + road.robot.vertices_at(yaw))
                track_speed = np.linalg.norm(np.diff(obstacle, axis=0), axis=1) / np.diff(times)
                rate = (track_speed + road.position_speed_bound(step)
                        + road.robot.radius * road.angular_speed_bound(step))
                separation = sampled_clearance(sh.distance(sh.points(obstacle), footprint) - track.radius,
                                               times, rate)
            else:
                middle = (times[1:] + times[:-1]) / 2
                bound = np.linalg.norm(road.position_acceleration(step, middle, tick), axis=1)
                separation = relative_clearance(obstacle, position, bound, times,
                                                sh.Polygon(road.robot.vertices_at(yaw[0])), track.radius)
            gap = min(gap, separation)
        return gap

    def initial_clearances(self):
        static = min(road.node_gaps[road.start] for road in self.maps)
        shared = recorded = np.inf
        for i, j in self.pairs:
            a, b = self.maps[i], self.maps[j]
            relative = sh.Point(b.nodes[b.start] - a.nodes[a.start])
            shared = min(shared, self.pair_polygon(i, j, a.yaws[a.start], b.yaws[b.start]).distance(relative))
        for road in self.maps:
            footprint = sh.Polygon(road.robot.vertices_at(road.yaws[road.start]))
            for track in self.scenario.tracks:
                recorded = min(recorded, footprint.distance(sh.Point(track.at([0])[0] - road.nodes[road.start]))
                               - track.radius)
        return np.array([static, shared, recorded])

    def initial_gap(self):
        return float(self.initial_clearances().min())

    def solve_static_lattice(self, target):
        """In a static single-robot query, expand full transitions without intermediate ticks."""
        road = self.maps[0]
        distance_lower, time_lower = road.lower_bounds(target)
        sequence = count()

        def priority(node, tick, distance):
            pair = (distance + distance_lower[node], tick + time_lower[node])
            return pair if self.scenario.objective == "length" else pair[::-1]

        start = (road.start, 0)
        queue = [(*priority(*start, 0), next(sequence), 0.0, start)]
        labels = {road.start: {0: 0.0}}
        parent = {}
        while queue:
            _, _, _, distance, current = heappop(queue)
            node, tick = current
            if labels[node].get(tick) != distance:
                continue
            self.expanded += 1
            if node in road.goal_set:
                chain = []
                while current in parent:
                    current, move = parent[current]
                    chain.append(move)
                actions = []
                for move in reversed(chain):
                    a, _ = road.ends[move]
                    state = road.at_node(a)
                    for elapsed in range(road.moves[move].ticks):
                        step = road.motion_step(state, move, elapsed, road.moves[move].length if elapsed == 0 else 0)
                        actions.append((step,))
                        state = step.after
                return actions
            for move in road.outgoing[node]:
                if road.gaps[move] < target - EPS:
                    continue
                end = road.ends[move][1]
                lower_arrival = tick + road.moves[move].ticks
                lower_cost = distance + road.moves[move].length
                prior = labels.setdefault(end, {})
                if lower_arrival + time_lower[end] > self.scenario.max_ticks or any(
                    t <= lower_arrival and d <= lower_cost + EPS for t, d in prior.items()
                ):
                    continue
                if not road.resolve(move, target):
                    continue
                duration = tick + road.moves[move].ticks
                length = distance + road.moves[move].length
                if duration + time_lower[end] > self.scenario.max_ticks or any(
                    t <= duration and d <= length + EPS for t, d in prior.items()
                ):
                    continue
                for t in [t for t, d in prior.items() if duration <= t and length <= d + EPS]:
                    del prior[t]
                prior[duration] = length
                following = (end, duration)
                parent[following] = (current, move)
                heappush(queue, (*priority(*following, length), next(sequence), length, following))
        return None

    def solve(self, target):
        target = max(target, MIN_COLLISION_GAP)
        maps, scenario = self.maps, self.scenario
        nodes = tuple(road.at_node(road.start) for road in maps)
        if self.initial_gap() < target - EPS:
            return None
        if scenario.planner == "velocity_lattice" and len(maps) == 1 and not scenario.tracks:
            return self.solve_static_lattice(target)
        bounds = [road.lower_bounds(target) for road in maps]

        def estimate(state):
            lengths, ticks = [], []
            for (move, elapsed), road, (lengths_to_go, ticks_to_go) in zip(state, maps, bounds, strict=True):
                node = -move - 1 if move < 0 else road.ends[move][1]
                lengths.append(lengths_to_go[node])
                ticks.append(ticks_to_go[node] + (0 if move < 0 else road.moves[move].ticks - elapsed))
            return float(sum(lengths)), float(max(ticks))

        def priorities(length, tick_index, state):
            remaining_length, remaining_ticks = estimate(state)
            components = (length + remaining_length, tick_index + remaining_ticks)
            return components if scenario.objective == "length" else components[::-1]

        entry = (nodes, 0)
        sequence = count()
        queue = [(*priorities(0, 0, nodes), next(sequence), 0.0, entry)]
        best = {entry: 0.0}
        parent = {}
        while queue:
            _, _, _, distance, current = heappop(queue)
            if distance > best[current] + EPS:
                continue
            state, tick_index = current
            self.expanded += 1
            if all(road.is_goal(s) for road, s in zip(maps, state, strict=True)):
                actions = []
                while current in parent:
                    current, steps = parent[current]
                    actions.append(steps)
                return actions[::-1]
            if tick_index >= scenario.max_ticks:
                continue
            for steps in product(*(road.choices(s, target) for road, s in zip(maps, state, strict=True))):
                afterward = tuple(step.after for step in steps)
                new_key = (afterward, tick_index + 1)
                total = distance + sum(step.added_length for step in steps)
                if total >= best.get(new_key, np.inf) - EPS:
                    continue
                length_bound, ticks_bound = estimate(afterward)
                if not np.isfinite(length_bound) or tick_index + 1 + ticks_bound > scenario.max_ticks:
                    continue
                signatures = [self.signature(step) for step in steps]
                if any(self.pair_gap(i, j, signatures[i], signatures[j]) < target - EPS for i, j in self.pairs):
                    continue
                if scenario.tracks and any(self.track_gap(i, sig, tick_index) < target - EPS
                                           for i, sig in enumerate(signatures)):
                    continue
                best[new_key] = total
                parent[new_key] = (current, steps)
                heappush(queue, (*priorities(total, tick_index + 1, afterward), next(sequence), total, new_key))
        return None

    def record(self, actions, target):
        tick = self.scenario.tick
        times = self.collision_times
        frames = [[0.0, [[*road.nodes[road.start], 0.0,
                          road.speed_limits(road.nodes[[road.start]], road.yaws[[road.start]])[0],
                          road.yaws[road.start]] for road in self.maps]]]
        components = self.initial_clearances()
        distances = np.zeros(len(self.maps))
        arrivals = np.zeros(len(self.maps))
        primitives = [[] for _ in self.maps]
        for index, steps in enumerate(actions):
            signatures = [self.signature(step) for step in steps]
            components[0] = min(components[0], *(step.gap for step in steps))
            for i, j in self.pairs:
                components[1] = min(components[1], self.pair_gap(i, j, signatures[i], signatures[j]))
            for i, signature in enumerate(signatures):
                components[2] = min(components[2], self.track_gap(i, signature, index))
            sampled = []
            for i, (road, step) in enumerate(zip(self.maps, steps, strict=True)):
                distances[i] += step.added_length
                if road.lattice and step.move >= 0 and step.elapsed == 0:
                    a, b = road.ends[step.move]
                    move = road.moves[step.move]
                    kind = "pivot" if road.turning(step) else "curve" if road.changes_heading(step) else "straight"
                    primitives[i].append({"kind": kind, "start_s": index * tick, "end_s": (index + move.ticks) * tick,
                                          "start_m": road.nodes[a].tolist(), "end_m": road.nodes[b].tolist(),
                                          "start_velocity_mps": float(road.velocities[a]),
                                          "end_velocity_mps": float(road.velocities[b])})
                if not road.is_goal(step.before) and road.is_goal(step.after):
                    arrivals[i] = (index + 1) * tick
                positions, speeds = road.at(step, times[1:], tick)
                yaw = road.yaw_at(step, times[1:], tick)
                sampled.append(np.column_stack((positions, speeds, road.speed_limits(positions, yaw), yaw)).tolist())
            for t, robots in zip(times[1:], zip(*sampled, strict=True), strict=True):
                frames.append([float(index * tick + t), list(robots)])
        gap = components.min()
        if gap < target - EPS:
            raise RuntimeError("Scheduled trajectory violates clearance")
        breakdown = {key: float(value) if np.isfinite(value) else None for key, value in
                     zip(("static_and_boundary", "other_robots", "moving_obstacles"), components, strict=True)}
        result = {"length_m": float(distances.sum()), "arrival_s": arrivals.tolist(),
                  "duration_s": len(actions) * tick, "clearance_m": float(gap),
                  "target_m": target, "clearance_components_m": breakdown, "frames": frames}
        if self.scenario.planner == "velocity_lattice":
            result["primitives"] = primitives
        return result


def run(scenario):
    started = perf_counter()
    planner = Planner(scenario)
    built = perf_counter()
    def solve_target(target):
        actions = planner.solve(target)
        if actions is None:
            return None
        plan = planner.record(actions, max(target, MIN_COLLISION_GAP))
        plan["target_m"] = target
        return plan

    result = sweep(scenario.clearances, solve_target, scenario.objective, scenario.adaptive_clearance)
    return {
        "name": scenario.name,
        "bounds_m": scenario.bounds,
        "obstacles_m": scenario.obstacles,
        "speed_zones": scenario.zones,
        "robots": [{"id": r.name, "vertices_m": r.vertices.tolist(), "start_m": r.start, "goal_m": r.goal,
                    "yaw_rad": r.yaw, "motion_model": r.drive, "allow_reverse": r.allow_reverse,
                    "goal_yaw_rad": r.goal_yaw, "max_accel_centripetal": r.centripetal_limit,
                    "max_jerk_mps3": r.max_jerk, "mass_kg": r.mass_kg,
                    "max_centripetal_force_n": r.max_centripetal_force_n,
                    "smooth_corners": r.smooth_corners,
                    "max_velocity_mps": r.speed, "max_acceleration_mps2": r.acceleration,
                    "max_deceleration_mps2": r.deceleration} for r in scenario.robots],
        "moving_obstacles": [{"id": t.name, "radius_m": t.radius, "samples": t.samples.tolist()}
                             for t in scenario.tracks],
        "objective": scenario.objective,
        "planner": scenario.planner,
        "clearance_definition": ("Conservative minimum separation between modeled footprints, occupied space, "
                                 "map boundary, and tracked obstacles over the scheduled trajectory."),
        "clearance_targets_m": scenario.clearances,
        "metrics": {"build_s": built - started, "total_s": perf_counter() - started,
                    "expanded_states": planner.expanded, "roadmap_nodes": len(planner.maps[0].nodes)},
        "clearance_trials": result.trials,
        "clearance_sweep_stop_reason": result.stop_reason,
        "paths": result.paths,
    }
