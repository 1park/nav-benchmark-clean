"""Joint A* over finite, dynamically feasible motion primitives."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count, product
from time import perf_counter

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .motion import expand_zones, minkowski, profile
from .scenario import EPS

@dataclass(frozen=True)
class Step:
    before: tuple
    after: tuple
    move: int
    elapsed: int
    location: int
    added_length: float
    gap: float


class Roadmap:
    def __init__(self, scenario, robot, nodes, edges):
        self.robot, self.nodes = robot, nodes
        self.zones = expand_zones(robot, scenario.zones)
        self.start, self.goal = (int(np.flatnonzero(np.all(nodes == p, axis=1))[0])
                                 for p in (robot.start, robot.goal))
        walls = sh.box(*scenario.bounds)
        obstacles = np.array([sh.box(*bounds) for bounds in scenario.obstacles] + [walls.boundary])
        tree = sh.STRtree(obstacles)
        geometry = sh.polygons(nodes[:, None] + robot.vertices)
        distances = sh.distance(geometry, obstacles[tree.nearest(geometry)])
        self.node_gaps = np.where(sh.covers(walls, geometry), distances, 0)
        floor = min(scenario.clearances)
        edges = edges[np.min(self.node_gaps[edges], axis=1) >= floor - EPS]
        self.moves, self.ends, self.gaps = [], [], []
        self.outgoing = [[] for _ in nodes]
        for start in range(0, len(edges), 2048):
            batch = edges[start:start + 2048]
            left, right = nodes[batch[:, 0]], nodes[batch[:, 1]]
            sweeps = sh.convex_hull(sh.multipoints(np.concatenate(
                (left[:, None] + robot.vertices, right[:, None] + robot.vertices), axis=1)))
            gaps = sh.distance(sweeps, obstacles[tree.nearest(sweeps)])
            for (a, b), gap in zip(batch, gaps, strict=True):
                if gap < floor - EPS:
                    continue
                for i, j in ((a, b), (b, a)):
                    self.outgoing[i].append(len(self.moves))
                    self.ends.append((int(i), int(j)))
                    self.gaps.append(float(gap))
                    self.moves.append(profile(nodes[i], nodes[j], robot, self.zones, scenario.tick))

    def lower_bounds(self, gap):
        edges = np.array(self.ends, dtype=int).reshape(-1, 2)
        allowed = np.asarray(self.gaps) >= gap - EPS
        a, b = edges[allowed].T

        def distances(weights):
            matrix = coo_matrix((np.asarray(weights)[allowed], (b, a)),
                                shape=(len(self.nodes), len(self.nodes))).tocsr()
            return dijkstra(matrix, indices=self.goal)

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
        yield Step(state, state, -1, 0, node, 0.0, float(self.node_gaps[node]))
        if node != self.goal:
            for i in self.outgoing[node]:
                if self.gaps[i] >= target - EPS:
                    yield self.motion_step(state, i, 0, self.moves[i].length)

    def motion_step(self, before, move, elapsed, length):
        offset = elapsed + 1
        destination = self.ends[move][1]
        after = self.at_node(destination) if offset == self.moves[move].ticks else (move, offset)
        return Step(before, after, move, elapsed, -1, length, self.gaps[move])

    def at(self, step, times, tick):
        if step.move < 0:
            return np.broadcast_to(self.nodes[step.location], (len(times), 2)), np.zeros(len(times))
        return self.moves[step.move].at(np.asarray(times) + step.elapsed * tick)

    def speed_limits(self, positions):
        limits = np.full(len(positions), self.robot.speed)
        for shape, limit in self.zones:
            covered = sh.intersects_xy(shape, *positions.T)
            limits[covered] = np.minimum(limits[covered], limit)
        return limits

    def breaks(self, step, tick):
        if step.move < 0:
            return []
        phases = self.moves[step.move].times - step.elapsed * tick
        return phases[(phases > EPS) & (phases < tick - EPS)]

    def position_acceleration(self, step, times, tick):
        if step.move < 0:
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
        nodes = np.unique(np.vstack((starts_goals, scenario.waypoints, np.column_stack((x.ravel(), y.ravel())))), axis=0)
        edges = cKDTree(nodes).query_pairs(scenario.connection_radius, output_type="ndarray")
    inside = sh.contains_xy(sh.box(*scenario.bounds), *nodes.T)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return nodes, edges[np.all(inside[edges], axis=1)]


def relative_clearance(first, second, acceleration, times, forbidden, radius=0):
    # The quadratic trajectory stays within |a| dt²/8 of its chord on each phase.
    relative = first - second
    chords = sh.linestrings(np.stack((relative[:-1], relative[1:]), axis=1))
    error = np.linalg.norm(acceleration, axis=1) * np.diff(times)**2 / 8
    return float(np.min(sh.distance(chords, forbidden) - radius - error))


class Planner:
    def __init__(self, scenario):
        self.scenario = scenario
        nodes, edges = build_graph(scenario)
        self.maps = [Roadmap(scenario, robot, nodes, edges) for robot in scenario.robots]
        self.pairs = {(i, j): minkowski(road.robot.vertices, -other.robot.vertices)
                      for (i, road), (j, other) in combinations(enumerate(self.maps), 2)}
        self.collision_times = np.linspace(0, scenario.tick, max(1, int(np.ceil(scenario.tick / scenario.verification_step))) + 1)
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

    def _pair_gap(self, i, j, left, right):
        first, second = self.maps[i], self.maps[j]
        a, b = self.for_signature(left), self.for_signature(right)
        tick = self.scenario.tick
        times = np.unique(np.r_[self.collision_times, first.breaks(a, tick), second.breaks(b, tick)])
        mid = (times[:-1] + times[1:]) / 2
        acceleration = first.position_acceleration(a, mid, tick) - second.position_acceleration(b, mid, tick)
        return relative_clearance(second.at(b, times, tick)[0], first.at(a, times, tick)[0],
                                  -acceleration, times, self.pairs[i, j])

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
            # Track center minus robot center is tested against the robot footprint.
            middle = (times[1:] + times[:-1]) / 2
            gap = min(gap, relative_clearance(track.at(start + times), road.at(step, times, tick)[0],
                                             -road.position_acceleration(step, middle, tick), times,
                                             road.robot.polygon, track.radius))
        return gap

    def solve(self, target):
        maps, scenario = self.maps, self.scenario
        nodes = tuple(road.at_node(road.start) for road in maps)
        goals = tuple(road.at_node(road.goal) for road in maps)
        if any(min(road.node_gaps[road.start], road.node_gaps[road.goal]) < target - EPS for road in maps):
            return None
        for (i, j), polygon in self.pairs.items():
            a, b = maps[i], maps[j]
            if min(polygon.distance(sh.Point(b.nodes[right] - a.nodes[left]))
                   for left, right in ((a.start, b.start), (a.goal, b.goal))) < target - EPS:
                return None
        if any(track.radius + target - EPS > road.robot.polygon.distance(
                sh.Point(track.at([0])[0] - road.nodes[road.start]))
               for road in maps for track in scenario.tracks):
            return None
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
            if state == goals:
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
        frames = [[0.0, [[*road.nodes[road.start], 0.0, road.speed_limits(road.nodes[[road.start]])[0]]
                        for road in self.maps]]]
        gap = min((road.node_gaps[road.start] for road in self.maps), default=np.inf)
        for (i, j), polygon in self.pairs.items():
            a, b = self.maps[i], self.maps[j]
            gap = min(gap, polygon.distance(sh.Point(b.nodes[b.start] - a.nodes[a.start])))
        for road in self.maps:
            for track in self.scenario.tracks:
                gap = min(gap, road.robot.polygon.distance(sh.Point(track.at([0])[0] - road.nodes[road.start]))
                          - track.radius)
        distances = np.zeros(len(self.maps))
        arrivals = np.zeros(len(self.maps))
        for index, steps in enumerate(actions):
            gaps = [step.gap for step in steps]
            signatures = [self.signature(step) for step in steps]
            gaps.extend(self.pair_gap(i, j, signatures[i], signatures[j]) for i, j in self.pairs)
            gaps.extend(self.track_gap(i, sig, index) for i, sig in enumerate(signatures))
            gap = min(gap, *gaps)
            sampled = []
            for i, (road, step) in enumerate(zip(self.maps, steps, strict=True)):
                distances[i] += step.added_length
                if step.before != road.at_node(road.goal) and step.after == road.at_node(road.goal):
                    arrivals[i] = (index + 1) * tick
                positions, speeds = road.at(step, times[1:], tick)
                sampled.append(np.column_stack((positions, speeds, road.speed_limits(positions))).tolist())
            for t, robots in zip(times[1:], zip(*sampled, strict=True), strict=True):
                frames.append([float(index * tick + t), list(robots)])
        if gap < target - EPS:
            raise RuntimeError("Scheduled trajectory violates clearance")
        return {"length_m": float(distances.sum()), "arrival_s": arrivals.tolist(),
                "duration_s": len(actions) * tick, "clearance_m": float(gap),
                "target_m": target, "frames": frames}


def run(scenario):
    started = perf_counter()
    planner = Planner(scenario)
    built = perf_counter()
    paths = []
    for target in scenario.clearances:
        actions = planner.solve(target)
        if actions is not None:
            paths.append(planner.record(actions, target))
    key = "length_m" if scenario.objective == "length" else "duration_s"
    frontier = []
    for candidate in sorted(paths, key=lambda p: (p[key], -p["clearance_m"])):
        if not frontier or candidate["clearance_m"] > frontier[-1]["clearance_m"] + EPS:
            frontier.append(candidate)
    return {
        "name": scenario.name,
        "bounds_m": scenario.bounds,
        "obstacles_m": scenario.obstacles,
        "speed_zones": scenario.zones,
        "robots": [{"id": r.name, "vertices_m": r.vertices.tolist(), "start_m": r.start, "goal_m": r.goal,
                    "max_velocity_mps": r.speed, "max_acceleration_mps2": r.acceleration,
                    "max_deceleration_mps2": r.deceleration} for r in scenario.robots],
        "moving_obstacles": [{"id": t.name, "radius_m": t.radius, "samples": t.samples.tolist()}
                             for t in scenario.tracks],
        "objective": scenario.objective,
        "clearance_targets_m": scenario.clearances,
        "metrics": {"build_s": built - started, "total_s": perf_counter() - started,
                    "expanded_states": planner.expanded, "roadmap_nodes": len(planner.maps[0].nodes)},
        "paths": frontier,
    }
