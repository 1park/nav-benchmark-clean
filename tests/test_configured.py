import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import shapely as sh

from navbench.motion import expand_zones, profile
from navbench.planner import Planner, run
from navbench.scenario import Track, load

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_brakes_before_footprint_enters_slow_zone():
    scene = load(EXAMPLES / "synthetic-crossing.json")
    robot = scene.robots[0]
    zones = expand_zones(robot, scene.zones)
    move = profile(np.array(robot.start), np.array(robot.goal), robot, zones, scene.tick)
    positions, speeds = move.at(np.linspace(0, move.duration, 4001))
    covered = sh.intersects_xy(zones[0][0], *positions.T)
    assert np.any(covered)
    assert speeds[~covered].max() > zones[0][1]
    assert speeds[covered].max() <= zones[0][1] + 1e-9
    assert speeds[[0, -1]].max() < 1e-9
    assert np.max(move.accelerations) <= robot.acceleration + 1e-9
    assert np.min(move.accelerations) >= -robot.deceleration - 1e-9
    assert np.allclose(positions[[0, -1]], [robot.start, robot.goal])


def test_joint_scene_yields_dynamically_feasible_intersection_front():
    scene = load(EXAMPLES / "synthetic-crossing.json")
    result = run(scene)
    assert len(result["paths"]) > 1
    direct_length = sum(np.linalg.norm(np.subtract(robot.goal, robot.start)) for robot in scene.robots)
    for path in result["paths"]:
        frames = np.asarray([frame[1] for frame in path["frames"]])
        times = np.asarray([frame[0] for frame in path["frames"]])
        assert path["length_m"] == pytest.approx(direct_length)
        assert path["clearance_m"] >= path["target_m"] - 1e-9
        assert np.all(frames[:, :, 2] <= frames[:, :, 3] + 1e-9)
        acceleration = np.diff(frames[:, :, 2], axis=0) / np.diff(times)[:, None]
        for i, robot in enumerate(scene.robots):
            assert acceleration[:, i].max() <= robot.acceleration + 1e-8
            assert acceleration[:, i].min() >= -robot.deceleration - 1e-8
        assert np.allclose(frames[0, :, :2], [r.start for r in scene.robots])
        assert np.allclose(frames[-1, :, :2], [r.goal for r in scene.robots])


def test_asymmetric_collision_uses_correct_relative_direction():
    source = load(EXAMPLES / "synthetic-crossing.json")
    a, b = source.robots
    asymmetric = b.vertices @ np.array([[0, -1], [1, 0]]) * 2
    b = replace(b, vertices=asymmetric, start=(2.4, 3.5), goal=(2.4, 3.5))
    a = replace(a, goal=a.start)
    scene = replace(source, robots=(a, b), waypoints=np.array([a.start, b.start]),
                    edges=np.empty((0, 2), dtype=int))
    planner = Planner(scene)
    road_a, road_b = planner.maps
    actual_gap = (sh.affinity.translate(a.polygon, *a.start)
                  .distance(sh.affinity.translate(b.polygon, *b.start)))
    assert planner.pair_gap(0, 1, (-1, 0, road_a.start), (-1, 0, road_b.start)) == pytest.approx(actual_gap)


def test_moving_obstacle_between_tick_endpoints_is_detected():
    source = load(EXAMPLES / "synthetic-crossing.json")
    robot = replace(source.robots[0], start=(4., 3.), goal=(4., 4.))
    record = Track("synthetic", .13, np.array([[0., 4., 2.], [source.tick / 2, 4., 3.],
                                              [source.tick, 4., 4.],
                                              [source.tick * source.max_ticks, 4., 4.]]))
    scene = replace(source, robots=(robot,), tracks=(record,), waypoints=np.array([robot.start, robot.goal]),
                    edges=np.array([[0, 1]]))
    planner = Planner(scene)
    road = planner.maps[0]
    target = min(scene.clearances)
    assert planner.track_gap(0, (-1, 0, road.start), 0) < target
    assert planner.solve(target) is None


def test_world_bounds_occupancy_resolution_search_grid_and_footprint_are_independent(tmp_path):
    source = EXAMPLES / "synthetic-occupancy.json"
    config = json.loads(source.read_text())
    occupancy = config["map"]["occupancy"]
    occupancy["path"] = str(EXAMPLES / occupancy["path"])
    path = tmp_path / "scenario.json"

    def scenario():
        path.write_text(json.dumps(config))
        return load(path)

    first = scenario()
    config["map"]["bounds_m"] = [0, 0, 11, 8]
    assert scenario().obstacles == first.obstacles
    occupancy["resolution_m"] = 0.54
    assert scenario().obstacles != first.obstacles
    config["search"]["grid_step_m"] = 0.57
    assert scenario().grid_step != first.grid_step
    config["robots"][0]["shape"]["length_m"] = 0.91
    config["search"]["clearance_targets_m"] = [0.012]
    last = scenario()
    assert last.clearances == (0.012,)
    assert last.robots[0].polygon.area > first.robots[0].polygon.area
    assert last.bounds == (0, 0, 11, 8)
