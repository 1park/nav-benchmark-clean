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


def test_forward_only_moves_along_heading_and_turns_at_rest():
    scene = load(EXAMPLES / "synthetic-forward-only.json")
    plan = run(scene)["paths"][0]
    frames = np.asarray([sample[1][0] for sample in plan["frames"]])
    times = np.asarray([sample[0] for sample in plan["frames"]])
    delta = np.diff(frames[:, :2], axis=0)
    yaw = frames[:-1, 4]
    turn = np.abs(np.arctan2(np.sin(np.diff(frames[:, 4])), np.cos(np.diff(frames[:, 4]))))
    moving = np.linalg.norm(delta, axis=1) > 1e-8
    facing = np.column_stack((np.cos(yaw), np.sin(yaw)))
    assert np.all(np.sum(facing[moving] * delta[moving], axis=1) > 0)
    assert np.allclose(turn[moving], 0, atol=1e-8)
    assert np.any(turn[~moving] > 1e-3)
    assert np.max(turn / np.diff(times)) <= scene.robots[0].angular_limits[0] + 1e-8
    assert plan["length_m"] == pytest.approx(5.2)


def test_reverse_toggle_in_corridor_too_narrow_to_turn():
    scene = load(EXAMPLES / "synthetic-forward-only.json")
    robot = replace(scene.robots[0], start=(1.3, 2.0), goal=(4.7, 2.0))
    scene = replace(scene, bounds=(0, 0, 6, 4),
                    obstacles=((0, 0, 6, 1.74), (0, 2.26, 6, 4)),
                    robots=(robot,), waypoints=np.array([robot.start, robot.goal]),
                    edges=np.array([[0, 1]]), clearances=(0.06,))
    assert not run(scene)["paths"]
    reversed_scene = replace(scene, robots=(replace(robot, allow_reverse=True),))
    plan = run(reversed_scene)["paths"][0]
    frames = np.asarray([sample[1][0] for sample in plan["frames"]])
    assert plan["length_m"] == pytest.approx(3.4)
    assert plan["clearance_m"] >= scene.clearances[0]
    assert np.all(np.cos(frames[:, 4]) < -0.99)


def test_joint_clearance_during_turn_can_be_smaller_than_endpoints():
    scene = load(EXAMPLES / "synthetic-forward-only.json")
    base = scene.robots[0]
    robot = replace(base, start=(2.0, 2.0), goal=(4.0, 2.0))
    other_position = (2.0, 2.36)
    other = replace(base, vertices=base.vertices * 0.16, start=other_position, goal=other_position)
    scenario = replace(scene, robots=(robot, other), obstacles=(),
                       waypoints=np.array([robot.start, robot.goal, other_position]),
                       edges=np.array([[0, 1]]), clearances=(0.06,))
    planner = Planner(scenario)
    road, held = planner.maps
    wait = (-1, 0, held.start)
    assert planner.initial_gap() > scenario.clearances[0]
    turns = [i for i in road.outgoing[road.start] if road.moves[i].length == 0]
    assert len(turns) == 2
    assert any(planner.pair_gap(0, 1, (turn, tick, -1), wait) < scenario.clearances[0]
               for turn in turns for tick in range(road.moves[turn].ticks))


def test_curve_rounds_corner_without_an_intermediate_stop():
    from navbench.curves import Curve

    scene = load(EXAMPLES / "synthetic-curve.json")
    robot = scene.robots[0]
    planner = Planner(scene)
    target = min(scene.clearances)
    actions = planner.solve(target)
    used = {steps[0].move for steps in actions}
    assert len(used) == 1
    curve = planner.maps[0].moves[used.pop()]
    assert isinstance(curve, Curve)

    t = np.linspace(0, curve.ticks * curve.tick, 2001)
    position, speed = curve.at(t)
    yaw = np.unwrap(curve.yaw_at(t))
    tangent = np.column_stack((np.cos(yaw), np.sin(yaw)))
    assert np.all(np.sum(tangent[1:-1] * np.gradient(position, t, axis=0)[1:-1], axis=1) > 0)
    assert np.all(speed[1:-1] > 0)
    assert speed.max() <= robot.speed
    omega = np.gradient(yaw, t)
    alpha = np.gradient(omega, t)
    assert np.max(np.abs(omega)) <= robot.angular_limits[0]
    assert np.max(alpha) <= robot.angular_limits[1]
    assert np.min(alpha) >= -robot.angular_limits[2]
    acceleration = np.linalg.norm(np.gradient(tangent * speed[:, None], t, axis=0), axis=1)
    assert acceleration.max() <= min(robot.acceleration, robot.deceleration)

    unrounded = replace(scene, robots=(replace(robot, smooth_corners=False),))
    smooth = planner.record(actions, target)
    pivot = run(unrounded)["paths"][0]
    assert smooth["length_m"] < pivot["length_m"]
    assert smooth["duration_s"] < pivot["duration_s"]


def test_blocked_corner_cut_uses_straight_drives_and_in_place_turn():
    from navbench.curves import Curve
    from navbench.motion import Turn

    original = load(EXAMPLES / "synthetic-curve.json")
    scene = replace(original, obstacles=((3.83, 2.73, 4.23, 3.0),))
    planner = Planner(scene)
    target = min(scene.clearances)
    actions = planner.solve(target)
    assert actions
    used = [planner.maps[0].moves[steps[0].move] for steps in actions if steps[0].move >= 0]
    assert any(isinstance(move, Turn) for move in used)
    assert not any(isinstance(move, Curve) for move in used)
    assert planner.record(actions, target)["clearance_m"] >= target


def test_curve_caps_speed_for_a_zone_that_touches_the_corner():
    from navbench.curves import Curve

    original = load(EXAMPLES / "synthetic-curve.json")
    cap = 0.24
    scene = replace(original, zones=(((3.82, 2.73, 4.24, 3.05), cap),))
    planner = Planner(scene)
    curves = [move for move in planner.maps[0].moves if isinstance(move, Curve)]
    assert curves
    for move in curves:
        t = np.linspace(0, move.ticks * move.tick, 1001)
        assert move.at(t)[1].max() <= cap


def test_velocity_lattice_carries_speed_from_straight_to_curve_to_straight():
    from navbench.velocity_lattice import VelocityMove

    scene = load(EXAMPLES / "synthetic-velocity-lattice.json")
    planner = Planner(scene)
    target = min(scene.clearances)
    actions = planner.solve(target)
    assert actions
    result = planner.record(actions, target)
    moves = result["primitives"][0]
    assert [move["kind"] for move in moves] == ["straight", "curve", "straight"]
    for first, second in zip(moves[:-1], moves[1:], strict=True):
        assert first["end_m"] == second["start_m"]
        assert first["end_s"] == pytest.approx(second["start_s"])
        assert first["end_velocity_mps"] == pytest.approx(second["start_velocity_mps"])
        assert second["start_velocity_mps"] > 0
    assert moves[0]["start_velocity_mps"] == 0
    assert moves[-1]["end_velocity_mps"] == 0
    road = planner.maps[0]
    curve = next(road.moves[steps[0].move] for steps in actions
                 if isinstance(road.moves[steps[0].move], VelocityMove) and road.changes_heading(steps[0]))
    t = np.linspace(0, curve.duration, 2001)
    position, speed = curve.at(t)
    assert np.all(speed > 0)
    assert np.max(speed) <= road.robot.speed
    assert np.allclose(position[[0, -1]], [moves[1]["start_m"], moves[1]["end_m"]])
    yaw = np.unwrap(curve.yaw_at(t))
    angular = np.gradient(yaw, t, edge_order=2)
    assert np.allclose(angular[[0, -1]], 0, atol=1e-5)
    assert np.max(np.abs(angular)) <= road.robot.angular_limits[0]
    assert np.max(np.abs(np.gradient(angular, t))) <= min(road.robot.angular_limits[1:])
    linear = np.gradient(speed, t)
    assert linear.max() <= road.robot.acceleration
    assert linear.min() >= -road.robot.deceleration
    baseline = replace(scene, planner="rest_to_rest",
                       robots=(replace(scene.robots[0], smooth_corners=True),))
    assert result["duration_s"] < run(baseline)["paths"][0]["duration_s"]


def test_velocity_lattice_can_pivot_and_wait_only_at_zero_speed():
    from navbench.motion import Turn

    original = load(EXAMPLES / "synthetic-velocity-lattice.json")
    scene = replace(original, robots=(replace(original.robots[0], yaw=np.pi,
                                             vertices=-original.robots[0].vertices),))
    planner = Planner(scene)
    road = planner.maps[0]
    target = min(scene.clearances)
    actions = planner.solve(target)
    assert actions and isinstance(road.moves[actions[0][0].move], Turn)
    for node, velocity in enumerate(road.velocities):
        if velocity != 0:
            choices = road.choices(road.at_node(node), target)
            assert all(step.move >= 0 and not isinstance(road.moves[step.move], Turn) for step in choices)


def test_velocity_lattice_speed_zone_caps_curve_and_its_join():
    original = load(EXAMPLES / "synthetic-velocity-lattice.json")
    cap = 0.31
    scene = replace(original, zones=(((3.2, 2.2, 4.6, 3.5), cap),), max_ticks=250)
    path = run(scene)["paths"][0]
    frames = np.asarray([frame[1][0] for frame in path["frames"]])
    assert np.any(frames[:, 3] == cap)
    assert np.all(frames[:, 2] <= frames[:, 3] + 1e-9)
    for move in path["primitives"][0]:
        if move["kind"] == "curve":
            assert max(move["start_velocity_mps"], move["end_velocity_mps"]) <= cap


def test_velocity_lattice_two_robot_crossing():
    source = load(EXAMPLES / "synthetic-crossing.json")
    robots = tuple(replace(robot, drive="differential", angular_limits=(1.2, 1.5, 1.6))
                   for robot in source.robots)
    scene = replace(source, robots=robots, planner="velocity_lattice", clearances=(0.07,))
    result = run(scene)
    path = result["paths"][0]
    assert path["clearance_m"] >= scene.clearances[0]
    assert path["length_m"] == pytest.approx(11.4)
    for sequence in path["primitives"]:
        assert sequence[0]["start_velocity_mps"] == sequence[-1]["end_velocity_mps"] == 0


def test_long_collinear_actions_cruise_and_keep_clearance():
    from navbench.motion import Motion

    source = load(EXAMPLES / "synthetic-velocity-lattice.json")
    points = np.column_stack((np.linspace(0.9, 5.7, 13), np.full(13, 1.5)))
    robot = replace(source.robots[0], start=tuple(points[0]), goal=tuple(points[-1]))
    scene = replace(source, robots=(robot,), obstacles=(), zones=(), tick=0.17, waypoints=points,
                    edges=np.column_stack((np.arange(12), np.arange(1, 13))), clearances=(0.06,))
    planner = Planner(scene)
    actions = planner.solve(scene.clearances[0])
    plan = planner.record(actions, scene.clearances[0])
    assert [part["kind"] for part in plan["primitives"][0]] == ["straight"]
    assert plan["length_m"] == pytest.approx(4.8)
    speeds = np.array([frame[1][0][2] for frame in plan["frames"]])
    assert np.count_nonzero(speeds >= robot.speed - 1e-8) >= 15
    move = planner.maps[0].moves[actions[0][0].move]
    assert isinstance(move, Motion)
    assert move.speeds[[0, -1]].tolist() == [0, 0]


def test_off_grid_endpoints_use_exact_axis_in_narrow_corridor():
    source = load(EXAMPLES / "synthetic-velocity-lattice.json")
    robot = replace(source.robots[0], start=(0.7, 1.13), goal=(3.9, 1.13))
    scene = replace(source, robots=(robot,), bounds=(0., 0., 4.6, 2.), edges=None,
                    waypoints=np.empty((0, 2)), grid_step=0.21, connection_radius=0.31,
                    obstacles=((0, 0, 4.6, 0.9), (0, 1.36, 4.6, 2)),
                    clearances=(0.065,))
    result = run(scene)
    path = result["paths"][0]
    xyz = np.array([frame[1][0] for frame in path["frames"]])
    assert np.allclose(xyz[:, 1], robot.start[1])
    assert path["clearance_m"] == pytest.approx(0.07)
    assert path["clearance_components_m"]["static_and_boundary"] == pytest.approx(0.07)


def test_straight_profile_crosses_slow_zone_with_local_braking():
    from navbench.motion import straight_lattice_profile

    source = load(EXAMPLES / "synthetic-velocity-lattice.json")
    robot = source.robots[0]
    move = straight_lattice_profile(np.array([0., 0]), np.array([6., 0]), robot,
                                   ((2.2, 3.4, 0.29),), 0, 0, 0.19, 150)
    time = np.linspace(0, move.duration, 4001)
    positions, speeds = move.at(time)
    inside = (2.2 <= positions[:, 0]) & (positions[:, 0] <= 3.4)
    assert speeds[inside].max() <= 0.29 + 1e-9
    assert speeds[~inside].max() > 0.7
    assert move.accelerations.max() <= robot.acceleration + 1e-9
    assert move.accelerations.min() >= -robot.deceleration - 1e-9
    assert move.duration == pytest.approx(move.ticks * 0.19)


def test_velocity_lattice_enforces_final_heading():
    source = load(EXAMPLES / "synthetic-velocity-lattice.json")
    requested = 2.21
    robot = replace(source.robots[0], goal_yaw=requested)
    scene = replace(source, robots=(robot,), clearances=(0.06,))
    result = run(scene)
    path = result["paths"][0]
    final = path["frames"][-1][1][0]
    assert final[:2] == pytest.approx(robot.goal)
    assert final[2] == pytest.approx(0)
    assert np.arctan2(np.sin(final[4] - requested), np.cos(final[4] - requested)) == pytest.approx(0, abs=1e-9)
    assert path["primitives"][0][-1]["kind"] == "pivot"


def test_velocity_lattice_enforces_centripetal_acceleration():
    from navbench.velocity_lattice import smooth_geometry, velocity_profile

    source = load(EXAMPLES / "synthetic-velocity-lattice.json")
    curve = smooth_geometry(*np.array([[0.7, 0.7], [3.4, 0.7], [3.4, 2.5]]))
    fast = source.robots[0]
    restricted = replace(fast, centripetal_limit=0.038)
    unrestricted = velocity_profile(curve, fast, fast.speed, 0.12, 0.12, source.tick, source.max_ticks)
    move = velocity_profile(curve, restricted, restricted.speed, 0.12, 0.12, source.tick, source.max_ticks)
    time = np.linspace(0, move.duration, 3001)
    angular = np.gradient(np.unwrap(move.yaw_at(time)), time, edge_order=2)
    assert (np.abs(angular) * move.at(time)[1]).max() <= restricted.centripetal_limit + 1e-7
    assert move.duration > unrestricted.duration


def test_zero_requested_clearance_still_rejects_contact(tmp_path):
    config = json.loads((EXAMPLES / "synthetic-forward-only.json").read_text())
    config["search"]["clearance_targets_m"] = [0, 0.05, 0.10]
    config["search"]["adaptive_clearance"] = {"path_count": 5, "max_trials": 8}
    # The obstacle touches the initial footprint's west-facing tip.
    config["map"]["obstacles_m"] = [[0, 2.2, 1.4 - 0.33, 2.6]]
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(config))
    result = run(load(path))
    assert result["paths"] == []
    assert result["clearance_trials"][0] == {"target_m": 0.0, "feasible": False, "clearance_m": None}
    assert result["clearance_sweep_stop_reason"] == "no_feasible_seed"


def test_configured_jerk_and_centripetal_force_bound_continuous_motion(tmp_path):
    from navbench.velocity_lattice import VelocityMove

    config = json.loads((EXAMPLES / "synthetic-velocity-lattice.json").read_text())
    config["robots"][0].update(max_jerk_mps3=0.8, mass_kg=10, max_centripetal_force_n=1.8,
                               max_accel_centripetal=0.24)
    config["search"]["clearance_targets_m"] = [0.06]
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(config))
    scene = load(path)
    robot = scene.robots[0]
    assert robot.centripetal_limit == pytest.approx(0.18)
    planner = Planner(scene)
    actions = planner.solve(0.06)
    report = planner.record(actions, 0.06)
    sequence = report["primitives"][0]
    assert [primitive["kind"] for primitive in sequence] == ["straight", "curve", "straight"]
    assert all(primitive["end_velocity_mps"] > 0 for primitive in sequence[:-1])
    for steps in actions:
        step = steps[0]
        if step.move < 0 or step.elapsed:
            continue
        motion = planner.maps[0].moves[step.move]
        assert isinstance(motion, VelocityMove)
        time = np.linspace(0, motion.duration, 2001)
        _, speed = motion.at(time)
        acceleration = np.gradient(speed, time, edge_order=2)
        jerk = np.gradient(acceleration, time, edge_order=2)
        angular_speed = np.gradient(np.unwrap(motion.yaw_at(time)), time, edge_order=2)
        assert np.allclose(acceleration[[0, -1]], 0, atol=1e-5)
        assert np.max(np.abs(jerk)) <= robot.max_jerk + 1e-5
        assert np.max(np.abs(speed * angular_speed)) * robot.mass_kg <= robot.max_centripetal_force_n + 1e-5


def test_jerk_limited_straight_obeys_local_speed_zone():
    from navbench.velocity_lattice import Geometry, VelocityEdge

    base = load(EXAMPLES / "synthetic-velocity-lattice.json")
    robot = replace(base.robots[0], max_jerk=0.8)
    curve = Geometry(np.array([[0., 0.], [5.3, 0.]]))
    motion = VelocityEdge(curve, robot, robot.speed, 0, 0, base.tick, 2 * base.max_ticks,
                          ((2.0, 3.2, 0.3),)).resolve()
    assert motion is not None
    points, speeds = motion.at(np.linspace(0, motion.duration, 4001))
    in_zone = (2.0 <= points[:, 0]) & (points[:, 0] <= 3.2)
    assert np.any(in_zone)
    assert speeds[in_zone].max() <= 0.3 + 1e-9
