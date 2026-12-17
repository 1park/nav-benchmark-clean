# Navigation benchmark

A configurable offline planner and browser viewer for single-robot navigation and multi-robot crossings. Compare feasible trajectories by distance or arrival time and minimum clearance.

## Run a synthetic example

~~~bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m navbench examples/synthetic-crossing.json --output runs/crossing
open runs/crossing/report.html
~~~

Open the report directly in a browser. Select a trajectory and scrub or play it to see footprint positions, speed profiles and local speed limits. The output directory also contains result.json for analysis.

The example files contain invented dimensions and parameters. [Synthetic crossing](examples/synthetic-crossing.json) uses an explicit waypoint graph. [Synthetic occupancy](examples/synthetic-occupancy.json) builds a graph from an occupancy grid. The [forward-only turn](examples/synthetic-forward-only.json) and [smooth corner](examples/synthetic-curve.json) examples use differential drive.

## Configuration

| Field | Meaning |
| --- | --- |
| map.bounds_m | Rectangular world extent as [min_x, min_y, max_x, max_y]. |
| map.occupancy | Optional occupancy file. Set path, resolution_m and origin_m separately from the world bounds. Accepts a Moving AI .map file or a JSON matrix with 0 for free and 1 for occupied. Rows start at the lower y edge by default. Set first_row_is_north to true to flip them. |
| map.obstacles_m · map.speed_zones | Optional rectangular obstacles and zones. Give each zone bounds_m and max_velocity_mps. Overlapping zones use the lowest speed limit. |
| map.waypoints_m · map.edges | Optional explicit bidirectional graph. Include every robot start and goal as waypoints when supplying edges. Omit edges to generate connections from the search grid. |
| search.grid_step_m · search.connection_radius_m | Position sampling and edge connection distance for automatic graphs. Independent of occupancy resolution. |
| robots[].shape | ellipse takes the full length_m and width_m. polygon takes vertices_m around the robot reference point and must be convex. The supplied outline should contain the physical robot. |
| robots[] | Set id, start_m, goal_m, yaw_deg, max_velocity_mps, max_acceleration_mps2 and max_deceleration_mps2 per robot. Differential robots may also set goal_yaw_deg and max_accel_centripetal (m/s²). |
| search | Set tick_s, horizon_s and a list of nonnegative clearance_targets_m. The objective is length for combined distance or time for the last arrival. Optional verification_step_s controls the maximum interval used in collision checks. |
| moving_obstacles | Optional circular obstacles with radius_m and samples [seconds, x, y] or a CSV with a header. The planner linearly interpolates positions. Supply samples covering the planning horizon. |

Coordinates and quantities use SI units. The grid resolution controls how occupancy cells are interpreted. The world extent clips valid travel, and the search grid controls where the planner can place waypoints. Robot dimensions determine the footprint swept along each candidate edge.

For project-specific values, put configurations and map inputs under local/ and keep generated reports under runs/. Both directories are ignored by Git. Paths to occupancy files and track CSVs are relative to the configuration file.

## Adaptive clearance sampling

Add adaptive_clearance to the search object to refine the initial clearance targets:

~~~json
{
  "clearance_targets_m": [0, 0.05, 0.10, 0.15, 0.20],
  "adaptive_clearance": {"path_count": 5, "min_step_m": 0.005, "max_trials": 20}
}
~~~

The planner first tries every seed. If 0, 5 and 10 cm are feasible, it can refine at 2.5 and 7.5 cm. If only 0 and 5 cm are feasible, it starts refining at 1, 2 and 3 cm. A zero target still requires separation between obstacles and the footprint.

The search stops when it has the requested number of non-dominated paths, reaches the query budget, or exhausts the intervals at the requested resolution. A scene can yield fewer distinct paths. The result JSON reports each attempted threshold in clearance_trials and the reason the sweep finished in clearance_sweep_stop_reason.

## Continuous-speed state lattice

[The velocity lattice example](examples/synthetic-velocity-lattice.json) drives straight, rounds a corner, and continues straight without a stop at either join. Run it standalone in Python:

~~~bash
.venv/bin/python -m navbench examples/synthetic-velocity-lattice.json -o runs/lattice
open runs/lattice/report.html
~~~

Enable this planner with these fields in the search object:

~~~json
{
  "planner": "velocity_lattice",
  "objective": "time",
  "speed_fractions": [0, 0.30, 0.55, 0.75, 1.0]
}
~~~

Each robot must use the differential motion model. The state includes x, y, yaw and signed longitudinal velocity. Speed fractions are relative to each robot's maximum speed. The planner starts and ends at rest. If goal_yaw_deg is set, a stopped state at that heading is required. It can wait or pivot only in a state with zero speed, and reversing requires a stop before changing direction. Retain allow_reverse: false for forward-only paths. Curve primitives have zero curvature at both ends, so they can connect to straight primitives with continuous pose, linear velocity and angular velocity.

Collinear links can be combined into a single motion with acceleration, cruising and braking. On straight links, speed-zone limits apply to the affected section of the swept footprint, and braking starts before entry. Quantized duration preserves the entry and exit speeds. Automatic grids add sparse links through the exact start and goal axes and check a direct connection against the footprint. Explicit waypoint graphs only gain shortcuts along existing collinear chains.

Curves use a selection of timing profiles with linear, angular and optional centripetal acceleration limits. If a curve might touch a speed zone, its full duration obeys that limit. The planner checks other robots and tracked obstacles along timed trajectories. The result JSON includes signed entry and exit speeds and separate conservative clearance values for the static map and boundary, other robots, and tracked obstacles. The HTML report shows the carried speed across joins.

Time is minimized over the constructed position and heading graph, speed bins and action durations. The planner verifies transition timing and curved sweeps on demand. Actions still align to whole ticks for scheduling, and available curve profiles form a finite set. A coarser graph or coarser speed bins can exclude feasible trajectories. Include positive speed fractions below reduced zone limits when you need to carry speed through those zones. The existing rest_to_rest planner remains the default for old configurations.

### Jerk and centripetal force

Add these optional fields to a differential robot. The jerk limit requires the velocity lattice planner.

~~~json
{
  "max_jerk_mps3": 0.8,
  "mass_kg": 10.0,
  "max_centripetal_force_n": 1.8
}
~~~

max_jerk_mps3 bounds the time derivative of longitudinal acceleration. Straight and curved primitives can carry speed through their joins, with zero longitudinal acceleration at each join. This setting covers longitudinal motion. Pivots continue to use the angular speed and acceleration limits.

mass_kg is the total robot and payload mass. The planner derives the centripetal acceleration cap as max_centripetal_force_n divided by mass_kg. If max_accel_centripetal is also set, the lower acceleration cap applies. The speed, acceleration, force and jerk checks cover the full trajectory between timing samples. Because timing choices are discrete and join acceleration is fixed, a tight jerk limit may give a slower plan or exhaust the planning horizon.

## Motion model

Set each robot's motion model separately. The default is holonomic, with fixed yaw and straight translation in any direction. For straight driving and in-place turns, use these robot fields alongside the existing footprint and linear limits:

~~~json
{
  "motion_model": "differential",
  "allow_reverse": false,
  "yaw_deg": 90,
  "max_angular_velocity_radps": 1.2,
  "max_angular_acceleration_radps2": 1.5,
  "max_angular_deceleration_radps2": 1.6
}
~~~

In differential mode, the robot drives along its body heading and turns in place at waypoints. Reverse actions are disabled by default. Set allow_reverse to true to add straight backward actions. Initial yaw is measured counterclockwise from +x. The robot may arrive at the goal in any heading when goal_yaw_deg is omitted. The HTML viewer shows the footprint turning and points along the robot's heading.

In the rest_to_rest planner, to drive through an open corner while changing heading, add `"smooth_corners": true`. The planner can replace two straight links and the intervening pivot with one forward quadratic Bézier trajectory. Speed stays positive through the curve, and the footprint heading follows the tangent. Each curve starts and ends at rest. The planner can still use an in-place turn when a rounded corner is obstructed or when the selected objective favors it. The option defaults to false.

Linear and angular speed, acceleration and braking limits govern the curved trajectories. If a curve may overlap a reduced-speed zone, it obeys that zone's limit throughout the curve. The planner checks clearance along curves, straight drives, pivots and waits. Solutions depend on the chosen graph, time grid and clearance targets.

Run the tests with `.venv/bin/python -m pytest -q`.
