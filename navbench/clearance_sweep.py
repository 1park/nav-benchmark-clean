"""Search and refine clearance targets within a bounded number of queries."""

from dataclasses import dataclass

from .scenario import EPS


@dataclass(frozen=True)
class SweepResult:
    paths: list
    trials: list
    stop_reason: str


def frontier(paths, objective):
    key = "length_m" if objective == "length" else "duration_s"
    selected = []
    for candidate in sorted(paths, key=lambda path: (path[key], -path["clearance_m"])):
        if not selected or candidate["clearance_m"] > selected[-1]["clearance_m"] + EPS:
            selected.append(candidate)
    return selected


def subdivisions(trials, step):
    ordered = sorted(trials)
    candidates = []
    for low, high in zip(ordered, ordered[1:]):
        path = trials[low]
        # A solution that already meets the upper threshold certifies the same
        # objective value throughout this interval.
        if path is None or path["clearance_m"] >= high - EPS:
            continue
        middle = (low + high) / 2
        if middle - low >= step - EPS:
            candidates.append((trials[high] is None, -(high - low), middle))
    return [target for _, _, target in sorted(candidates)]


def sweep(targets, solve, objective, adaptive=None):
    trials = {}

    def query(target):
        trials[target] = solve(target)

    def paths_found():
        return frontier((path for path in trials.values() if path is not None), objective)

    for target in targets:
        query(target)
    paths = paths_found()
    reason = "fixed_targets"
    if adaptive is not None:
        feasible = [target for target, path in trials.items() if path is not None]
        candidates = []
        if 0 < len(feasible) <= 2 and len(feasible) < len(targets):
            # Start with fine steps in the first viable interval. For a first
            # seed step of 5 cm, this tests 1 cm, 2 cm, 3 cm, and 4 cm.
            low, high = targets[:2]
            step = (high - low) / 5
            if step >= adaptive.min_step_m - EPS:
                candidates = [low + step * part for part in range(1, 5)]
        while len(paths) < adaptive.path_count and len(trials) < adaptive.max_trials:
            if not candidates:
                candidates = subdivisions(trials, adaptive.min_step_m)
            if not candidates:
                break
            query(candidates.pop(0))
            paths = paths_found()

        if len(paths) >= adaptive.path_count:
            reason = "path_count_reached"
        elif len(trials) >= adaptive.max_trials:
            reason = "trial_budget"
        else:
            reason = "no_refinable_intervals" if feasible else "no_feasible_seed"

    return SweepResult(paths, [
        {"target_m": target, "feasible": path is not None,
         "clearance_m": path["clearance_m"] if path is not None else None}
        for target, path in trials.items()
    ], reason)
