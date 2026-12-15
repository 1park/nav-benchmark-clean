import pytest

from navbench.clearance_sweep import sweep
from navbench.scenario import AdaptiveClearance


SEEDS = (0.0, 0.05, 0.10, 0.15, 0.20)


def test_refines_between_three_feasible_seeds():
    def solve(target):
        return {"length_m": 1 + target, "clearance_m": target} if target <= 0.10 else None

    result = sweep(SEEDS, solve, "length", AdaptiveClearance())
    assert [trial["target_m"] for trial in result.trials] == pytest.approx([*SEEDS, 0.025, 0.075])
    assert len(result.paths) == 5
    assert result.stop_reason == "path_count_reached"


def test_refines_with_centimeter_steps_when_two_seeds_are_feasible():
    def solve(target):
        return {"length_m": 1 + target, "clearance_m": target} if target <= 0.05 else None

    result = sweep(SEEDS, solve, "length", AdaptiveClearance())
    assert [trial["target_m"] for trial in result.trials] == pytest.approx([*SEEDS, 0.01, 0.02, 0.03])
    assert len(result.paths) == 5


def test_duplicate_paths_do_not_count_and_budget_bounds_queries():
    def solve(target):
        return {"duration_s": 2.0, "clearance_m": 0.07} if target <= 0.07 else None

    result = sweep(SEEDS, solve, "time", AdaptiveClearance(max_trials=8))
    assert len(result.paths) == 1
    assert len(result.trials) == 8
    assert result.stop_reason == "trial_budget"
