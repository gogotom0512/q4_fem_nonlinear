from __future__ import annotations

import numpy as np
import pytest

from cantilever_case import solve_cantilever_case
from solver import NonlinearConvergenceError, solve_nonlinear


def test_small_load_recovers_linear_baseline() -> None:
    result = solve_cantilever_case(vertical_load=-1.0, initial_increment=1.0, maximum_increment=1.0)
    expected_from_linear_solution = -2.36914247e-3
    assert result.nodal_displacements[result.loaded_node, 1] == pytest.approx(expected_from_linear_solution, rel=2.0e-4)


def test_full_10000_n_case_converges_and_balances(full_cantilever) -> None:
    result = full_cantilever
    assert result.load_factors[-1] == pytest.approx(1.0)
    assert len(result.converged_steps) >= 10
    assert np.linalg.norm(result.force_balance_residual) < 1.0e-6
    assert abs(result.moment_residual) < 1.0e-5
    assert np.min(result.deformation_jacobians) > 0.0
    assert result.nodal_displacements[result.loaded_node, 1] < -20.0


def test_failed_newton_attempt_exhausts_minimum_increment() -> None:
    with pytest.raises(NonlinearConvergenceError, match="below minimum_increment"):
        solve_cantilever_case(
            n_elements_x=2,
            n_elements_y=2,
            max_iterations=1,
            initial_increment=1.0,
            minimum_increment=1.0,
            maximum_increment=1.0,
        )


def test_large_step_is_automatically_cut_back() -> None:
    result = solve_cantilever_case(
        n_elements_x=4,
        n_elements_y=2,
        initial_increment=1.0,
        maximum_increment=1.0,
        max_iterations=4,
        minimum_increment=1.0e-3,
    )
    assert result.load_factors[-1] == pytest.approx(1.0)
    assert any(not attempt.converged for attempt in result.all_attempts)


def test_singular_free_body_tangent_is_reported() -> None:
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    elements = np.array([[0, 1, 2, 3]])
    force = np.zeros(8)
    force[3] = -1.0
    with pytest.raises(NonlinearConvergenceError, match="singular tangent stiffness"):
        solve_nonlinear(
            nodes, elements, 210000.0, 0.3, 1.0, force, np.array([], dtype=int),
            initial_increment=1.0, minimum_increment=1.0, maximum_increment=1.0,
        )
