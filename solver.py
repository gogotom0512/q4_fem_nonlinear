"""Mesh assembly and full Newton-Raphson solution with adaptive load steps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from q4_element import Q4ElementState, q4_element_response


class NonlinearConvergenceError(RuntimeError):
    """Raised when adaptive stepping cannot find a converged equilibrium."""


@dataclass(frozen=True)
class NewtonIteration:
    attempt: int
    iteration: int
    target_load_factor: float
    residual_norm: float
    correction_norm: float


@dataclass(frozen=True)
class LoadStepAttempt:
    attempt: int
    start_load_factor: float
    target_load_factor: float
    increment: float
    converged: bool
    iterations: int
    final_residual_norm: float
    final_correction_norm: float
    monitor_displacement: float
    total_reaction: np.ndarray
    minimum_deformation_jacobian: float
    message: str


@dataclass(frozen=True)
class NonlinearSolution:
    displacement: np.ndarray
    internal_force: np.ndarray
    external_force: np.ndarray
    reaction: np.ndarray
    tangent_stiffness: np.ndarray
    element_states: tuple[Q4ElementState, ...]
    load_factors: np.ndarray
    monitor_displacements: np.ndarray
    converged_steps: tuple[LoadStepAttempt, ...]
    all_attempts: tuple[LoadStepAttempt, ...]
    iteration_history: tuple[NewtonIteration, ...]


def generate_rectangular_q4_mesh(
    length: float,
    height: float,
    n_elements_x: int,
    n_elements_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a structured counter-clockwise Q4 mesh."""

    if length <= 0.0 or height <= 0.0:
        raise ValueError("length and height must be positive")
    if n_elements_x <= 0 or n_elements_y <= 0:
        raise ValueError("element counts must be positive")
    x = np.linspace(0.0, float(length), int(n_elements_x) + 1)
    y = np.linspace(0.0, float(height), int(n_elements_y) + 1)
    nodes = np.array([[xx, yy] for yy in y for xx in x], dtype=float)
    elements = []
    nodes_x = n_elements_x + 1
    for j in range(n_elements_y):
        for i in range(n_elements_x):
            node_1 = j * nodes_x + i
            node_2 = node_1 + 1
            node_4 = node_1 + nodes_x
            node_3 = node_4 + 1
            elements.append((node_1, node_2, node_3, node_4))
    return nodes, np.asarray(elements, dtype=int)


def nodes_to_dofs(node_indices: np.ndarray) -> np.ndarray:
    """Map node indices to interleaved x/y degree-of-freedom indices."""

    node_indices = np.asarray(node_indices, dtype=int).reshape(-1)
    if np.any(node_indices < 0):
        raise ValueError("node indices cannot be negative")
    dofs = np.empty(2 * node_indices.size, dtype=int)
    dofs[0::2] = 2 * node_indices
    dofs[1::2] = 2 * node_indices + 1
    return dofs


def element_dof_indices(element_nodes: np.ndarray) -> np.ndarray:
    """Return the eight global DOFs of one Q4 element."""

    element_nodes = np.asarray(element_nodes, dtype=int)
    if element_nodes.shape != (4,):
        raise ValueError("element_nodes must have shape (4,)")
    return nodes_to_dofs(element_nodes)


def assemble_global_response(
    nodes: np.ndarray,
    elements: np.ndarray,
    displacement: np.ndarray,
    young_modulus: float,
    poisson_ratio: float,
    thickness: float,
    problem_type: str = "plane_stress",
) -> tuple[np.ndarray, np.ndarray, tuple[Q4ElementState, ...]]:
    """Assemble global internal force and consistent tangent stiffness."""

    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    displacement = np.asarray(displacement, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError("nodes must have shape (n_nodes, 2)")
    if elements.ndim != 2 or elements.shape[1] != 4:
        raise ValueError("elements must have shape (n_elements, 4)")
    if displacement.shape != (2 * nodes.shape[0],):
        raise ValueError("displacement has an incompatible shape")
    if np.any(elements < 0) or np.any(elements >= nodes.shape[0]):
        raise ValueError("elements contain invalid node indices")

    internal_force = np.zeros_like(displacement)
    tangent = np.zeros((displacement.size, displacement.size))
    states: list[Q4ElementState] = []
    for connectivity in elements:
        dofs = element_dof_indices(connectivity)
        state = q4_element_response(
            nodes[connectivity],
            displacement[dofs],
            young_modulus,
            poisson_ratio,
            thickness,
            problem_type,
        )
        internal_force[dofs] += state.internal_force
        tangent[np.ix_(dofs, dofs)] += state.tangent_stiffness
        states.append(state)
    return internal_force, tangent, tuple(states)


def _normalised_residual(
    residual: np.ndarray, applied_force: np.ndarray
) -> float:
    denominator = max(float(np.linalg.norm(applied_force)), 1.0)
    return float(np.linalg.norm(residual) / denominator)


def _normalised_correction(
    correction: np.ndarray, current_displacement: np.ndarray
) -> float:
    denominator = max(float(np.linalg.norm(current_displacement)), 1.0)
    return float(np.linalg.norm(correction) / denominator)


def solve_nonlinear(
    nodes: np.ndarray,
    elements: np.ndarray,
    young_modulus: float,
    poisson_ratio: float,
    thickness: float,
    total_force: np.ndarray,
    fixed_dofs: np.ndarray,
    problem_type: str = "plane_stress",
    monitor_dof: int | None = None,
    residual_tolerance: float = 1.0e-8,
    correction_tolerance: float = 1.0e-8,
    max_iterations: int = 30,
    initial_increment: float = 0.05,
    minimum_increment: float = 1.0e-4,
    maximum_increment: float = 0.10,
    fast_iteration_limit: int = 6,
) -> NonlinearSolution:
    """Solve a displacement-constrained static problem by full Newton iteration.

    The load is a fixed-direction dead load.  Failed attempts are rolled back to
    the last converged state and retried with half the load increment.
    """

    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    total_force = np.asarray(total_force, dtype=float)
    fixed_dofs = np.unique(np.asarray(fixed_dofs, dtype=int).reshape(-1))
    number_dofs = 2 * nodes.shape[0]
    if total_force.shape != (number_dofs,):
        raise ValueError("total_force has an incompatible shape")
    if np.any(fixed_dofs < 0) or np.any(fixed_dofs >= number_dofs):
        raise ValueError("fixed_dofs contains invalid indices")
    if monitor_dof is not None and not 0 <= monitor_dof < number_dofs:
        raise ValueError("monitor_dof is outside the global DOF range")
    if residual_tolerance <= 0.0 or correction_tolerance <= 0.0:
        raise ValueError("convergence tolerances must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least one")
    if not 0.0 < minimum_increment <= initial_increment <= maximum_increment:
        raise ValueError(
            "increments must satisfy 0 < minimum <= initial <= maximum"
        )

    all_dofs = np.arange(number_dofs)
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=True)
    if free_dofs.size == 0:
        raise ValueError("the model has no free degrees of freedom")

    committed_displacement = np.zeros(number_dofs)
    load_factor = 0.0
    next_increment = float(initial_increment)
    attempt_number = 0
    attempts: list[LoadStepAttempt] = []
    converged_steps: list[LoadStepAttempt] = []
    iterations_history: list[NewtonIteration] = []
    load_factors = [0.0]
    monitor_displacements = [0.0]

    while load_factor < 1.0 - 1.0e-14:
        increment = min(next_increment, 1.0 - load_factor)
        target_factor = load_factor + increment
        attempt_number += 1
        trial_displacement = committed_displacement.copy()
        last_residual_norm = np.inf
        last_correction_norm = 0.0
        failure_message = "maximum Newton iterations reached"
        converged = False
        state_tuple: tuple[Q4ElementState, ...] = ()
        internal_force = np.zeros(number_dofs)
        tangent = np.zeros((number_dofs, number_dofs))

        for iteration in range(max_iterations + 1):
            try:
                internal_force, tangent, state_tuple = assemble_global_response(
                    nodes,
                    elements,
                    trial_displacement,
                    young_modulus,
                    poisson_ratio,
                    thickness,
                    problem_type,
                )
            except (ValueError, FloatingPointError) as error:
                failure_message = str(error)
                break
            applied_force = target_factor * total_force
            residual = applied_force - internal_force
            last_residual_norm = _normalised_residual(
                residual[free_dofs], applied_force[free_dofs]
            )
            iterations_history.append(
                NewtonIteration(
                    attempt=attempt_number,
                    iteration=iteration,
                    target_load_factor=target_factor,
                    residual_norm=last_residual_norm,
                    correction_norm=last_correction_norm,
                )
            )
            if (
                last_residual_norm <= residual_tolerance
                and last_correction_norm <= correction_tolerance
            ):
                converged = True
                break
            if iteration >= max_iterations:
                break
            try:
                free_tangent = tangent[np.ix_(free_dofs, free_dofs)]
                eigenvalues = np.linalg.eigvalsh(free_tangent)
                largest_eigenvalue = float(np.max(np.abs(eigenvalues)))
                smallest_eigenvalue = float(np.min(np.abs(eigenvalues)))
                if (
                    largest_eigenvalue == 0.0
                    or smallest_eigenvalue
                    <= largest_eigenvalue * 1.0e-14
                ):
                    raise np.linalg.LinAlgError(
                        "free-free tangent is singular or ill-conditioned "
                        f"(spectral ratio={smallest_eigenvalue / max(largest_eigenvalue, 1.0):.3e})"
                    )
                correction_free = np.linalg.solve(
                    free_tangent, residual[free_dofs]
                )
            except np.linalg.LinAlgError as error:
                failure_message = f"singular tangent stiffness: {error}"
                break
            correction = np.zeros(number_dofs)
            correction[free_dofs] = correction_free
            trial_displacement += correction
            trial_displacement[fixed_dofs] = 0.0
            last_correction_norm = _normalised_correction(
                correction_free, trial_displacement[free_dofs]
            )

        monitor_value = (
            float(trial_displacement[monitor_dof])
            if monitor_dof is not None
            else float("nan")
        )
        minimum_j = (
            min(float(np.min(state.deformation_jacobians)) for state in state_tuple)
            if state_tuple
            else float("nan")
        )
        applied_force = target_factor * total_force
        reaction = internal_force - applied_force
        total_reaction = np.array(
            [np.sum(reaction[fixed_dofs[fixed_dofs % 2 == 0]]),
             np.sum(reaction[fixed_dofs[fixed_dofs % 2 == 1]])]
        )
        attempt = LoadStepAttempt(
            attempt=attempt_number,
            start_load_factor=load_factor,
            target_load_factor=target_factor,
            increment=increment,
            converged=converged,
            iterations=min(iteration, max_iterations),
            final_residual_norm=last_residual_norm,
            final_correction_norm=last_correction_norm,
            monitor_displacement=monitor_value,
            total_reaction=total_reaction,
            minimum_deformation_jacobian=minimum_j,
            message="converged" if converged else failure_message,
        )
        attempts.append(attempt)

        if converged:
            committed_displacement = trial_displacement
            load_factor = target_factor
            converged_steps.append(attempt)
            load_factors.append(load_factor)
            monitor_displacements.append(monitor_value)
            if iteration <= fast_iteration_limit:
                next_increment = min(maximum_increment, increment * 1.5)
            else:
                next_increment = increment
        else:
            next_increment = increment * 0.5
            if next_increment < minimum_increment - 1.0e-15:
                raise NonlinearConvergenceError(
                    "adaptive load stepping failed: "
                    f"last converged load factor={load_factor:.8f}, "
                    f"failed target={target_factor:.8f}, "
                    f"next increment={next_increment:.3e} is below "
                    f"minimum_increment={minimum_increment:.3e}; "
                    f"residual={last_residual_norm:.3e}; {failure_message}"
                )

    final_internal, final_tangent, final_states = assemble_global_response(
        nodes,
        elements,
        committed_displacement,
        young_modulus,
        poisson_ratio,
        thickness,
        problem_type,
    )
    final_external = total_force.copy()
    final_reaction = final_internal - final_external
    return NonlinearSolution(
        displacement=committed_displacement,
        internal_force=final_internal,
        external_force=final_external,
        reaction=final_reaction,
        tangent_stiffness=final_tangent,
        element_states=final_states,
        load_factors=np.asarray(load_factors),
        monitor_displacements=np.asarray(monitor_displacements),
        converged_steps=tuple(converged_steps),
        all_attempts=tuple(attempts),
        iteration_history=tuple(iterations_history),
    )
