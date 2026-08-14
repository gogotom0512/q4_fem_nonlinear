"""Reusable geometrically nonlinear Q4 cantilever benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from q4_element import plane_stress_von_mises
from solver import (
    LoadStepAttempt,
    NewtonIteration,
    generate_rectangular_q4_mesh,
    nodes_to_dofs,
    solve_nonlinear,
)


@dataclass(frozen=True)
class CantileverResult:
    length: float
    height: float
    thickness: float
    young_modulus: float
    poisson_ratio: float
    problem_type: str
    n_elements_x: int
    n_elements_y: int
    vertical_load: float
    nodes: np.ndarray
    deformed_nodes: np.ndarray
    elements: np.ndarray
    global_force: np.ndarray
    global_displacement: np.ndarray
    internal_force: np.ndarray
    reaction: np.ndarray
    tangent_stiffness: np.ndarray
    nodal_displacements: np.ndarray
    nodal_reactions: np.ndarray
    loaded_node: int
    left_nodes: np.ndarray
    fixed_dofs: np.ndarray
    total_external_force: np.ndarray
    total_reaction_force: np.ndarray
    force_balance_residual: np.ndarray
    external_moment: float
    reaction_moment: float
    moment_residual: float
    gauss_point_coordinates: np.ndarray
    deformation_gradients: np.ndarray
    deformation_jacobians: np.ndarray
    green_lagrange_strains: np.ndarray
    second_piola_stresses: np.ndarray
    cauchy_stresses: np.ndarray
    cauchy_von_mises: np.ndarray
    load_factors: np.ndarray
    loaded_node_displacement_history: np.ndarray
    converged_steps: tuple[LoadStepAttempt, ...]
    all_attempts: tuple[LoadStepAttempt, ...]
    iteration_history: tuple[NewtonIteration, ...]


def solve_cantilever_case(
    length: float = 100.0,
    height: float = 20.0,
    thickness: float = 1.0,
    young_modulus: float = 210000.0,
    poisson_ratio: float = 0.3,
    problem_type: str = "plane_stress",
    n_elements_x: int = 20,
    n_elements_y: int = 4,
    vertical_load: float = -10000.0,
    residual_tolerance: float = 1.0e-8,
    correction_tolerance: float = 1.0e-8,
    max_iterations: int = 30,
    initial_increment: float = 0.05,
    minimum_increment: float = 1.0e-4,
    maximum_increment: float = 0.10,
) -> CantileverResult:
    """Solve the reference cantilever with a fixed global vertical dead load."""

    nodes, elements = generate_rectangular_q4_mesh(
        length, height, n_elements_x, n_elements_y
    )
    total_dofs = 2 * nodes.shape[0]
    global_force = np.zeros(total_dofs)
    right_middle = np.flatnonzero(
        np.isclose(nodes[:, 0], length) & np.isclose(nodes[:, 1], height / 2.0)
    )
    if right_middle.size != 1:
        raise ValueError(
            "the mesh must contain exactly one node at the right-edge midpoint"
        )
    loaded_node = int(right_middle[0])
    loaded_vertical_dof = 2 * loaded_node + 1
    global_force[loaded_vertical_dof] = vertical_load

    left_nodes = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
    fixed_dofs = nodes_to_dofs(left_nodes)
    solution = solve_nonlinear(
        nodes=nodes,
        elements=elements,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        thickness=thickness,
        total_force=global_force,
        fixed_dofs=fixed_dofs,
        problem_type=problem_type,
        monitor_dof=loaded_vertical_dof,
        residual_tolerance=residual_tolerance,
        correction_tolerance=correction_tolerance,
        max_iterations=max_iterations,
        initial_increment=initial_increment,
        minimum_increment=minimum_increment,
        maximum_increment=maximum_increment,
    )

    nodal_displacements = solution.displacement.reshape(-1, 2)
    nodal_reactions = solution.reaction.reshape(-1, 2)
    deformed_nodes = nodes + nodal_displacements
    total_external_force = np.sum(global_force.reshape(-1, 2), axis=0)
    total_reaction_force = np.sum(nodal_reactions[left_nodes], axis=0)
    force_balance_residual = total_external_force + total_reaction_force

    loaded_position = deformed_nodes[loaded_node]
    external_moment = float(
        loaded_position[0] * vertical_load
    )
    fixed_positions = deformed_nodes[left_nodes]
    fixed_reactions = nodal_reactions[left_nodes]
    reaction_moment = float(
        np.sum(
            fixed_positions[:, 0] * fixed_reactions[:, 1]
            - fixed_positions[:, 1] * fixed_reactions[:, 0]
        )
    )
    moment_residual = external_moment + reaction_moment

    gauss_point_coordinates = np.stack(
        [state.reference_coordinates for state in solution.element_states]
    )
    deformation_gradients = np.stack(
        [state.deformation_gradients for state in solution.element_states]
    )
    deformation_jacobians = np.stack(
        [state.deformation_jacobians for state in solution.element_states]
    )
    green_lagrange_strains = np.stack(
        [state.green_lagrange_strains for state in solution.element_states]
    )
    second_piola_stresses = np.stack(
        [state.second_piola_stresses for state in solution.element_states]
    )
    cauchy_stresses = np.stack(
        [state.cauchy_stresses for state in solution.element_states]
    )

    return CantileverResult(
        length=length,
        height=height,
        thickness=thickness,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        problem_type=problem_type,
        n_elements_x=n_elements_x,
        n_elements_y=n_elements_y,
        vertical_load=vertical_load,
        nodes=nodes,
        deformed_nodes=deformed_nodes,
        elements=elements,
        global_force=global_force,
        global_displacement=solution.displacement,
        internal_force=solution.internal_force,
        reaction=solution.reaction,
        tangent_stiffness=solution.tangent_stiffness,
        nodal_displacements=nodal_displacements,
        nodal_reactions=nodal_reactions,
        loaded_node=loaded_node,
        left_nodes=left_nodes,
        fixed_dofs=fixed_dofs,
        total_external_force=total_external_force,
        total_reaction_force=total_reaction_force,
        force_balance_residual=force_balance_residual,
        external_moment=external_moment,
        reaction_moment=reaction_moment,
        moment_residual=moment_residual,
        gauss_point_coordinates=gauss_point_coordinates,
        deformation_gradients=deformation_gradients,
        deformation_jacobians=deformation_jacobians,
        green_lagrange_strains=green_lagrange_strains,
        second_piola_stresses=second_piola_stresses,
        cauchy_stresses=cauchy_stresses,
        cauchy_von_mises=plane_stress_von_mises(cauchy_stresses),
        load_factors=solution.load_factors,
        loaded_node_displacement_history=solution.monitor_displacements,
        converged_steps=solution.converged_steps,
        all_attempts=solution.all_attempts,
        iteration_history=solution.iteration_history,
    )
