from __future__ import annotations

import numpy as np

from q4_element import constitutive_matrix, q4_element_response


COORDINATES = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])


def test_zero_state_has_zero_force_and_geometric_stiffness() -> None:
    state = q4_element_response(COORDINATES, np.zeros(8), 210000.0, 0.3, 1.0)
    assert np.linalg.norm(state.internal_force) < 1.0e-12
    assert np.linalg.norm(state.geometric_stiffness) < 1.0e-12
    assert np.allclose(state.tangent_stiffness, state.material_stiffness)


def test_finite_rigid_rotation_has_zero_strain_and_internal_force() -> None:
    angle = 0.73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    displacements = (COORDINATES @ rotation.T - COORDINATES).reshape(-1)
    state = q4_element_response(COORDINATES, displacements, 210000.0, 0.3, 1.0)
    assert np.max(np.abs(state.green_lagrange_strains)) < 1.0e-12
    assert np.linalg.norm(state.internal_force) < 1.0e-7


def test_uniform_deformation_matches_closed_form_stress() -> None:
    deformation_gradient = np.array([[1.12, 0.08], [0.03, 0.94]])
    displacements = (COORDINATES @ deformation_gradient.T - COORDINATES).reshape(-1)
    state = q4_element_response(COORDINATES, displacements, 210000.0, 0.3, 1.0)
    strain_tensor = 0.5 * (deformation_gradient.T @ deformation_gradient - np.eye(2))
    strain = np.array([strain_tensor[0, 0], strain_tensor[1, 1], 2.0 * strain_tensor[0, 1]])
    second_piola = constitutive_matrix(210000.0, 0.3) @ strain
    stress_tensor = np.array([[second_piola[0], second_piola[2]], [second_piola[2], second_piola[1]]])
    cauchy_tensor = deformation_gradient @ stress_tensor @ deformation_gradient.T / np.linalg.det(deformation_gradient)
    expected_cauchy = np.array([cauchy_tensor[0, 0], cauchy_tensor[1, 1], cauchy_tensor[0, 1]])
    assert np.allclose(state.deformation_gradients, deformation_gradient)
    assert np.allclose(state.green_lagrange_strains, strain)
    assert np.allclose(state.second_piola_stresses, second_piola)
    assert np.allclose(state.cauchy_stresses, expected_cauchy)


def test_consistent_tangent_matches_central_difference() -> None:
    displacement = np.array([0.0, 0.0, 0.02, -0.01, 0.03, 0.01, -0.01, 0.02])
    state = q4_element_response(COORDINATES, displacement, 210000.0, 0.3, 1.0)
    numerical = np.zeros((8, 8))
    step = 1.0e-7
    for column in range(8):
        perturbation = np.zeros(8)
        perturbation[column] = step
        positive = q4_element_response(COORDINATES, displacement + perturbation, 210000.0, 0.3, 1.0).internal_force
        negative = q4_element_response(COORDINATES, displacement - perturbation, 210000.0, 0.3, 1.0).internal_force
        numerical[:, column] = (positive - negative) / (2.0 * step)
    relative_error = np.linalg.norm(numerical - state.tangent_stiffness) / np.linalg.norm(numerical)
    assert relative_error < 2.0e-8


def test_inverted_current_configuration_is_rejected() -> None:
    deformation_gradient = np.array([[-0.1, 0.0], [0.0, 1.0]])
    displacement = (COORDINATES @ deformation_gradient.T - COORDINATES).reshape(-1)
    try:
        q4_element_response(COORDINATES, displacement, 210000.0, 0.3, 1.0)
    except ValueError as error:
        assert "non-positive deformation Jacobian" in str(error)
    else:
        raise AssertionError("inverted element was accepted")
