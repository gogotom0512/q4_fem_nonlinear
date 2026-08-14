"""Total-Lagrangian four-node quadrilateral element.

The implementation uses Green-Lagrange strain, second Piola-Kirchhoff
stress and a Saint Venant-Kirchhoff material.  All integrations and shape
function gradients are evaluated in the reference configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


GAUSS_COORDINATES = np.array(
    [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)], dtype=float
)


@dataclass(frozen=True)
class Q4ElementState:
    """Integrated element response and Gauss-point state."""

    internal_force: np.ndarray
    material_stiffness: np.ndarray
    geometric_stiffness: np.ndarray
    tangent_stiffness: np.ndarray
    gauss_points: np.ndarray
    reference_coordinates: np.ndarray
    deformation_gradients: np.ndarray
    deformation_jacobians: np.ndarray
    green_lagrange_strains: np.ndarray
    second_piola_stresses: np.ndarray
    cauchy_stresses: np.ndarray


def q4_shape_functions(
    xi: float, eta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Q4 shape functions and natural-coordinate derivatives."""

    xi = float(xi)
    eta = float(eta)
    shape = 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ]
    )
    derivative_xi = 0.25 * np.array(
        [-(1.0 - eta), 1.0 - eta, 1.0 + eta, -(1.0 + eta)]
    )
    derivative_eta = 0.25 * np.array(
        [-(1.0 - xi), -(1.0 + xi), 1.0 + xi, 1.0 - xi]
    )
    return shape, derivative_xi, derivative_eta


def constitutive_matrix(
    young_modulus: float,
    poisson_ratio: float,
    problem_type: str = "plane_stress",
) -> np.ndarray:
    """Return the 2D Saint Venant-Kirchhoff material matrix."""

    young_modulus = float(young_modulus)
    poisson_ratio = float(poisson_ratio)
    if young_modulus <= 0.0:
        raise ValueError("young_modulus must be positive")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")

    if problem_type == "plane_stress":
        coefficient = young_modulus / (1.0 - poisson_ratio**2)
        return coefficient * np.array(
            [
                [1.0, poisson_ratio, 0.0],
                [poisson_ratio, 1.0, 0.0],
                [0.0, 0.0, (1.0 - poisson_ratio) / 2.0],
            ]
        )
    if problem_type == "plane_strain":
        coefficient = young_modulus / (
            (1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)
        )
        return coefficient * np.array(
            [
                [1.0 - poisson_ratio, poisson_ratio, 0.0],
                [poisson_ratio, 1.0 - poisson_ratio, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * poisson_ratio) / 2.0],
            ]
        )
    raise ValueError("problem_type must be 'plane_stress' or 'plane_strain'")


def q4_reference_jacobian(
    node_coordinates: np.ndarray,
    derivative_xi: np.ndarray,
    derivative_eta: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Map Q4 derivatives to the reference coordinates X and Y."""

    node_coordinates = np.asarray(node_coordinates, dtype=float)
    if node_coordinates.shape != (4, 2):
        raise ValueError("node_coordinates must have shape (4, 2)")
    natural_derivatives = np.vstack((derivative_xi, derivative_eta))
    jacobian = natural_derivatives @ node_coordinates
    determinant = float(np.linalg.det(jacobian))
    if determinant <= 0.0:
        raise ValueError(
            "reference Jacobian determinant must be positive; "
            f"received {determinant:.6e}"
        )
    reference_derivatives = np.linalg.solve(jacobian, natural_derivatives)
    return (
        jacobian,
        determinant,
        reference_derivatives[0],
        reference_derivatives[1],
    )


def deformation_kinematics(
    element_displacement: np.ndarray,
    derivative_x: np.ndarray,
    derivative_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return displacement gradient, F and Green-Lagrange strain vector."""

    displacement = np.asarray(element_displacement, dtype=float)
    if displacement.shape != (8,):
        raise ValueError("element_displacement must have shape (8,)")
    nodal_displacement = displacement.reshape(4, 2)
    displacement_gradient = nodal_displacement.T @ np.column_stack(
        (derivative_x, derivative_y)
    )
    deformation_gradient = np.eye(2) + displacement_gradient
    green_lagrange_tensor = 0.5 * (
        deformation_gradient.T @ deformation_gradient - np.eye(2)
    )
    green_lagrange_vector = np.array(
        [
            green_lagrange_tensor[0, 0],
            green_lagrange_tensor[1, 1],
            2.0 * green_lagrange_tensor[0, 1],
        ]
    )
    return displacement_gradient, deformation_gradient, green_lagrange_vector


def total_lagrangian_b_matrix(
    deformation_gradient: np.ndarray,
    derivative_x: np.ndarray,
    derivative_y: np.ndarray,
) -> np.ndarray:
    """Return the displacement-dependent strain variation matrix B_TL."""

    deformation_gradient = np.asarray(deformation_gradient, dtype=float)
    b_matrix = np.zeros((3, 8), dtype=float)
    for node in range(4):
        nx = derivative_x[node]
        ny = derivative_y[node]
        u_dof = 2 * node
        v_dof = u_dof + 1
        b_matrix[:, u_dof] = (
            deformation_gradient[0, 0] * nx,
            deformation_gradient[0, 1] * ny,
            deformation_gradient[0, 0] * ny
            + deformation_gradient[0, 1] * nx,
        )
        b_matrix[:, v_dof] = (
            deformation_gradient[1, 0] * nx,
            deformation_gradient[1, 1] * ny,
            deformation_gradient[1, 0] * ny
            + deformation_gradient[1, 1] * nx,
        )
    return b_matrix


def geometric_gradient_matrix(
    derivative_x: np.ndarray, derivative_y: np.ndarray
) -> np.ndarray:
    """Return G mapping nodal increments to displacement-gradient increments."""

    gradient = np.zeros((4, 8), dtype=float)
    for node in range(4):
        u_dof = 2 * node
        v_dof = u_dof + 1
        gradient[0, u_dof] = derivative_x[node]
        gradient[1, u_dof] = derivative_y[node]
        gradient[2, v_dof] = derivative_x[node]
        gradient[3, v_dof] = derivative_y[node]
    return gradient


def stress_vector_to_tensor(stress: np.ndarray) -> np.ndarray:
    """Convert [Sxx, Syy, Sxy] to a symmetric tensor."""

    stress = np.asarray(stress, dtype=float)
    return np.array([[stress[0], stress[2]], [stress[2], stress[1]]])


def stress_tensor_to_vector(stress: np.ndarray) -> np.ndarray:
    """Convert a symmetric 2D stress tensor to [xx, yy, xy]."""

    stress = np.asarray(stress, dtype=float)
    return np.array([stress[0, 0], stress[1, 1], stress[0, 1]])


def q4_element_response(
    node_coordinates: np.ndarray,
    element_displacement: np.ndarray,
    young_modulus: float,
    poisson_ratio: float,
    thickness: float,
    problem_type: str = "plane_stress",
) -> Q4ElementState:
    """Integrate internal force, consistent tangent and Gauss-point fields."""

    node_coordinates = np.asarray(node_coordinates, dtype=float)
    element_displacement = np.asarray(element_displacement, dtype=float)
    thickness = float(thickness)
    if node_coordinates.shape != (4, 2):
        raise ValueError("node_coordinates must have shape (4, 2)")
    if element_displacement.shape != (8,):
        raise ValueError("element_displacement must have shape (8,)")
    if thickness <= 0.0:
        raise ValueError("thickness must be positive")

    material = constitutive_matrix(
        young_modulus, poisson_ratio, problem_type
    )
    internal_force = np.zeros(8)
    material_stiffness = np.zeros((8, 8))
    geometric_stiffness = np.zeros((8, 8))
    natural_points: list[tuple[float, float]] = []
    reference_points: list[np.ndarray] = []
    gradients: list[np.ndarray] = []
    determinants: list[float] = []
    strains: list[np.ndarray] = []
    second_piola: list[np.ndarray] = []
    cauchy: list[np.ndarray] = []

    for eta in GAUSS_COORDINATES:
        for xi in GAUSS_COORDINATES:
            shape, derivative_xi, derivative_eta = q4_shape_functions(xi, eta)
            _, det_j0, derivative_x, derivative_y = q4_reference_jacobian(
                node_coordinates, derivative_xi, derivative_eta
            )
            _, deformation_gradient, strain = deformation_kinematics(
                element_displacement, derivative_x, derivative_y
            )
            deformation_jacobian = float(np.linalg.det(deformation_gradient))
            if deformation_jacobian <= 0.0:
                raise ValueError(
                    "non-positive deformation Jacobian at Gauss point "
                    f"({xi:.6f}, {eta:.6f}): J={deformation_jacobian:.6e}"
                )
            b_matrix = total_lagrangian_b_matrix(
                deformation_gradient, derivative_x, derivative_y
            )
            second_piola_vector = material @ strain
            second_piola_tensor = stress_vector_to_tensor(second_piola_vector)
            gradient_matrix = geometric_gradient_matrix(
                derivative_x, derivative_y
            )
            stress_hat = np.zeros((4, 4))
            stress_hat[:2, :2] = second_piola_tensor
            stress_hat[2:, 2:] = second_piola_tensor
            integration_weight = thickness * det_j0

            internal_force += (
                b_matrix.T @ second_piola_vector * integration_weight
            )
            material_stiffness += (
                b_matrix.T @ material @ b_matrix * integration_weight
            )
            geometric_stiffness += (
                gradient_matrix.T
                @ stress_hat
                @ gradient_matrix
                * integration_weight
            )
            cauchy_tensor = (
                deformation_gradient
                @ second_piola_tensor
                @ deformation_gradient.T
                / deformation_jacobian
            )
            natural_points.append((xi, eta))
            reference_points.append(shape @ node_coordinates)
            gradients.append(deformation_gradient)
            determinants.append(deformation_jacobian)
            strains.append(strain)
            second_piola.append(second_piola_vector)
            cauchy.append(stress_tensor_to_vector(cauchy_tensor))

    tangent = material_stiffness + geometric_stiffness
    arrays = (internal_force, material_stiffness, geometric_stiffness, tangent)
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise FloatingPointError("element response contains a non-finite value")
    if not np.allclose(tangent, tangent.T, rtol=1.0e-10, atol=1.0e-8):
        raise FloatingPointError("element tangent stiffness is not symmetric")

    return Q4ElementState(
        internal_force=internal_force,
        material_stiffness=material_stiffness,
        geometric_stiffness=geometric_stiffness,
        tangent_stiffness=tangent,
        gauss_points=np.asarray(natural_points),
        reference_coordinates=np.asarray(reference_points),
        deformation_gradients=np.asarray(gradients),
        deformation_jacobians=np.asarray(determinants),
        green_lagrange_strains=np.asarray(strains),
        second_piola_stresses=np.asarray(second_piola),
        cauchy_stresses=np.asarray(cauchy),
    )


def plane_stress_von_mises(stresses: np.ndarray) -> np.ndarray:
    """Calculate 2D von Mises stress from [sigma_x, sigma_y, tau_xy]."""

    stresses = np.asarray(stresses, dtype=float)
    return np.sqrt(
        stresses[..., 0] ** 2
        - stresses[..., 0] * stresses[..., 1]
        + stresses[..., 1] ** 2
        + 3.0 * stresses[..., 2] ** 2
    )
