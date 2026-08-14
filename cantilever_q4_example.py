"""Run and plot the 10000 N geometrically nonlinear cantilever example."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from cantilever_case import CantileverResult, solve_cantilever_case


ANSYS_CLASSIC_COLORS = (
    "#0000ff",
    "#00a5ff",
    "#00ffff",
    "#00ff99",
    "#00e600",
    "#a8f000",
    "#ffff00",
    "#ff9900",
    "#ff0000",
)


def ansys_contour_style(
    limits: tuple[float, float],
) -> tuple[np.ndarray, ListedColormap, BoundaryNorm]:
    """Return the classic APDL nine-band rainbow scale for given limits."""

    minimum, maximum = (float(value) for value in limits)
    if not np.isfinite((minimum, maximum)).all() or maximum <= minimum:
        raise ValueError("contour limits must be finite and strictly increasing")
    boundaries = np.linspace(minimum, maximum, 10)
    colormap = ListedColormap(ANSYS_CLASSIC_COLORS, name="ansys_classic_9")
    norm = BoundaryNorm(boundaries, colormap.N, clip=True)
    return boundaries, colormap, norm


def _contour_limits(values: np.ndarray, limits: tuple[float, float] | None) -> tuple[float, float]:
    if limits is not None:
        return float(limits[0]), float(limits[1])
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if maximum <= minimum:
        padding = max(abs(minimum), 1.0) * 1.0e-12
        return minimum - padding, maximum + padding
    return minimum, maximum


def extrapolate_gauss_values_to_nodes(
    elements: np.ndarray, gauss_values: np.ndarray, number_nodes: int
) -> np.ndarray:
    """Extrapolate 2x2 Gauss-point scalar values and average at nodes."""

    g = 1.0 / np.sqrt(3.0)
    gauss_shape = np.array(
        [
            [(1-x)*(1-y)/4, (1+x)*(1-y)/4, (1+x)*(1+y)/4, (1-x)*(1+y)/4]
            for y in (-g, g) for x in (-g, g)
        ]
    )
    extrapolation = np.linalg.inv(gauss_shape)
    sums = np.zeros(number_nodes)
    counts = np.zeros(number_nodes)
    for connectivity, values in zip(elements, gauss_values):
        nodal_values = extrapolation @ values
        sums[connectivity] += nodal_values
        counts[connectivity] += 1.0
    return sums / counts


def _triangulation(coordinates: np.ndarray, elements: np.ndarray) -> mtri.Triangulation:
    triangles = np.vstack((elements[:, [0, 1, 2]], elements[:, [0, 2, 3]]))
    return mtri.Triangulation(coordinates[:, 0], coordinates[:, 1], triangles)


def _draw_mesh(axis: plt.Axes, coordinates: np.ndarray, elements: np.ndarray, **kwargs: object) -> None:
    for connectivity in elements:
        polygon = coordinates[np.r_[connectivity, connectivity[0]]]
        axis.plot(polygon[:, 0], polygon[:, 1], **kwargs)


def plot_cantilever_results(
    result: CantileverResult,
    output_directory: str | Path,
    show: bool = True,
    dpi: int = 300,
    displacement_limits: tuple[float, float] | None = None,
    von_mises_limits: tuple[float, float] | None = None,
) -> tuple[Path, ...]:
    """Save deformation, contours, equilibrium path and convergence history."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    _draw_mesh(axis, result.nodes, result.elements, color="0.75", linewidth=0.6)
    _draw_mesh(axis, result.deformed_nodes, result.elements, color="#1464F4", linewidth=0.8)
    axis.set_aspect("equal")
    axis.set_title("TL Q4 deformed mesh (true scale, 1.0x)")
    axis.set_xlabel("X [mm]")
    axis.set_ylabel("Y [mm]")
    axis.grid(alpha=0.2)
    path = output_directory / "cantilever_deformed_mesh.png"
    figure.savefig(path, dpi=dpi)
    paths.append(path)
    plt.close(figure)

    displacement_magnitude = np.linalg.norm(result.nodal_displacements, axis=1)
    nodal_von_mises = extrapolate_gauss_values_to_nodes(
        result.elements, result.cauchy_von_mises, result.nodes.shape[0]
    )
    contour_specs = (
        (displacement_magnitude, "Total displacement on true deformation", "U [mm]", "cantilever_displacement_magnitude.png", displacement_limits),
        (nodal_von_mises, "Cauchy von Mises stress on true deformation", "von Mises [MPa]", "cantilever_cauchy_von_mises.png", von_mises_limits),
    )
    triangulation = _triangulation(result.deformed_nodes, result.elements)
    for values, title, label, filename, requested_limits in contour_specs:
        limits = _contour_limits(values, requested_limits)
        boundaries, colormap, norm = ansys_contour_style(limits)
        display_values = np.clip(values, boundaries[0], boundaries[-1])
        figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
        contour = axis.tricontourf(
            triangulation,
            display_values,
            levels=boundaries,
            cmap=colormap,
            norm=norm,
        )
        _draw_mesh(axis, result.deformed_nodes, result.elements, color="black", linewidth=0.25, alpha=0.45)
        figure.colorbar(contour, ax=axis, label=label, ticks=boundaries, boundaries=boundaries)
        axis.set_aspect("equal")
        scale_note = "ANSYS-matched scale" if requested_limits is not None else "Python auto scale"
        axis.set_title(f"{title} (display scale 1.0x; {scale_note})")
        axis.set_xlabel("x [mm]")
        axis.set_ylabel("y [mm]")
        path = output_directory / filename
        figure.savefig(path, dpi=dpi)
        paths.append(path)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    axis.plot(
        -result.loaded_node_displacement_history,
        -result.vertical_load * result.load_factors,
        "o-",
        color="#1464F4",
        markersize=3,
    )
    axis.set_xlabel("Downward loaded-node displacement [mm]")
    axis.set_ylabel("Downward load [N]")
    axis.set_title("Nonlinear equilibrium path")
    axis.grid(alpha=0.3)
    path = output_directory / "cantilever_load_displacement.png"
    figure.savefig(path, dpi=dpi)
    paths.append(path)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    for step in result.converged_steps:
        records = [
            item for item in result.iteration_history if item.attempt == step.attempt
        ]
        axis.semilogy(
            [item.iteration for item in records],
            [max(item.residual_norm, 1.0e-16) for item in records],
            marker=".", linewidth=0.8, alpha=0.75,
        )
    axis.axhline(1.0e-8, color="black", linestyle="--", linewidth=0.8, label="tolerance")
    axis.set_xlabel("Newton iteration")
    axis.set_ylabel("Normalised residual")
    axis.set_title("Full Newton convergence by converged load step")
    axis.grid(alpha=0.25, which="both")
    axis.legend()
    path = output_directory / "cantilever_newton_convergence.png"
    figure.savefig(path, dpi=dpi)
    paths.append(path)
    plt.close(figure)

    if show:
        print("Plots were saved; rerun without an Agg backend for interactive viewing.")
    return tuple(paths)


def write_history_csv(result: CantileverResult, output_directory: str | Path) -> tuple[Path, ...]:
    """Write converged load steps and every Newton iteration for auditability."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    load_path = output_directory / "python_load_history.csv"
    with load_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("load_factor", "loaded_uy_mm", "iterations", "residual_norm", "correction_norm", "minimum_J"))
        writer.writerow((0.0, 0.0, 0, 0.0, 0.0, 1.0))
        for step in result.converged_steps:
            factor = step.target_load_factor
            uy = step.monitor_displacement
            writer.writerow((factor, uy, step.iterations, step.final_residual_norm, step.final_correction_norm, step.minimum_deformation_jacobian))

    iteration_path = output_directory / "python_newton_history.csv"
    with iteration_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("attempt", "iteration", "target_load_factor", "residual_norm", "correction_norm"))
        for item in result.iteration_history:
            writer.writerow((item.attempt, item.iteration, item.target_load_factor, item.residual_norm, item.correction_norm))

    attempt_path = output_directory / "python_step_attempts.csv"
    with attempt_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("attempt", "start_load_factor", "target_load_factor", "increment", "converged", "iterations", "residual_norm", "correction_norm", "loaded_uy_mm", "minimum_J", "message"))
        for item in result.all_attempts:
            writer.writerow((item.attempt, item.start_load_factor, item.target_load_factor, item.increment, item.converged, item.iterations, item.final_residual_norm, item.final_correction_norm, item.monitor_displacement, item.minimum_deformation_jacobian, item.message))
    return load_path, iteration_path, attempt_path


def main() -> None:
    result = solve_cantilever_case()
    plot_directory = Path(__file__).resolve().parent / "cantilever_q4_plots"
    paths = plot_cantilever_results(result, plot_directory, show=False)
    history_paths = write_history_csv(result, plot_directory)
    loaded_displacement = result.nodal_displacements[result.loaded_node]
    print("Geometrically nonlinear TL Q4 cantilever")
    print(f"Nodes / elements: {result.nodes.shape[0]} / {result.elements.shape[0]}")
    print(f"Load: {result.vertical_load:.6f} N at node {result.loaded_node}")
    print(f"Loaded-node displacement: ux={loaded_displacement[0]:.8e} mm, uy={loaded_displacement[1]:.8e} mm")
    print(f"Converged load steps / attempts: {len(result.converged_steps)} / {len(result.all_attempts)}")
    print(f"Total reaction: {result.total_reaction_force} N")
    print(f"Force balance residual: {result.force_balance_residual} N")
    print(f"Moment balance residual: {result.moment_residual:.8e} N*mm")
    print(f"Minimum deformation J: {np.min(result.deformation_jacobians):.8e}")
    print(f"Maximum Cauchy von Mises: {np.max(result.cauchy_von_mises):.8e} MPa")
    for path in paths + history_paths:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
