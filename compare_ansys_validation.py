"""Compare the Python TL solution with Mechanical APDL CSV exports."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from cantilever_case import CantileverResult, solve_cantilever_case
from cantilever_q4_example import (
    extrapolate_gauss_values_to_nodes,
    plot_cantilever_results,
)
from q4_element import plane_stress_von_mises


COORDINATE_TOLERANCE = 1.0e-7
NATIVE_IMAGE_PAIRS = (
    (
        "cantilever_deformed_mesh.png",
        "ansys_deformed_mesh.png",
        "deformed_mesh_native_comparison.png",
        "Deformed mesh (true scale, 1.0x)",
    ),
    (
        "cantilever_displacement_magnitude.png",
        "ansys_displacement_magnitude.png",
        "displacement_native_comparison.png",
        "Displacement magnitude (true scale, 1.0x)",
    ),
    (
        "cantilever_cauchy_von_mises.png",
        "ansys_cauchy_von_mises.png",
        "von_mises_native_comparison.png",
        "Cauchy von Mises stress (true scale, 1.0x)",
    ),
)


@dataclass(frozen=True)
class ValidationMetric:
    name: str
    python_value: float | None
    ansys_value: float | None
    error: float
    threshold: float
    passed: bool
    available: bool = True


@dataclass(frozen=True)
class ValidationReport:
    metrics: tuple[ValidationMetric, ...]
    overall_passed: bool
    report_path: Path
    plot_paths: tuple[Path, ...]
    native_comparison_paths: tuple[Path, ...]
    missing_ansys_images: tuple[str, ...]
    matched_nodes: int
    complete: bool


def _read_numeric_csv(path: str | Path, required_columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Required ANSYS export is missing: {path}. "
            "Run ansys_validation/cantilever_q4_nonlinear_ansys.inp on the ANSYS computer and copy the CSV files back."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        rows = list(reader)
        if not rows:
            raise ValueError(f"CSV has no header: {path}")
    header = [item.strip() for item in rows[0]]
    data_rows = [row for row in rows[1:] if row]
    if not data_rows:
        raise ValueError(f"CSV contains no data rows: {path}")
    if len(header) != len(required_columns):
        raise ValueError(
            f"CSV {path} has {len(header)} columns; expected {len(required_columns)}"
        )
    try:
        numeric = np.asarray(
            [[float(value) for value in row] for row in data_rows], dtype=float
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"CSV contains a non-numeric required value: {path}") from error
    if numeric.ndim != 2 or numeric.shape[1] != len(required_columns):
        raise ValueError(f"CSV rows have inconsistent column counts: {path}")

    if len(set(header)) == len(header) and set(required_columns).issubset(header):
        data = {
            column: numeric[:, header.index(column)] for column in required_columns
        }
    else:
        # Mechanical APDL 2022 formats bare A fields to eight characters,
        # producing duplicate labels such as loaded_u and total_re.  Accept
        # that known truncation only when every column remains a prefix of the
        # expected positional schema.
        for observed, expected in zip(header, required_columns):
            if not observed or not expected.startswith(observed):
                raise ValueError(
                    f"CSV {path} has an unrecognised positional header: {header}"
                )
        data = {
            column: numeric[:, index]
            for index, column in enumerate(required_columns)
        }
    if not all(np.all(np.isfinite(values)) for values in data.values()):
        raise ValueError(f"CSV contains non-finite values: {path}")
    return data


def read_ansys_nodal_results(path: str | Path) -> dict[str, np.ndarray]:
    return _read_numeric_csv(
        path,
        ("node_id", "x0_mm", "y0_mm", "ux_mm", "uy_mm", "sx_mpa", "sy_mpa", "txy_mpa"),
    )


def read_ansys_history(path: str | Path) -> dict[str, np.ndarray]:
    data = _read_numeric_csv(path, ("load_factor", "loaded_ux_mm", "loaded_uy_mm"))
    order = np.argsort(data["load_factor"])
    for key in data:
        data[key] = data[key][order]
    if np.any(np.diff(data["load_factor"]) <= 0.0):
        raise ValueError("ANSYS history load factors must be strictly increasing")
    return data


def read_ansys_summary(path: str | Path) -> dict[str, float]:
    columns = (
        "loaded_ux_mm", "loaded_uy_mm", "total_reaction_fx_n",
        "total_reaction_fy_n", "reaction_moment_n_mm",
    )
    data = _read_numeric_csv(path, columns)
    if data[columns[0]].size != 1:
        raise ValueError("ANSYS summary must contain exactly one data row")
    return {column: float(data[column][0]) for column in columns}


def match_nodes_by_reference_coordinate(
    python_coordinates: np.ndarray,
    ansys_coordinates: np.ndarray,
    tolerance: float = COORDINATE_TOLERANCE,
) -> np.ndarray:
    """Return ANSYS indices aligned to Python reference-node order."""

    if python_coordinates.shape != ansys_coordinates.shape:
        raise ValueError("Python and ANSYS coordinate arrays have different shapes")
    indices = np.empty(python_coordinates.shape[0], dtype=int)
    used: set[int] = set()
    for index, coordinate in enumerate(python_coordinates):
        distances = np.linalg.norm(ansys_coordinates - coordinate, axis=1)
        candidates = np.flatnonzero(distances <= tolerance)
        candidates = np.asarray([item for item in candidates if int(item) not in used])
        if candidates.size != 1:
            raise ValueError(
                f"expected one ANSYS match for Python node {index}, found {candidates.size}"
            )
        indices[index] = int(candidates[0])
        used.add(int(candidates[0]))
    return indices


def relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(reference), 1.0e-14)


def normalized_rmse(actual: np.ndarray, reference: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    reference = np.asarray(reference, dtype=float)
    return float(
        np.sqrt(np.mean((actual - reference) ** 2))
        / max(np.sqrt(np.mean(reference**2)), 1.0e-14)
    )


def _make_metric(
    name: str,
    python_value: float | None,
    ansys_value: float | None,
    error: float,
    threshold: float,
) -> ValidationMetric:
    return ValidationMetric(name, python_value, ansys_value, error, threshold, error <= threshold)


def _mesh_segments(
    coordinates: np.ndarray, elements: np.ndarray
) -> list[np.ndarray]:
    """Return one closed polyline for every Q4 element."""

    return [
        coordinates[np.r_[connectivity, connectivity[0]]]
        for connectivity in elements
    ]


def _sorted_reference_nodes(
    nodes: np.ndarray,
    coordinate_axis: int,
    coordinate_value: float,
    tolerance: float = COORDINATE_TOLERANCE,
) -> np.ndarray:
    """Select a reference-coordinate line and sort its nodes by reference X."""

    selected = np.flatnonzero(
        np.isclose(
            nodes[:, coordinate_axis],
            coordinate_value,
            rtol=0.0,
            atol=tolerance,
        )
    )
    return selected[np.argsort(nodes[selected, 0])]


def _save_plots(
    result: CantileverResult,
    ansys_displacements: np.ndarray,
    python_von_mises: np.ndarray,
    ansys_von_mises: np.ndarray,
    ansys_history: dict[str, np.ndarray],
    stress_available: bool,
    output_directory: Path,
    show: bool,
) -> tuple[Path, ...]:
    output_directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    figure, axis = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    axis.plot(-result.loaded_node_displacement_history, -result.vertical_load * result.load_factors, "o-", label="Python TL Q4")
    axis.plot(-ansys_history["loaded_uy_mm"], -result.vertical_load * ansys_history["load_factor"], "s--", label="ANSYS")
    axis.set_xlabel("Downward loaded-node displacement [mm]")
    axis.set_ylabel("Downward load [N]")
    axis.set_title("Nonlinear load-displacement validation")
    axis.grid(alpha=0.3)
    axis.legend()
    path = output_directory / "load_displacement_comparison.png"
    figure.savefig(path, dpi=250)
    paths.append(path)
    plt.close(figure)

    coordinate = result.nodes[:, 0]
    figure, axes = plt.subplots(2, 1, figsize=(9.0, 7.0), sharex=True, constrained_layout=True)
    axes[0].scatter(coordinate, result.nodal_displacements[:, 1], s=12, label="Python")
    axes[0].scatter(coordinate, ansys_displacements[:, 1], s=12, marker="x", label="ANSYS")
    axes[0].set_ylabel("uy [mm]")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    if stress_available:
        axes[1].scatter(coordinate, python_von_mises, s=12, label="Python")
        axes[1].scatter(coordinate, ansys_von_mises, s=12, marker="x", label="ANSYS")
        axes[1].set_ylabel("Cauchy von Mises [MPa]")
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(
            0.5, 0.5,
            "ANSYS nodal stress export unavailable\n(displacement validation remains valid)",
            ha="center", va="center", transform=axes[1].transAxes,
        )
        axes[1].set_yticks([])
    axes[1].set_xlabel("Reference X [mm]")
    path = output_directory / "field_comparison.png"
    figure.savefig(path, dpi=250)
    paths.append(path)
    plt.close(figure)

    python_deformed = result.nodes + result.nodal_displacements
    ansys_deformed = result.nodes + ansys_displacements
    figure, axis = plt.subplots(figsize=(11.0, 5.2), constrained_layout=True)
    axis.add_collection(LineCollection(
        _mesh_segments(python_deformed, result.elements),
        colors="tab:blue",
        linewidths=1.0,
    ))
    axis.add_collection(LineCollection(
        _mesh_segments(ansys_deformed, result.elements),
        colors="tab:orange",
        linewidths=1.0,
        linestyles="dashed",
    ))
    axis.legend(handles=[
        Line2D([0], [0], color="tab:blue", label="Python TL Q4"),
        Line2D([0], [0], color="tab:orange", linestyle="--", label="ANSYS"),
    ])
    axis.set_title("Final deformed mesh overlay (true scale, 1.0x)")
    axis.set_xlabel("x [mm]")
    axis.set_ylabel("y [mm]")
    axis.set_aspect("equal", adjustable="box")
    axis.autoscale()
    axis.margins(0.04)
    axis.grid(alpha=0.2)
    path = output_directory / "deformed_mesh_overlay.png"
    figure.savefig(path, dpi=300, bbox_inches="tight")
    paths.append(path)
    plt.close(figure)

    center_indices = _sorted_reference_nodes(
        result.nodes, 1, result.height / 2.0
    )
    figure, axis = plt.subplots(figsize=(8.0, 5.0), constrained_layout=True)
    axis.plot(
        result.nodes[center_indices, 0],
        result.nodal_displacements[center_indices, 1],
        "o-",
        label="Python TL Q4",
    )
    axis.plot(
        result.nodes[center_indices, 0],
        ansys_displacements[center_indices, 1],
        "s--",
        label="ANSYS",
    )
    axis.set_title("Final centerline vertical displacement")
    axis.set_xlabel("Reference X [mm]")
    axis.set_ylabel("uy [mm]")
    axis.grid(alpha=0.3)
    axis.legend()
    path = output_directory / "centerline_uy_comparison.png"
    figure.savefig(path, dpi=300, bbox_inches="tight")
    paths.append(path)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    for edge_y, edge_name, color in (
        (0.0, "bottom", "tab:blue"),
        (result.height, "top", "tab:red"),
    ):
        edge_indices = _sorted_reference_nodes(result.nodes, 1, edge_y)
        reference_x = result.nodes[edge_indices, 0]
        axis.plot(
            reference_x,
            python_von_mises[edge_indices],
            color=color,
            marker="o",
            label=f"Python {edge_name}",
        )
        axis.plot(
            reference_x,
            ansys_von_mises[edge_indices],
            color=color,
            marker="s",
            linestyle="--",
            label=f"ANSYS {edge_name}",
        )
    axis.set_title("Final nodal-averaged Cauchy von Mises stress on reference edges")
    axis.set_xlabel("Reference X [mm]")
    axis.set_ylabel("Cauchy von Mises stress [MPa]")
    axis.grid(alpha=0.3)
    axis.legend(ncol=2)
    path = output_directory / "edge_von_mises_comparison.png"
    figure.savefig(path, dpi=300, bbox_inches="tight")
    paths.append(path)
    plt.close(figure)

    if show:
        plt.show()
    return tuple(paths)


def create_native_image_comparisons(
    python_image_directory: str | Path,
    ansys_image_directory: str | Path,
    output_directory: str | Path,
    show: bool = False,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Place current Python result images beside native ANSYS images."""

    python_image_directory = Path(python_image_directory)
    ansys_image_directory = Path(ansys_image_directory)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    comparison_paths: list[Path] = []
    missing_ansys_images: list[str] = []
    figures: list[plt.Figure] = []

    for python_name, ansys_name, comparison_name, title in NATIVE_IMAGE_PAIRS:
        python_path = python_image_directory / python_name
        ansys_path = ansys_image_directory / ansys_name
        if not ansys_path.is_file():
            missing_ansys_images.append(ansys_name)
            continue
        if not python_path.is_file():
            raise FileNotFoundError(
                f"Required Python result image was not found: {python_path}"
            )
        try:
            python_image = plt.imread(python_path)
            ansys_image = plt.imread(ansys_path)
        except (OSError, SyntaxError, ValueError) as error:
            raise ValueError(
                f"A native comparison image is unreadable: {python_path} or {ansys_path}"
            ) from error
        if python_image.size == 0 or ansys_image.size == 0:
            raise ValueError(
                f"A native comparison image is empty: {python_path} or {ansys_path}"
            )

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(16.0, 6.5),
            constrained_layout=True,
            facecolor="white",
        )
        figures.append(figure)
        axes[0].imshow(python_image)
        axes[0].set_title(f"Python TL Q4 — {title}")
        axes[1].imshow(ansys_image)
        axes[1].set_title(f"ANSYS 2022 — {title}")
        for axis in axes:
            axis.set_axis_off()
        comparison_path = output_directory / comparison_name
        figure.savefig(
            comparison_path,
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
        comparison_paths.append(comparison_path)

    if show and figures:
        plt.show()
    for figure in figures:
        plt.close(figure)
    return tuple(comparison_paths), tuple(missing_ansys_images)


def compare_ansys_results(
    nodal_csv: str | Path,
    summary_csv: str | Path,
    history_csv: str | Path,
    output_directory: str | Path,
    show: bool = False,
    python_image_directory: str | Path | None = None,
    ansys_image_directory: str | Path | None = None,
) -> ValidationReport:
    """Run Python and validate it against copied-back ANSYS exports."""

    nodal = read_ansys_nodal_results(nodal_csv)
    summary = read_ansys_summary(summary_csv)
    ansys_history = read_ansys_history(history_csv)
    result = solve_cantilever_case()
    ansys_reference_coordinates = np.column_stack((nodal["x0_mm"], nodal["y0_mm"]))
    indices = match_nodes_by_reference_coordinate(result.nodes, ansys_reference_coordinates)
    ansys_displacements = np.column_stack((nodal["ux_mm"][indices], nodal["uy_mm"][indices]))
    ansys_stresses = np.column_stack((nodal["sx_mpa"][indices], nodal["sy_mpa"][indices], nodal["txy_mpa"][indices]))
    ansys_von_mises = plane_stress_von_mises(ansys_stresses)
    ansys_displacement_magnitude = np.linalg.norm(ansys_displacements, axis=1)
    displacement_color_limits = (
        float(np.min(ansys_displacement_magnitude)),
        float(np.max(ansys_displacement_magnitude)),
    )
    von_mises_color_limits = (
        float(np.min(ansys_von_mises)),
        float(np.max(ansys_von_mises)),
    )
    stress_available = bool(np.max(np.abs(ansys_stresses)) > 1.0e-12)
    python_von_mises = extrapolate_gauss_values_to_nodes(
        result.elements, result.cauchy_von_mises, result.nodes.shape[0]
    )

    element_width = result.length / result.n_elements_x
    interior = (result.nodes[:, 0] >= element_width) & (result.nodes[:, 0] <= result.length - element_width)
    common_load_factors = np.linspace(
        max(result.load_factors[0], ansys_history["load_factor"][0]),
        min(result.load_factors[-1], ansys_history["load_factor"][-1]),
        101,
    )
    if common_load_factors[-1] < 1.0 - 1.0e-8:
        raise ValueError("ANSYS history does not reach load factor 1.0")
    python_curve = np.interp(common_load_factors, result.load_factors, result.loaded_node_displacement_history)
    ansys_curve = np.interp(common_load_factors, ansys_history["load_factor"], ansys_history["loaded_uy_mm"])

    stress_metric = (
        _make_metric(
            "Interior Cauchy von Mises normalized RMSE",
            None,
            None,
            normalized_rmse(ansys_von_mises[interior], python_von_mises[interior]),
            0.10,
        )
        if stress_available
        else ValidationMetric(
            "Interior Cauchy von Mises normalized RMSE",
            None,
            None,
            float("nan"),
            0.10,
            False,
            False,
        )
    )
    metrics = (
        _make_metric("Final loaded-node uy", float(result.nodal_displacements[result.loaded_node, 1]), summary["loaded_uy_mm"], relative_error(summary["loaded_uy_mm"], float(result.nodal_displacements[result.loaded_node, 1])), 0.05),
        _make_metric("Total reaction FY", float(result.total_reaction_force[1]), summary["total_reaction_fy_n"], relative_error(summary["total_reaction_fy_n"], float(result.total_reaction_force[1])), 0.005),
        _make_metric("Reaction moment", result.reaction_moment, summary["reaction_moment_n_mm"], relative_error(summary["reaction_moment_n_mm"], result.reaction_moment), 0.005),
        _make_metric("Full-field displacement normalized RMSE", None, None, normalized_rmse(ansys_displacements, result.nodal_displacements), 0.05),
        stress_metric,
        _make_metric("Load-displacement curve normalized RMSE", None, None, normalized_rmse(ansys_curve, python_curve), 0.05),
    )
    output_directory = Path(output_directory)
    plot_paths = _save_plots(result, ansys_displacements, python_von_mises, ansys_von_mises, ansys_history, stress_available, output_directory, show)
    project_directory = Path(__file__).resolve().parent
    if python_image_directory is None:
        python_image_directory = project_directory / "cantilever_q4_plots"
    if ansys_image_directory is None:
        ansys_image_directory = Path(nodal_csv).resolve().parent
    plot_cantilever_results(
        result,
        python_image_directory,
        show=False,
        displacement_limits=displacement_color_limits,
        von_mises_limits=von_mises_color_limits,
    )
    native_comparison_paths, missing_ansys_images = create_native_image_comparisons(
        python_image_directory,
        ansys_image_directory,
        output_directory,
        show=show,
    )
    complete = all(metric.available for metric in metrics)
    overall_passed = complete and all(metric.passed for metric in metrics)
    report_path = output_directory / "validation_report.md"
    lines = [
        "# Python TL Q4 / ANSYS geometrically nonlinear validation",
        "",
        f"**Overall: {'PASS' if overall_passed else ('INCOMPLETE' if not complete else 'FAIL')}**",
        "",
        "| Metric | Python | ANSYS | Error | Limit | Status |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for metric in metrics:
        python_value = "-" if metric.python_value is None else f"{metric.python_value:.8e}"
        ansys_value = "-" if metric.ansys_value is None else f"{metric.ansys_value:.8e}"
        error = "-" if not metric.available else f"{metric.error:.4%}"
        status = "UNAVAILABLE" if not metric.available else ("PASS" if metric.passed else "FAIL")
        lines.append(f"| {metric.name} | {python_value} | {ansys_value} | {error} | {metric.threshold:.2%} | {status} |")
    lines.extend([
        "",
        "## ANSYS-matched contour scales",
        "",
        "Python contours use the classic APDL nine-band rainbow palette and the ANSYS nodal-data limits below. Values outside the limits are clipped only for display.",
        "",
        f"- Displacement magnitude: `{displacement_color_limits[0]:.8g}` to `{displacement_color_limits[1]:.8g}` mm",
        f"- Cauchy von Mises stress: `{von_mises_color_limits[0]:.8g}` to `{von_mises_color_limits[1]:.8g}` MPa",
    ])
    if not complete:
        lines.extend([
            "",
            "> ANSYS displacement, reaction and load-history data are valid. The nodal stress CSV contains only invalid placeholder values because MAPDL rejected the stress *GET commands; rerun the corrected APDL postprocessing to complete the stress metric.",
        ])
    lines.extend(["", "## Generated comparisons", ""])
    lines.extend(f"- `{path.name}`" for path in plot_paths)
    lines.extend(["", "## Native Python / ANSYS comparisons", ""])
    if native_comparison_paths:
        lines.extend(f"- `{path.name}`" for path in native_comparison_paths)
    else:
        lines.append("- No native image comparisons were generated.")
    if missing_ansys_images:
        lines.extend(["", "### Missing ANSYS native images", ""])
        lines.extend(f"- `{name}`" for name in missing_ansys_images)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ValidationReport(
        metrics,
        overall_passed,
        report_path,
        plot_paths,
        native_comparison_paths,
        missing_ansys_images,
        result.nodes.shape[0],
        complete,
    )


def main() -> None:
    base = Path(__file__).resolve().parent / "ansys_validation"
    try:
        report = compare_ansys_results(
            base / "ansys_nodal_results.csv",
            base / "ansys_summary.csv",
            base / "ansys_load_history.csv",
            base / "comparison_output",
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ANSYS comparison cannot start: {error}") from None
    print(f"Matched nodes: {report.matched_nodes}")
    for metric in report.metrics:
        status = "UNAVAILABLE" if not metric.available else ("PASS" if metric.passed else "FAIL")
        error = "-" if not metric.available else f"{metric.error:.4%}"
        print(f"{status}: {metric.name} (error={error})")
    print(f"Overall: {'PASS' if report.overall_passed else ('INCOMPLETE' if not report.complete else 'FAIL')}")
    print(f"Generated comparison plots: {len(report.plot_paths) + len(report.native_comparison_paths)}")
    if report.missing_ansys_images:
        print("Missing ANSYS native images: " + ", ".join(report.missing_ansys_images))
    print(f"Report: {report.report_path}")


if __name__ == "__main__":
    main()
