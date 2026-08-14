from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cantilever_q4_example import ansys_contour_style, extrapolate_gauss_values_to_nodes
from cantilever_q4_example import plot_cantilever_results, write_history_csv
from compare_ansys_validation import (
    NATIVE_IMAGE_PAIRS,
    _sorted_reference_nodes,
    compare_ansys_results,
    create_native_image_comparisons,
    read_ansys_history,
    read_ansys_summary,
)


def test_synthetic_ansys_exports_pass(full_cantilever, tmp_path) -> None:
    result = full_cantilever
    nodal_von_mises = extrapolate_gauss_values_to_nodes(
        result.elements, result.cauchy_von_mises, result.nodes.shape[0]
    )
    nodal_path = tmp_path / "ansys_nodal_results.csv"
    with nodal_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("node_id", "x0_mm", "y0_mm", "ux_mm", "uy_mm", "sx_mpa", "sy_mpa", "txy_mpa"))
        for index, (coordinate, displacement, stress) in enumerate(zip(result.nodes, result.nodal_displacements, nodal_von_mises), 1):
            writer.writerow((index, coordinate[0], coordinate[1], displacement[0], displacement[1], stress, 0.0, 0.0))
    summary_path = tmp_path / "ansys_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("loaded_ux_mm", "loaded_uy_mm", "total_reaction_fx_n", "total_reaction_fy_n", "reaction_moment_n_mm"))
        writer.writerow((result.nodal_displacements[result.loaded_node, 0], result.nodal_displacements[result.loaded_node, 1], result.total_reaction_force[0], result.total_reaction_force[1], result.reaction_moment))
    history_path = tmp_path / "ansys_load_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("load_factor", "loaded_ux_mm", "loaded_uy_mm"))
        for factor, uy in zip(result.load_factors, result.loaded_node_displacement_history):
            writer.writerow((factor, 0.0, uy))
    report = compare_ansys_results(nodal_path, summary_path, history_path, tmp_path / "comparison", show=False)
    assert report.overall_passed
    assert report.matched_nodes == result.nodes.shape[0]
    assert report.report_path.is_file()
    assert {path.name for path in report.plot_paths} == {
        "load_displacement_comparison.png",
        "field_comparison.png",
        "deformed_mesh_overlay.png",
        "centerline_uy_comparison.png",
        "edge_von_mises_comparison.png",
    }
    assert report.native_comparison_paths == ()
    assert set(report.missing_ansys_images) == {
        pair[1] for pair in NATIVE_IMAGE_PAIRS
    }


def test_missing_ansys_file_has_transfer_guidance(tmp_path) -> None:
    try:
        compare_ansys_results(tmp_path / "missing.csv", tmp_path / "summary.csv", tmp_path / "history.csv", tmp_path / "out")
    except FileNotFoundError as error:
        assert "copy the CSV files back" in str(error)
    else:
        raise AssertionError("missing ANSYS export was accepted")


def test_plot_and_history_outputs(full_cantilever, tmp_path) -> None:
    plots = plot_cantilever_results(full_cantilever, tmp_path, show=False, dpi=80)
    histories = write_history_csv(full_cantilever, tmp_path)
    assert len(plots) == 5
    assert all(path.is_file() and path.stat().st_size > 0 for path in plots + histories)


def test_ansys_contour_style_has_nine_clipped_bands() -> None:
    boundaries, colormap, norm = ansys_contour_style((2.5, 20.5))
    assert colormap.N == 9
    assert boundaries.size == 10
    assert boundaries[0] == 2.5
    assert boundaries[-1] == 20.5
    assert norm(21.0) == 8
    assert np.allclose(colormap(8), (1.0, 0.0, 0.0, 1.0))


def test_plot_accepts_explicit_ansys_limits(full_cantilever, tmp_path) -> None:
    plots = plot_cantilever_results(
        full_cantilever,
        tmp_path,
        show=False,
        dpi=80,
        displacement_limits=(0.0, 25.0),
        von_mises_limits=(300.0, 14500.0),
    )
    assert all(path.is_file() and path.stat().st_size > 0 for path in plots)


def test_mapdl_2022_truncated_duplicate_headers_are_read_positionally(tmp_path) -> None:
    history = tmp_path / "history.csv"
    history.write_text(
        "load_fac,loaded_u,loaded_u\n0.5,-1.0,-2.0\n1.0,-3.0,-4.0\n",
        encoding="utf-8",
    )
    summary = tmp_path / "summary.csv"
    summary.write_text(
        "loaded_u,loaded_u,total_re,total_re,reaction\n-3,-4,0,10000,970000\n",
        encoding="utf-8",
    )
    history_data = read_ansys_history(history)
    summary_data = read_ansys_summary(summary)
    assert np.allclose(history_data["loaded_ux_mm"], [-1.0, -3.0])
    assert np.allclose(history_data["loaded_uy_mm"], [-2.0, -4.0])
    assert summary_data["total_reaction_fy_n"] == 10000.0


def test_reference_line_selection_is_sorted_by_reference_x(full_cantilever) -> None:
    result = full_cantilever
    center = _sorted_reference_nodes(result.nodes, 1, result.height / 2.0)
    bottom = _sorted_reference_nodes(result.nodes, 1, 0.0)
    top = _sorted_reference_nodes(result.nodes, 1, result.height)
    expected_count = result.n_elements_x + 1
    assert center.size == bottom.size == top.size == expected_count
    assert np.allclose(result.nodes[center, 1], result.height / 2.0)
    assert np.allclose(result.nodes[bottom, 1], 0.0)
    assert np.allclose(result.nodes[top, 1], result.height)
    assert np.all(np.diff(result.nodes[center, 0]) > 0.0)
    assert np.all(np.diff(result.nodes[bottom, 0]) > 0.0)
    assert np.all(np.diff(result.nodes[top, 0]) > 0.0)


def _write_test_image(path: Path, color: tuple[float, float, float]) -> None:
    image = np.ones((24, 36, 3), dtype=float)
    image[:, :] = color
    plt.imsave(path, image)


def test_native_comparisons_have_fixed_names_and_report_one_missing(tmp_path) -> None:
    python_directory = tmp_path / "python"
    ansys_directory = tmp_path / "ansys"
    output_directory = tmp_path / "output"
    python_directory.mkdir()
    ansys_directory.mkdir()
    for index, (python_name, ansys_name, _, _) in enumerate(NATIVE_IMAGE_PAIRS):
        _write_test_image(python_directory / python_name, (0.1, 0.3, 0.8))
        if index != 1:
            _write_test_image(ansys_directory / ansys_name, (0.8, 0.3, 0.1))

    paths, missing = create_native_image_comparisons(
        python_directory,
        ansys_directory,
        output_directory,
        show=False,
    )
    assert {path.name for path in paths} == {
        "deformed_mesh_native_comparison.png",
        "von_mises_native_comparison.png",
    }
    assert missing == ("ansys_displacement_magnitude.png",)
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
