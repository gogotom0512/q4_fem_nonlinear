# Python TL Q4 / ANSYS geometrically nonlinear validation

**Overall: PASS**

| Metric | Python | ANSYS | Error | Limit | Status |
|---|---:|---:|---:|---:|:---:|
| Final loaded-node uy | -2.25679369e+01 | -2.25918164e+01 | 0.1058% | 5.00% | PASS |
| Total reaction FY | 1.00000000e+04 | 1.00000000e+04 | 0.0000% | 0.50% | PASS |
| Reaction moment | 9.69248788e+05 | 9.70527304e+05 | 0.1319% | 0.50% | PASS |
| Full-field displacement normalized RMSE | - | - | 0.8995% | 5.00% | PASS |
| Interior Cauchy von Mises normalized RMSE | - | - | 6.6321% | 10.00% | PASS |
| Load-displacement curve normalized RMSE | - | - | 0.0746% | 5.00% | PASS |

## ANSYS-matched contour scales

Python contours use the classic APDL nine-band rainbow palette and the ANSYS nodal-data limits below. Values outside the limits are clipped only for display.

- Displacement magnitude: `0` to `23.088618` mm
- Cauchy von Mises stress: `409.75641` to `14341.872` MPa

## Generated comparisons

- `load_displacement_comparison.png`
- `field_comparison.png`
- `deformed_mesh_overlay.png`
- `centerline_uy_comparison.png`
- `edge_von_mises_comparison.png`

## Native Python / ANSYS comparisons

- `deformed_mesh_native_comparison.png`
- `displacement_native_comparison.png`
- `von_mises_native_comparison.png`
