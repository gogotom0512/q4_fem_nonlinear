# ANSYS 2022 跨电脑验证

此目录中的 APDL 模型与 Python 默认算例使用同一套 N-mm-MPa 单位、20×4 `PLANE182` 网格、平面应力厚度、左端固支和右端中点 −10000 N 固定方向载荷。脚本启用 `NLGEOM,ON`、`NROPT,FULL` 和自动子步。

## 在安装 ANSYS 的电脑上

1. 将整个 `ansys_validation` 目录复制到纯英文、无空格的工作路径。
2. 在 Mechanical APDL Product Launcher 中将该路径设为 Working Directory。
3. 把 `cantilever_q4_nonlinear_ansys.inp` 设为 Input File 并运行。
4. 确认求解正常结束，并生成：
   - `ansys_nodal_results.csv`
   - `ansys_summary.csv`
   - `ansys_load_history.csv`
   - 三张 `ansys_*.png` 原生结果图
5. 将这些文件复制回本目录。不要手工修改 CSV 表头或单位。

如果使用过早期版本输入文件，`*.err` 中可能出现 `Requested data is not stored`，且应力 CSV 全部接近零。这表示 `NAR` 节点平均应力不可用，并不表示结构应力为零。当前输入文件已将应力读取改为 `AUTO`（优先节点平均结果，否则回退到单元节点结果），并使用定宽字符格式避免 ANSYS 2022 将 CSV 表头截成重复的八字符名称。遇到该情况时，请用当前 `.inp` 完整重跑一次并重新复制三个 CSV。

## 回到 Python 电脑

在 `q4_fem_nonlinear` 目录运行：

```powershell
$env:MPLBACKEND = "Agg"
python compare_ansys_validation.py
```

比较脚本按初始坐标匹配节点，并在共同载荷因子上插值两条自动步进曲线。ANSYS 文件缺失或格式错误时会明确退出，不会生成假验证结果。结果写入 `comparison_output/validation_report.md`。

## 注意

- `PLANE182 + MP` 大变形线弹性作为独立软件基准；它与 Python 的 St. Venant-Kirchhoff 势函数使用相同小应变参数，但有限应变材料更新并非逐项相同，因此按既定工程容差比较整体响应。ANSYS 的 `S` 输出是当前构型 Cauchy 应力，与 Python 转换后的 Cauchy 应力对比。
- 固支端与集中载荷附近的应力具有离散化敏感性，因此应力场指标只使用内部节点。
- 若本机 ANSYS 版本不接受严格的 `CNVTOL`，可放宽到 `1.0E-6`，但不要关闭 `NLGEOM` 或改用修改 Newton 法。
