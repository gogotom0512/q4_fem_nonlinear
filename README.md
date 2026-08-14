# Q4 几何非线性有限元分析与 ANSYS 验证

本工程使用 Python 实现二维四节点等参单元的几何非线性静力分析。求解采用 Total Lagrangian（TL）列式、Green-Lagrange 应变、Saint Venant-Kirchhoff 线弹性材料和完全 Newton-Raphson 迭代。默认算例为 100×20×1 mm 悬臂梁，20×4 Q4 网格，`E=210000 MPa`、`nu=0.3`、左端固支，右端中点承受全局 −Y 方向 10000 N 固定死载荷。

## 理论与实现

所有导数和积分均在初始构型中计算：

```text
F = I + Grad(u)
E = 1/2 (F^T F - I)
S = D E
f_int = integral(B_TL^T S dV0)
K_T = K_mat + K_geo
K_mat = integral(B_TL^T D B_TL dV0)
K_geo = integral(G^T S_hat G dV0)
```

用于与 ANSYS 后处理结果比较的当前构型应力为 `sigma = (1/J) F S F^T`。每次 Newton 迭代都重新组装内部力和完整一致切线，不复用初始刚度。

外层采用自动载荷步：初始增量 0.05，快速收敛时乘 1.5，最大 0.10；失败时回滚到最后收敛状态并将增量减半，最小允许值为 0.0001。每一步同时满足归一化力残量和位移修正容差才算收敛。

## 文件

- `q4_element.py`：TL Q4 运动学、内部力、材料/几何刚度和应力转换。
- `solver.py`：网格、整体组装、完全 Newton 和自动载荷步进。
- `cantilever_case.py`：可复用的 `solve_cantilever_case(...)` 算例接口及结果对象。
- `cantilever_q4_example.py`：默认算例、五张结果图及载荷步、Newton 迭代、成功/失败尝试三份历史 CSV。
- `compare_ansys_validation.py`：读取另一台电脑导出的 ANSYS CSV，匹配节点、插值载荷路径并生成验收报告。
- `ansys_validation/`：Mechanical APDL 2022 输入文件、CSV 模板和跨电脑操作说明。
- `tests/`：单元、求解器、自动切步和验证流程测试。

## 运行

```powershell
python -m pip install -r requirements.txt
$env:MPLBACKEND = "Agg"
python cantilever_q4_example.py
python -m pytest -q
```

默认程序会在 `cantilever_q4_plots/` 保存真实变形比例的网格、位移、Cauchy von Mises、载荷-位移和 Newton 收敛图，同时写出 Python 载荷步、迭代及自动切步尝试历史。

当前参考运行结果：端点位移约 `ux=-3.0751 mm`、`uy=-22.5679 mm`，最小 `det(F)` 约 0.94275。应力数值只用于离散模型交叉验证；Saint Venant-Kirchhoff 模型在大应变下并不适合作为真实钢材强度评估。

## ANSYS 验证

当前电脑无需安装 ANSYS。按照 `ansys_validation/README.md` 将 APDL 文件复制到安装 Mechanical APDL 的电脑运行，再把三个 CSV 和三张 PNG 复制回来，最后执行：

```powershell
python compare_ansys_validation.py
```

验收包括端点位移、反力、反力矩、全场位移、内部 Cauchy von Mises 应力和载荷-位移曲线。ANSYS 的 `PLANE182 + MP` 大变形线弹性是独立软件基准，其有限应变材料更新并非 Python St. Venant-Kirchhoff 势函数的逐项复刻；因此以整体响应和内部场误差阈值进行交叉验证，而不期待机器精度一致。缺少真实 ANSYS 输出时脚本会明确退出，不会把模板或 Python 数据当作验证结果。

验证完成后，`ansys_validation/comparison_output/` 包含 8 张直观对比图：载荷-位移路径、综合位移/应力散点、真实比例变形网格叠加、中心线竖向位移、上下边缘 Cauchy von Mises，以及变形网格、位移云图和应力云图三组 Python/ANSYS 原生结果并排图。中心线和边缘节点按初始构型筛选，所有大变形几何均以最终构型真实比例 `1.0x` 显示。Python 位移和 Cauchy von Mises 云图采用与经典 APDL 相同的 9 级离散蓝–青–绿–黄–橙–红色带；比较脚本会从 ANSYS 节点 CSV 读取上下限，使并排图中同一种颜色对应同一数值区间，超出 ANSYS 上限的 Python 局部值只在显示时归入最高红色区间。

## 当前 ANSYS 2022 R1 验证状态

已回传的 105 节点、12 个自动子步结果完成全部六项验证，总体结论为 `PASS`。端点位移、总反力、反力矩、全场位移、内部 Cauchy von Mises 应力和载荷-位移曲线误差分别为 0.1058%、0.0000%、0.1319%、0.8995%、6.6321% 和 0.0746%，均低于各自验收阈值。当前报告位于 `ansys_validation/comparison_output/validation_report.md`。
