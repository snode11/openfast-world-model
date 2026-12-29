# 一阶摆振频率偏差的核验材料

本目录保存[一阶摆振频率偏差](../../可微世界模型_物理主干改造方案.md#一阶摆振频率偏差)一节的脚本、结果和输入。工况为 18 m/s、种子 5018、给定 12.1 rpm、桨距 12.86°。材料用于诊断，不是独立验收。

| 文件 | 内容 |
|---|---|
| [report.md](report.md)、[results.json](results.json) | 频差分解、双向单项试验、参照检验和预测，由 `run.py` 生成 |
| [criteria.md](criteria.md) | 计算前固定的判据，保留原文。文中“JS B 组”指近零空气密度的健康算例，“JS 方法”指 `fit.py` |
| [spectrum.py](spectrum.py)、[beam.py](beam.py)、[periodic.py](periodic.py)、[reduced.py](reduced.py)、[budget.py](budget.py) | 线性谱、几何精确梁、周期解、五模态方程和逐项归因 |
| [fit.py](fit.py)、[signals.py](signals.py) | 频率识别、合成信号核对和时间离散估算 |
| [half_difference.py](half_difference.py)、[half_difference.json](half_difference.json) | 频率对刚度的导数、叶尖摆振导数误差和频移后处理估算 |
| [energy_beam.py](energy_beam.py)、[energy_beam.json](energy_beam.json) | 由势能推导的另一套梁模型，独立核对频率和两项主要来源 |
| [tip_edge.npz](tip_edge.npz) | 1 号叶片叶尖摆振位移（m），0–120 s，间隔 0.025 s |
| [trajectories.py](trajectories.py) | 由六条原生算例重新生成 `tip_edge.npz` |
| [case/](case) | 近零空气密度健康算例的机组、叶片输入，BeamDyn 输出的运行矩阵，以及模型文件的结构部分 |

`tip_edge.npz` 的键为 `组_来源_刚度`。组 `A`、`B` 的空气密度为 1.225、1.225×10⁻⁶ kg/m³。来源为 `native` 或模型每区间的步数 `4`、`8`、`16`。刚度为 `base`、`plus1`、`minus1`，后两者对应目标区段 ±1%。

## 复算

从仓库根目录运行，需要 NumPy 和 SciPy，`energy_beam.py` 另需 PyTorch。三个脚本只读取本目录、[停机模态复算.zip](../../模态核验数据/停机模态复算.zip) 和 `glue-codes/fast-farm/world_model/`，不运行仿真，合计约 15 s，并覆盖各自的结果文件。后两个脚本读取 `results.json`，须在 `run.py` 之后运行。

```bash
check="风电叶片健康项目申报/物理主干核验/edge_frequency"
python -B "$check/run.py"
python -B "$check/half_difference.py"
python -B "$check/energy_beam.py"
```

`trajectories.py` 需要 openfast_toolbox、含世界模型的 FAST.Farm、种子 5018 的风盒和六条完整的原生算例。原生算例约 1.2 GB，只保存在本机的 `build-js-u18/native/`，未纳入 Git。

```bash
python -B "$check/trajectories.py" "$fast" build-js-u18/native "$wind" tip_edge.npz
```
