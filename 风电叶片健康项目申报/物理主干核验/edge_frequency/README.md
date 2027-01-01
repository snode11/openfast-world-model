# 一阶摆振频率偏差的核验材料

本目录保存[一阶摆振频率偏差](../../可微世界模型_物理主干改造方案.md#一阶摆振频率偏差)一节的报告、结果和输入。生成脚本见提交 `27fa5d71e`，下表中的脚本链接均指向该提交。工况为 18 m/s、种子 5018、给定 12.1 rpm、桨距 12.86°。材料用于诊断，不是独立验收。

| 文件 | 内容 |
|---|---|
| [report.md](report.md)、[results.json](results.json) | 频差分解、双向单项试验、参照检验和预测，由 [run.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/run.py) 生成 |
| [criteria.md](criteria.md) | 计算前固定的判据，保留原文。文中“JS B 组”指近零空气密度的健康算例，“JS 方法”指 [fit.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/fit.py) |
| [spectrum.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/spectrum.py)、[beam.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/beam.py)、[periodic.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/periodic.py)、[reduced.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/reduced.py)、[budget.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/budget.py) | 线性谱、几何精确梁、周期解、五模态方程和逐项归因 |
| [fit.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/fit.py)、[signals.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/signals.py) | 频率识别、合成信号核对和时间离散估算 |
| [half_difference.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/half_difference.py)、[half_difference.json](half_difference.json) | 频率对刚度的导数、叶尖摆振导数误差和频移后处理估算 |
| [energy_beam.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/energy_beam.py)、[energy_beam.json](energy_beam.json) | 由势能推导的另一套梁模型，独立核对频率和两项主要来源 |
| [tip_edge.npz](tip_edge.npz) | 1 号叶片叶尖摆振位移（m），0–120 s，间隔 0.025 s |
| [trajectories.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/trajectories.py) | 由六条原生算例重新生成 `tip_edge.npz` |
| [case/](case) | 近零空气密度健康算例的机组、叶片输入，BeamDyn 输出的运行矩阵，以及模型文件的结构部分 |

`tip_edge.npz` 的键为 `组_来源_刚度`。组 `A`、`B` 的空气密度为 1.225、1.225×10⁻⁶ kg/m³。来源为 `native` 或模型每区间的步数 `4`、`8`、`16`。刚度为 `base`、`plus1`、`minus1`，后两者对应目标区段 ±1%。

## 复算

从仓库根目录取回提交 `27fa5d71e` 的脚本和输入。复算使用随附的 [tip_edge.npz](tip_edge.npz)、[case/](case)、[停机模态复算.zip](../../模态核验数据/停机模态复算.zip) 和 `glue-codes/fast-farm/world_model/`，不运行仿真。模型轨迹和频差分解仅适用于归档模型 `0c2633358`。

需要 NumPy 和 SciPy，[energy_beam.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/energy_beam.py) 另需 PyTorch。三个脚本合计约 15 s，结果和报告写入临时目录 `$check`。后两个脚本读取第一个脚本生成的 `results.json`。

```bash
old="$(mktemp -d)"
git archive 27fa5d71e 风电叶片健康项目申报 glue-codes/fast-farm/world_model | tar -x -C "$old"
check="$old/风电叶片健康项目申报/物理主干核验/edge_frequency"
python -B "$check/run.py"
python -B "$check/half_difference.py"
python -B "$check/energy_beam.py"
```

如需重新生成叶尖轨迹，须从仓库根目录另取配套脚本。[trajectories.py](https://github.com/snode11/openfast-world-model/blob/27fa5d71ebdeb6b824fa16cf1bbe4d5ce63cae4a/风电叶片健康项目申报/物理主干核验/edge_frequency/trajectories.py) 需要 openfast_toolbox、种子 5018 的风盒（`wind`）和六条完整的原生算例。原生算例约 1.2 GB，只保存在本机的 `build-js-u18/native/`，未纳入 Git。`fast` 指向归档模型 `0c2633358` 的可执行文件。提交 `3fcabffeb` 包含轨迹生成脚本及其依赖，其中的世界模型源码和模型文件生成程序与 `0c2633358` 一致。

```bash
old="$(mktemp -d)"
git archive 3fcabffeb 风电叶片健康项目申报 glue-codes/fast-farm/world_model | tar -x -C "$old"
check="$old/风电叶片健康项目申报/物理主干核验/edge_frequency"
python -B "$check/trajectories.py" "$fast" build-js-u18/native "$wind" "$check/tip_edge.npz"
```
