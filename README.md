# OpenFAST 叶片可微世界模型

本仓库在 [OpenFAST v3.5.3](https://github.com/OpenFAST/openfast/commit/6a7a543790f3cad4a65b87242a619ac5b34b4c0f) 的 FAST.Farm 中加入叶片可微世界模型，用于风电叶片健康监测研究。给定来流、桨距、发电机转矩和叶片刚度，`FAST.Farm --world-model` 推演叶片变形、截面弯矩和发电功率。整条轨迹可对刚度、输入和初态求导，也可由观测反推刚度。

研究对象为 NREL 5 MW 陆上机组，叶片长 61.5 m。核对基准是原生 FAST.Farm 与 BeamDyn。

## 当前进度

| 内容 | 状态 | 说明 |
|---|---|---|
| 经验模态模型 | ✅ 可用 | 随仓库附带模型和参考数据，支持推演、求导和刚度反演 |
| 五模态物理模型 | ✅ 已实现 | 由来流计算气动载荷，含重力、扭转、传动链、截面弯矩及其切线和伴随，并计入截面转动惯量、拉扭刚度、轴向气动力和弯曲曲率四个附加项，没有拟合系数 |
| 开发种子响应检验 | ✅ 通过 | 8 m/s、0–10 s，三个种子的自由转子叶尖挥舞误差为 0.9%–2.6%，挥舞和弯矩的刚度导数误差为 0.5%–7.2%。给定转子运动时弯矩导数误差最大为 15.2% |
| 恒定风、来流与步长检验 | ⚠️ 部分通过 | 600 s 恒定风的叶尖摆振 1P 幅值检验和来流截面表检验通过。切线通过步长减半检验，挥舞和弯矩的有限差分导数未通过 |
| 五风速 120 s 推演 | ⚠️ 部分达到预期 | 5–18 m/s 全部跑完。给定转子运动时误差不超过 5.5%，自由转子在 11、14 m/s 有明显的方位漂移 |
| 当前模型的独立验收 | ⏳ 未进行 | 已通过的验收只适用于冻结版本 `010c4cad9` |
| 叶片区段刚度辨识 | ⏳ 待仿真 | 停机频移已核对，运行与盲测方案已写成，21 条校准仿真未运行 |

误差均相对于原生信号的标准差，导数误差相对于原生导数。

**已知限制：**

- **方位漂移。** 自由转子在 11、14 m/s 的 120 s 方位误差为 12.1°、7.0°，最早在 66.8 s 超过 5°。超过约 60 s 的推演应给定实测方位角和转速，或定期用实测转子状态重置。
- **有限差分导数未通过步长检验。** 自行计算载荷时，切线沿当前支求导，未计入入流解切换时刻随刚度的变化。入流解切换分析和可分辨性分析仅覆盖不含四个附加项的版本（`fe345c9f9` 及更早）。
- **给定原生载荷时有一项未通过。** 种子 91 的健康叶尖挥舞误差为 14.7%，门槛为 10%。
- **叶尖摆振的刚度导数误差较大。** 不能用于摆振刚度反演。

## 下一步计划

**世界模型，按顺序进行：**

1. 用当前模型核验入流解切换和可分辨性。
2. 冻结模型，用未使用过的风种子作独立验收，沿用现有门槛。
3. 检验 8、14 m/s 的刚度导数，共 6 条轨迹。
4. 进行五个风速的闭环留出检验，共 15 条、每条 120 s，并补充定常风下的气动与变桨检验。
5. 根据以上结果决定是否需要标定全局系数。

**叶片区段刚度辨识：**

1. 确定网格阶次，运行 21 条校准仿真，每条 720 s。
2. 检查闭环模态能否稳定识别，确定告警阈值和盲测样本量。
3. 开展盲测，按叶号和区段报告检出率、误判率和拒判率。

## 快速开始

需要 CMake、C／C++／Fortran 编译器、LAPACK，以及 Python 3.10+ 和 NumPy。在仓库根目录构建：

```bash
build_root=$(mktemp -d)
cmake -S . -B "$build_root/build" -DBUILD_FASTFARM=ON -DOPENMP=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_SKIP_INSTALL_RPATH=ON \
  -DCMAKE_Fortran_FLAGS_RELEASE="-O2 -fno-fast-math -DNDEBUG" -DCMAKE_INSTALL_PREFIX="$build_root/install"
cmake --build "$build_root/build" --target FAST.Farm --parallel
cmake --install "$build_root/build/glue-codes/fast-farm"
fast="$build_root/install/bin/FAST.Farm"
```

用附带的经验模型推演刚度增加 1.5% 的叶片，并与参考数据核对：

```bash
wm="$PWD/glue-codes/fast-farm/world_model"
work=$(mktemp -d)
python -m zipfile -e "$wm/examples/nrel5mw/reference-data.zip" "$work"
"$fast" --world-model rollout "$wm/examples/nrel5mw/blade1.wm" 0.015 \
  "$work/test/s137/plus1_5/drivers.tsv" "$work/prediction.tsv"
python "$wm/verify_example.py" "$fast"
```

Apple silicon 的编译选项、物理模型的生成方法和全部命令见[使用说明](glue-codes/fast-farm/world_model/README.md)。

## 文档与目录

| 路径 | 内容 |
|---|---|
| [world_model/README.md](glue-codes/fast-farm/world_model/README.md) | 使用说明：命令、模型文件、求导、反演、测试和适用范围 |
| [物理主干改造方案](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md) | 物理模型的方程、验收规则、逐项结果和复算命令 |
| [模态特征方案](风电叶片健康项目申报/叶片区段刚度辨识_模态特征方案.md) | 叶片区段刚度辨识的依据、仿真配置和盲测设计 |
| [物理主干核验/](风电叶片健康项目申报/物理主干核验) | 核验脚本与结果 |
| [申报材料](风电叶片健康项目申报/README.md) | 项目申报书及相关文件 |
| [glue-codes/fast-farm/src/](glue-codes/fast-farm/src) | Fortran 源码，世界模型为 `FAST_Farm_WorldModel*.f90` |

风场的 Blender 前端和训练后端在 [wind-farm-blender](https://github.com/snode11/wind-farm-blender)。

## 上游与许可

OpenFAST 由美国国家可再生能源实验室（NREL）维护，原始说明见 [README.rst](README.rst)，使用文档见 [openfast.readthedocs.io](https://openfast.readthedocs.io)。本仓库沿用 [Apache License 2.0](LICENSE)。
