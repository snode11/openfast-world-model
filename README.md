# OpenFAST 叶片可微世界模型

本仓库在 [OpenFAST v3.5.3](https://github.com/OpenFAST/openfast/commit/6a7a543790f3cad4a65b87242a619ac5b34b4c0f) 的 FAST.Farm 中加入叶片可微世界模型，用于风电叶片健康监测研究。给定来流、桨距、发电机转矩和叶片刚度，`FAST.Farm --world-model` 推演叶片变形、截面弯矩和发电功率。整条轨迹可对刚度、输入和初态求导，也可由观测反推刚度。

研究对象为 NREL 5 MW 陆上机组，叶片长 61.5 m。核对基准是原生 FAST.Farm 与 BeamDyn。

## 当前进度

| 内容 | 状态 | 说明 |
|---|---|---|
| 经验模态模型 | ✅ 可用 | 随仓库附带模型和参考数据，支持推演、求导和刚度反演 |
| 五模态物理模型 | ✅ 已实现 | `ddebb08f5` 由来流计算气动载荷，含五个附加项、机舱偏航、叶根节点载荷、传动链及截面弯矩，提供切线和伴随 |
| [开发种子响应](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#fortran-实现的自主推演) | ✅ 通过 | 8 m/s、零桨距、0–10 s，种子 73、91、137 的两种转子方式均通过双窗响应和初态门槛。自由转子的健康叶尖挥舞误差为 0.40%–0.81%，挥舞与节点 25 弯矩的刚度半差误差分别为 0.30%–1.42% 和 2.71%–7.22%。 |
| [恒定风、来流与步长](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#时间积分与求导) | ⚠️ 部分通过 | 600 s 恒定风叶尖摆振 1P 幅值和来流截面表通过检验。步长检验按通道判定 |
| [五风速健康推演](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#多风速健康推演) | 已完成 | 五风速健康开发数据中，20–120 s 的叶尖挥舞、摆振和节点 25 弯矩误差为原生标准差的 0.27%–1.93%（给定原生转子运动）。自由转子在 11 m/s 为 9.37%–10.92%，其余风速为 1.44%–4.16%。 |
| [五风速刚度对照](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#五风速刚度开发数据) | 开发数据 | 复用五个风速的已用种子，20–120 s 健康误差最大为 2.11%（给定原生转子运动）和 11.72%（自由转子）。按原判定范围，挥舞和弯矩刚度半差误差最大为 13.80%。给定原生转子运动时，长窗摆振半差误差为 12.24%–27.29%，不参与判定。 |
| [当前模型的独立验收](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#自主推演独立验收) | 尚无独立验收 | 归档模型 `0c2633358` 通过两组独立验收，均只判定 1 号叶片。种子 401–403 用于 8 m/s、零桨距、0–10 s，种子 5005、5008、5011、5014、5018 用于 5–18 m/s、120 s 闭环。 |
| [刚度可分辨性](风电叶片健康项目申报/物理主干核验/可分辨性分析.md) | 开发数据 | 已知 1 号叶片展向 35%–55% 的目标位置，同时测量挥舞、摆振位移和转速，假设相机每点误差为 10 mm、三叶共用的比例和转角未知，五风速的单窗刚度 2σ 极限为 1.87%–2.15%。五个风速的原生 −5% 算例均可分辨。−1% 仅有模型长时响应，未能分辨。 |
| 叶片区段刚度辨识 | ⏳ 待仿真 | 停机频移已核对，运行与盲测方案已写成，21 条校准仿真未运行 |

健康误差为 RMSE 除以同窗原生标准差，刚度半差误差以同幅度原生半差的 L2 范数归一化。`switch_checks` 和离线转子对照锁定机舱偏航，包括 `coupled_checks` 中的 `largest_difference_from_offline_rotor`。其余自行计算载荷的 Fortran 检验按 ElastoDyn 的 `YawDOF` 设置偏航。给定方位角和转速不等于锁定机舱偏航。

**适用范围与限制**

- **方位漂移。** 11 m/s 自由转子的方位误差在 69.45 s 首次超过 5°（绝对值），120 s 时为 −10.79°。其余风速的终点绝对误差最大为 2.70°。长时推演应给定实测转子运动，或定期用实测转子状态重置。
- **步长。** R 为步长减半引起的变化与粗步对原生误差之比。检验限于 8 m/s、零桨距、前 10 s 和开发种子 73、91、137。按 R < 10% 判定，每区间 4 步适用于自由转子在 0.05–10 s 和 1–10 s 两窗的健康叶尖挥舞、摆振位移及节点 25 弯矩（最大 R 为 6.44%），也适用于固定健康驱动的挥舞和弯矩解析切线（含首秒诊断窗，最大 R 为 6.80%）。发电机转速、功率、健康叶尖速度和有限刚度半差未通过步长检验。转子转速、轴扭矩和节点 25 健康摆振位移也有超限项。
- **[入流解切换](风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#入流解切换与刚度导数)。** 锁定偏航、每区间 32 步时，三个开发种子的六个窗口中，必要性检验通过 6 个，原充分性检验全部未通过，计入事件先后影响的事后检验通过 4 个。切线和伴随只沿当前支求导。
- **摆振与刚度。** 摆振刚度导数不在验收判定范围内。原生 −5% 的无噪声读数为 −4.4% 至 −3.3%。相机已标定但只用挥舞和转速时，极限为 7.09%–14.96%。相邻区段刚度也未知时，极限为 8.51%–11.46%，不能据此定位损伤。
- **归档诊断。** `bias_checks.json`、`drift_checks.json`、`feedback_checks.json`、`seed_checks.json` 和 `structure_checks.json` 均为归档模型 `0c2633358` 的诊断，未用当前模型重算。给定原生载荷时，种子 91 的后窗健康叶尖挥舞误差为 14.7%，超过 10% 门槛。

## 下一步计划

**世界模型，按顺序进行：**

1. 冻结模型，用未使用过的风种子作独立验收，沿用现有门槛。
2. 根据独立验收结果决定是否需要标定全局系数。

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
