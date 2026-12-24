# FAST.Farm 叶片可微世界模型

同一可执行文件有两个入口。`FAST.Farm Case.fstf` 运行风场物理仿真。`FAST.Farm --world-model` 使用已标定的降阶动力学模型，给定叶片刚度、初态、来流和控制，自行更新模态位移及速度，输出叶片变形、截面弯矩与发电功率。它支持对整条轨迹求导，也支持由部分观测估计刚度。原生 FAST.Farm 和 BeamDyn 提供训练数据、物理差分及反演复核。

本文对应本地 `blade-world-model` 工作树。上游源码基线为 [OpenFAST v3.5.3，6a7a543790f3](https://github.com/OpenFAST/openfast/commit/6a7a543790f3cad4a65b87242a619ac5b34b4c0f)。风场项目仓库提供技术说明和逐项数值记录，运行下列命令需要本工作树的研究模块、模型与参考包。[风场项目中的技术报告](https://github.com/snode11/wind-farm-blender/blob/main/docs/development/blade-world-model/README.md)

## 运行例子

从上述 OpenFAST 研究工作树根目录执行。预编译程序适用于本机 macOS arm64。预测、求导和刚度点估计在 Fortran 中运行。复算脚本需要 Python 3.10+ 和 NumPy，反演区间与综合测试还需 SciPy。`verify_example.py` 读取保留的参考包，对照其中的原生输出。重新生成风盒及闭环参照或进行原生速度对照，另需 TurbSim 可执行文件和 `openfast_toolbox`。

```bash
fast="$PWD/install/bin/FAST.Farm"
wm="$PWD/glue-codes/fast-farm/world_model"
model="$wm/examples/nrel5mw/blade1.wm"
work=$(mktemp -d)
python -m zipfile -e "$wm/examples/nrel5mw/reference-data.zip" "$work"
"$fast" --world-model rollout "$model" 0.015 \
  "$work/test/s137/plus1_5/drivers.tsv" "$work/prediction.tsv"
python "$wm/verify_example.py" "$fast"
```

综合测试 `test_world_model.py` 覆盖经验模型和给定载荷的[物理模型](#物理模型)，须使用由当前源码构建的程序。`install/bin/FAST.Farm` 不含物理模型，不能通过该测试。`--modal-reference` 可选，用参考程序对照 `blade1.wm` 在种子 137、+1.5% 驱动下七种命令的输出字节。

```bash
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B "$wm/test_world_model.py" path/to/built/FAST.Farm \
  --modal-reference install/bin/FAST.Farm
```

自行计算气动载荷的物理模型另有四个测试。前三个用 gfortran 单独编译来流、叶素和叶片模块，第四个通过命令行检验整个模型：

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B "$wm/test_wind_section.py"
python -B "$wm/test_aero.py"
python -B "$wm/test_blade_sections.py" path/to/FFTest_WT1.fst
python -B "$wm/test_coupled_model.py" path/to/built/FAST.Farm
```

示例预测文件的第一列是秒，随后是 13 列物理量和对应的 13 列 `d_` 刚度导数。传入的 `0.015` 表示选定截面刚度增加 1.5%。`d_` 表示对单位刚度变化率的导数，估计 1 个百分点的局部变化需乘 0.01。预测阶段只读初态和驱动序列。`blade1.wm` 的每条驱动包含三叶扇区来流（m/s）、三叶实际桨距（deg）和发电机转矩（kN·m）。外部控制计划可以直接提供这些列。闭环运行时，未来实际执行量需要由调用方的控制器提供。[转速排程模型的输入](#转速排程的驱动与标定)

## 状态、求导与反演

模型以隐式中点法积分两组受迫阻尼振子，一组对应健康基准，一组对应刚度 `h`。对频率为 `ω`、阻尼比为 `ζ` 的模态，等效系数为 `g = 1 + αh`，状态满足 `q″ + 2ζωg q′ + ω²g q = ω²f(u)`。每个输入的标准化值、双曲正切和常数项构成驱动特征。读出包含健康响应、刚度引起的状态差，以及受刚度调制的截面响应。两组状态和输出头合起来给出离散转移及其导数。[Fortran 动力学](../src/FAST_Farm_WorldModel.f90) · [运行接口](../src/FAST_Farm_WorldModel_IO.f90)

下表中的接口统一以 `"$fast" --world-model 模式 模型 h 驱动表 输出文件` 开头。输出文件使用新路径。驱动表的列名和顺序与模型一致，首列为 `Time`，采样间隔等于模型步长。观测表可选模型输出的任意子集。

| 模式 | 追加参数 | 含义 |
|---|---|---|
| `rollout` | 可选初态 | 预测与固定驱动的刚度偏导 |
| `state` | 可选初态 | 保存最后一行时刻的两组位移、速度，以该时刻的驱动行作为续算首行 |
| `tangent` | `dh 驱动方向表 [初态 [初态方向]]` | 输出给定刚度、逐时刻输入及初态扰动方向的雅可比向量积 |
| `adjoint` | `输出权重表 [初态]` | 对各时刻输出按表中权重求和，返回标量对刚度、各输入时刻、完整初态的梯度 |
| `infer` | `绝对观测表 [初态]` | 以标定量程加权，用有界 Gauss–Newton 法估计一个刚度参数 |
| `infer-delta` | `观测差表 [初态]` | 使用待测减健康的实测差值，模型两分支共用指定输入，适用条件为有可比健康参照 |
| `basis` | 可选初态 | 导出标定用的健康、动态差和材料特征 |

初态缺省为零。已有两秒观测时，可用下列脚本在给定刚度下估计共有的自由模态幅值，再从最后一个观测时刻往前推演。驱动历史与观测必须同步，后续窗口只需驱动。状态文件保存数值和维度，应与生成它的模型配套使用。`tangent` 对起点以前的依赖由传入的初态方向给定，缺省为零。`adjoint` 的输出依次为标量刚度导数、逐时刻输入梯度和初态梯度块。反演允许观测中有 `NaN`，并返回初末损失、灵敏度和是否触及参数边界。

```bash
python "$wm/initialize.py" "$model" 0.015 past-drivers.tsv past-observations.tsv "$fast" "$work/start.state"
"$fast" --world-model rollout "$model" 0.015 future-drivers.tsv "$work/future.tsv" "$work/start.state"
```

## 物理参数与标定

随附模型对应陆上 NREL 5 MW、第一台风机第一支叶片、35%–55% 展向区间的一个等效参数，允许 `h ∈ [−0.02, 0.02]`。区间内六个 BeamDyn 材料站的完整 6×6 截面刚度矩阵均乘 `1+h`。质量矩阵和输入材料阻尼保持原值。示例输出为每叶的叶尖根系 x、y 位移，中段节点 25 的根系 x 位移、截面局部 y 弯矩，以及机组功率。位移用 m，弯矩用 N·m，功率用 kW。模型包含 20 个经验模态，步长 0.025 s。

`material_case.py` 将输入树复制到新目录，为指定机组和叶片生成独立的 OpenFAST、BeamDyn 和材料文件，检查被选中的刚度矩阵对称正定。可用它为其他叶片或区段生成新的物理样本。每个新参数定义均须重新标定和验证。示例的三叶来流按给定的 9 rpm 转速、固定转平面及每叶四个径向样点从湍流盒计算。变速启动时的方位取样偏差见下文，大偏航、尾流干扰及叶素有效风速精度仍待验证。[额定以下与变桨启动窗](#额定以下与变桨启动窗)

```bash
python "$wm/material_case.py" input-tree FarmInputs/Case.fstf "$work/case" \
  --turbine 1 --blade 1 --span 0.35 0.55 --stiffness -0.01
python "$wm/calibrate.py" "$work/calibration.json" "$fast" "$work/fitted.wm"
```

标定清单指定通道单位、时间步、模态参数和成对扰动。六组启动条件各有健康及 ±2% 材料轨迹，共 18 条，覆盖不同风种子、来流风速、湍流强度及桨距动作。`reference-data.zip` 含提取的原生通道、时间戳、实际驱动、原始输出摘要、验证样本、固定控制算例和 TurbSim 输入。随附模型 `blade1.wm` 的 SHA-256 为 `218bbb475df7944ac4a067178c51d46e1ad5c28b8eebc63127800574d60f45c4`。

### 成对扰动与健康点的导数监督

健康轨迹确定响应读出和各通道的归一化极差。默认标定已使用导数信息。对于每组幅度为 ±δ 的原生响应，目标为中心差分 `J_FF = (y₊ − y₋)/(2δ)`，保留各自的实际执行量。程序从目标中扣除健康读出在两条驱动下产生的割线，采用带岭惩罚的最小二乘拟合动态差和材料读出。这等价于拟合完整模型的有限步长割线。清单中的 `ridge_tangent` 是系数正则强度。

`calibrate.py --lambda-j λ` 还可约束模型在同组健康轨迹处的切线。刚度方向取 1，驱动方向取 `(u₊ − u₋)/(2δ)`，包括反馈转矩。程序对健康点的离散中点积分和读出求导，在割线目标与原系数惩罚之外叠加 `λ × mean_pair(mean_time(‖J_model − J_FF‖²))`。两项数据损失均按扰动对等权，每对内部按时刻等权，覆盖清单的所有输出列。示例每组含一对扰动。健康读出、模态、时间步和输入惩罚共用原清单。正权重要求每对扰动能匹配同组、同时间轴的唯一健康轨迹。默认值 0 仅使用割线目标和原系数惩罚。

省略 `--lambda-j` 或只给一个值时，`output` 是模型文件名。给多个不同的非负有限权重时，`output` 是输出目录，可使用已有目录，也可在已有父目录下创建新目录。每条轨迹只运行一次 `basis`、读取一次原生真值并核对时间轴。各权重共用这些数据，分别拟合并写出 `lambda-<权重>.wm`。文件名使用 Python 浮点数的字符串形式，零写作 `0.0`。程序在读取标定清单前检查所有目标文件名。任一目标已存在即报 `FileExistsError`，全部权重拟合成功后才写入目标文件。

```bash
# 单个权重写入指定文件
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python "$wm/calibrate.py" "$work/calibration.json" "$fast" "$work/lambda-0.1.wm" --lambda-j 0.1

# 共用训练轨迹，生成 lambda-0.0.wm、lambda-0.1.wm 和 lambda-1.0.wm
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python "$wm/calibrate.py" "$work/calibration.json" "$fast" "$work/sweep" --lambda-j 0 0.1 1
python "$wm/evaluate_stiffness.py" "$fast" "$work/sweep/lambda-0.1.wm" "$work/test/s91"
```

权重选择使用六组训练轨迹拟合，用 s91 的 +1.5% 预测和 ±1% 梯度筛选。以下数值为 0–10 s 的 s91 结果，权重 0 为随附模型。正权重以两路预测 NRMSE ≤10%、叶尖梯度误差 ≤20% 为筛选条件，取弯矩梯度误差最小者。

| λ_J | 叶尖 NRMSE | 弯矩 NRMSE | 叶尖梯度误差 | 弯矩梯度误差 |
|---:|---:|---:|---:|---:|
| 0 | 2.296% | 2.483% | 6.247% | 24.499% |
| 0.1 | 2.296% | 2.484% | 6.196% | 24.651% |
| 1 | 2.297% | 2.484% | 5.940% | 25.759% |
| 10 | 2.299% | 2.485% | 5.538% | 27.723% |
| 100 | 2.299% | 2.485% | 6.022% | 27.407% |

六组训练的 0–12 s 弯矩导数轨迹拼接后，以原生中心差分的 L2 范数归一化，λ_J 为 0、0.1、100 时的切线误差分别为 11.80%、11.52%、4.81%。权重 0 模型自身的割线与切线之差仅占同一原生范数的 0.023%。当两项数据损失相近时，提高 λ_J 也会减小岭惩罚相对数据项的权重。这里增大权重改善了训练拟合，s91 的弯矩梯度仍高于 20%。用于留出比较的正权重为 0.1，单线程标定模型的 SHA-256 为 `4dbe65028eba6a06fcbb494582f4bf14c1758e92d5536b8c93fbcf5f27aa9283`。随附参数采用 λ_J=0。在本机 `wfrl-mac` 的 NumPy 1.26.4 下，使用原清单、默认选项及默认 BLAS 线程数可逐字节复现随附模型。

## 原生验证与适用范围

下表四个种子均为 NREL 5 MW 单机闭环原生仿真，来流 8 m/s、湍流强度 8%，启动窗 0–10 s 含 401 点。种子 91 用于选择正权重。种子 137 是已有留出参照，184721037 和 760391053 是独立生成的留出参照，三者均使用冻结权重检验。预测与反演的真值为 +1.50%。叶尖位移取 `B1N049_TDxr`，截面弯矩取 `B1N025_MyL`。两路 NRMSE 的分母为健康标定轨迹的极差，分别是 6.07998 m 和 2.98650 MN·m。刚度梯度误差为相对 L2 距离，参照为原生 ±1% 中心差分，模型方向导数取健康点并传入同一对执行量的差分方向。

每格为“随附模型 λ_J=0 / 冻结对照 λ_J=0.1”，表内数值均为百分数。反演使用上述两个通道。绝对反演列标出触及的边界，四个种子的健康差分反演均在界内。

| 风种子 | 叶尖 NRMSE | 弯矩 NRMSE | 叶尖梯度误差 | 弯矩梯度误差 | 健康差分反演 | 绝对反演 |
|---:|---:|---:|---:|---:|---:|---:|
| 91 | 2.296 / 2.296 | 2.483 / 2.484 | 6.247 / 6.196 | **24.499 / 24.651** | +1.4331 / +1.4336 | +2 / +2（上界） |
| 137 | 1.972 / 1.972 | 2.256 / 2.256 | 4.007 / 4.020 | 12.881 / 13.059 | +1.4478 / +1.4479 | +2 / +2（上界） |
| 184721037 | 2.966 / 2.966 | 2.979 / 2.979 | 3.812 / 3.772 | 14.350 / 14.321 | +1.4773 / +1.4781 | −2 / −2（下界） |
| 760391053 | 2.210 / 2.210 | 2.338 / 2.338 | 4.296 / 4.257 | 13.227 / 13.218 | +1.4615 / +1.4617 | +1.4425 / +1.4640（界内） |

两个模型在三个留出种子上的两路 NRMSE 均 ≤10%、两路梯度误差均 ≤20%。四种子中，唯一超限的指标是开发种子 91 的弯矩梯度。闭环反演的原生健康样本与待测样本共用来流和控制规则，各自的反馈转矩可能不同。模型采用待测驱动计算两种刚度的差值，这部分执行量差异会进入反演误差。

只使用健康、±1% 三条轨迹，以 +1.00% 为待测真值时，种子 184721037 的健康差分反演为 +0.9868% / +0.9873%，种子 760391053 为 +0.9762% / +0.9763%，均在界内。绝对反演在前一种子均触及 −2% 下界，在后一种子均未收敛，无可报告的估计值或触界标记。

随附模型在种子 137 的实际 RMSE 为 0.120 m、67.4 kN·m。若按各自测试波形的极差归一化，种子 137 为 3.54%、4.02%，种子 91 为 4.56%、4.90%。只用前 2 秒观测初始化，再预测 2–12 s，种子 137 两路 NRMSE 为 2.59%、2.81%，种子 91 为 2.12%、2.37%。这项初始化实验使用已知刚度。使用随附模型的健康差分反演值回到原生求解器，叶尖与弯矩残差分别降至初始残差的 3.45%、3.27%（137）和 4.44%、4.08%（91）。两个新种子的反演值尚未作原生回算。

### 截面弯矩梯度的时间分解

对随附模型，令 `e(t) = J_model(t) − J_FF(t)`。逐时刻对相对 L2 误差平方的贡献为 `e(t)² / ΣJ_FF²`。下表与累计曲线按 `e(t)² / Σe²` 计数，每个种子的总和为 100%。各窗左闭右开，最后一窗包含 10 s。逐点表同时保留两种分母、累计值、三叶来流和桨距、转矩及其扰动方向、健康叶尖位移和弯矩。[s91 的 401 行数据](examples/nrel5mw/moment-gradient/s91.tsv) · [s137 的 401 行数据](examples/nrel5mw/moment-gradient/s137.tsv)

| 风种子 | 0–2 s | 2–4 s | 4–6 s | 6–8 s | 8–10 s | 累计达到 50% 的时刻 |
|---:|---:|---:|---:|---:|---:|---:|
| 91 | 40.96% | 9.88% | 22.56% | 18.93% | 7.67% | 3.650 s |
| 137 | 19.59% | 25.96% | 20.56% | 4.77% | 29.11% | 4.600 s |

![闭环启动中弯矩的原生中心差分、模型方向导数、转矩反馈分量、单点与累计误差占比](examples/nrel5mw/moment-gradient/comparison.png)

s91 的最大单点误差出现在 0.500 s，4–8 s 的振荡另占 41.49%。s137 的最大单点误差也在启动首秒，但误差能量分布更分散，8–10 s 占比最高。两种子的原生梯度 RMS 分别为 92.20、98.74 kN·m/单位刚度，模型梯度残差 RMS 分别为 22.59、12.72 kN·m/单位刚度。下表把导数乘以 0.01，表示一个刚度百分点对应的局部弯矩变化，驱动和叶尖位移取同一时刻的健康轨迹。

| 风种子 | 绝对误差峰时刻 | 叶片 1 来流 | 桨距 | 发电机转矩 | 叶尖 x 位移 | 原生 / 模型弯矩变化 | 模型转矩反馈分量 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 91 | 0.500 s | 8.134 m/s | 0° | 19.152 kN·m | 2.847 m | 2.715 / 3.642 kN·m | +0.039 kN·m |
| 137 | 0.375 s | 8.438 m/s | 0° | 18.991 kN·m | 2.178 m | 2.706 / 3.238 kN·m | +0.009 kN·m |

在 4–8 s，s91 第一支叶片的扇区来流为 7.13–8.64 m/s，健康叶尖位移为 2.69–3.30 m，发电机转矩为 18.65–19.30 kN·m，弯矩梯度残差 RMS 为 23.03 kN·m/单位刚度。s137 同窗的扇区来流和叶尖变化范围更宽（6.81–8.93 m/s、2.56–3.46 m），残差 RMS 为 10.14 kN·m/单位刚度。两个种子间的误差差异不能仅由这个窗口的来流或位移幅度解释。

两组的三叶桨距均为零，±1% 轨迹间的三叶来流也逐点相同，七路驱动中只有转矩的差分方向非零。在同一条健康驱动上将模型的驱动方向置零，s91、s137 对闭环原生梯度的误差分别为 25.16%、14.87%。传入转矩方向后分别为 24.50%、12.88%。s91 的启动峰值仍被模型高估。对 401 点残差直接作离散傅里叶变换，计入直流、不去趋势，s91 最大能量频点约 0.60 Hz，占 31.9%，s137 约 0.70 Hz，占 21.2%。高于 12 Hz 的能量分别占 0.068%、0.077%。这些结果把偏差定位在启动响应和低频振荡。模型内的驱动对照无法单独量出原生控制反馈的因果作用。

BeamDyn 用节点姿态将内弯矩向量投影到截面坐标系，再取第 2 分量作为 `MyL`。训练和检验读取同名、同单位的通道，模型用 20 个经验模态和线性读出预测该量。参考包未提供该截面的姿态矩阵和完整内弯矩向量，这组数据也没有模态阶数对照。局部轴投影和模态截断各自造成的误差尚无法定量归因。[BeamDyn 局部内弯矩定义](../../../modules/beamdyn/src/BeamDyn_BldNdOuts_IO.f90#L771-L793)

```bash
python "$wm/evaluate_stiffness.py" "$fast" "$model" "$work/test/s91" "$work/test/s137" \
  --traces "$work/moment-gradient"
```

### 闭环参照的复算

`generate_heldout.py` 读取 `native-pairs.tar.zst` 中的 `baseline-inputs/`。该输入树含机组控制 DLL 和风场超控制器。结构积分步长为 0.00125 s。Open MPI 父进程通过风场项目的 `run_case` 启动一个 FAST.Farm 子进程，每 3 s 发送零偏航指令，共四次，桨距和转矩由机组控制器闭环计算。每个种子的健康、±1% 和 +1.5% 运行共用同一风盒。默认沿用参考包中 s137 的 300 s Kaimal 风盒模板，仅替换第一随机种子。s91 的原生归档采用 840 s 风盒。两种 8 m/s 协议在 90 m 参照高度的纵向标准差均为 0.64 m/s，对应名义湍流强度 8%。300 s 模板中的 6.9644% 对应风盒中心高度 180 m。

```bash
build_ts="${TMPDIR%/}/wfrl-turbsim-build"
CC=gcc-16 CXX=g++-16 FC=gfortran cmake -S . -B "$build_ts" \
  -DBUILD_FASTFARM=OFF -DBLA_VENDOR=Apple -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_Fortran_FLAGS_RELEASE="-O2 -fno-fast-math -DNDEBUG" \
  -DCMAKE_INSTALL_PREFIX="$build_ts/prefix"
cmake --build "$build_ts" --target turbsim --parallel 4

archive="$HOME/.codex/recovery/风电叶片项目_原稿与恢复索引_20261125/基线复算材料/native-pairs.tar.zst"
tar -xf "$archive" -C "$work" ./baseline-inputs
native=/opt/anaconda3/envs/wfrl-mac/bin/FAST.Farm
wind_project="$(cd '../wind farm RL' && pwd)"
PYTHONPATH="$wind_project/wfcrl-env:$wind_project" \
  /opt/anaconda3/envs/wfrl-mac/bin/python "$wm/generate_heldout.py" "$work/baseline-inputs" "$native" \
  "$build_ts/modules/turbsim/turbsim" "$work/new-reference" --seeds 184721037 760391053 --jobs 2
python "$wm/evaluate_stiffness.py" "$fast" "$model" "$work/new-reference"/test/s*
```

生成器使用新目录发布结果。`test/s<种子>/<工况>/` 中的 `native.out` 含时间、13 个原生通道及单位，`drivers.tsv` 含时间和 7 个驱动，均覆盖 0–12 s 的 481 行。`wind/` 保留风盒输入，`sources.json` 记录 90 m 风速统计以及求解器、闭环输入树、风盒、原生输出和提取文件的 SHA-256。184721037 和 760391053 的提取包位于本机 `$TMPDIR/wfrl-fd-heldout/`。两个风盒在轮毂中心各有 3000 个风速样本，纵向均速均为 8.00000 m/s，湍流强度分别为 8.000002% 和 8.000004%。使用 s91 自身的归档风盒和同一闭环入口，健康工况的两个提取文件均与原参考包逐字节一致。

已有同一 TurbSim 构建生成的完整风盒时，可用 `--wind-boxes 目录` 读取 `seed<种子>.bts` 及与模板匹配的 `.inp`。复算指标时，`--target plus1` 可直接使用健康和 ±1% 三条轨迹评估 +1% 预测与反演，默认预测和反演使用 +1.5% 独立轨迹。若原生模型接口返回反演未收敛，评估结果将该项标为 `did_not_converge`，估计值与触界标记为空。

### 额定以下与变桨启动窗

两组独立留出各含健康、±1%、+1.5% 四条闭环原生轨迹。下表使用随附 `blade1.wm`、9 rpm 扇区驱动、8% 湍流强度及同一 0–10 s 口径。斜线两侧依次为叶尖位移与截面弯矩。反演真值为 +1.50%，区间由 `uncertainty.py` 计算，表内所有估计和端点均为刚度变化百分比。

| 风速／种子 | NRMSE | 梯度相对误差 | 健康差分估计及 90%／95% 区间 | 绝对观测估计 |
| --- | ---: | ---: | --- | ---: |
| 5 m/s／958237421 | 8.509%／9.036% | 10.940%／90.703% | +1.4737 界内，[+1.2865, +1.6609]／[+1.2506, +1.6967] | −2.0000 下界 |
| 14 m/s／1548630719 | 37.160%／37.521% | 49.784%／95.555% | +1.1366 界内，[+0.4164, +1.8568]／[+0.3098, +1.9635] | +2.0000 上界 |

5 m/s 全窗零桨距，两路预测与叶尖梯度达标。14 m/s 的实际桨距达 12.19°，四项均超限。+1.5% 轨迹七路驱动超出各自训练极值的比例分别为 54.22%、62.42%。10 s 末，原生累计方位角较 9 rpm 分别落后 60.07°、超前 187.80°。用原生方位角重采同一风盒，三叶扇区风相对固定转速的 RMS 差为 0.328、1.183 m/s，弯矩梯度误差仍为 86.96%、95.04%。跨转速的模态频移及各层所需种子数待验证。[工况外推试验与分层标定](<../../../../wind farm RL/docs/development/blade-world-model/工况外推试验.md>)

从本工作树根目录复算时，`--wind-speeds` 按种子顺序指定 90 m 风速，名义湍流强度沿用模板。`--rotor-diagnostics` 将原生转速、方位角及按该角度取样的三叶风速写入 `rotor/s<种子>/<工况>.tsv`。`test/` 下的驱动仍使用 9 rpm。评分脚本向标准输出写汇总 JSON，含两种取样的指标、归一化尺度和训练极值的超出比例、健康差分与绝对观测的点估计和区间。生成器要求新的输出目录。[评估脚本](evaluate_extrapolation.py) · [冻结模型的数值汇总](<../../../../wind farm RL/docs/development/blade-world-model/evidence/extrapolation/summary.json>)

```bash
wm="$PWD/glue-codes/fast-farm/world_model"
py=/opt/anaconda3/envs/wfrl-mac/bin/python
native=/opt/anaconda3/envs/wfrl-mac/bin/FAST.Farm
ts="${TMPDIR%/}/wfrl-turbsim-build/modules/turbsim/turbsim"
out="${TMPDIR%/}/wfrl-fh-conditions"
work=$(mktemp -d "${TMPDIR%/}/wfrl-fh-run.XXXXXXXX")
archive="$HOME/.codex/recovery/风电叶片项目_原稿与恢复索引_20261125/基线复算材料/native-pairs.tar.zst"
tar -xf "$archive" -C "$work" ./baseline-inputs
wind_project="$(cd '../wind farm RL' && pwd)"
TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$wind_project/wfcrl-env:$wind_project" \
  "$py" "$wm/generate_heldout.py" "$work/baseline-inputs" "$native" "$ts" "$out" \
  --seeds 958237421 1548630719 --wind-speeds 5 14 --rotor-diagnostics --jobs 2
TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 "$py" "$wm/evaluate_extrapolation.py" \
  "$PWD/install/bin/FAST.Farm" "$out" > "$work/summary.json"
```

### 转速排程的驱动与标定

`nrel5mw_drivers.py --rotor-schedule rotor.tsv` 为转速排程模型准备八路驱动。转速表和执行量表共用逐行时间戳。执行量表头为 `Time PitchB1_deg PitchB2_deg PitchB3_deg GenTq_kNm`，也可用 `--native-controls` 从 OpenFAST 文本输出读取。`Time RotSpeed_rpm Azimuth_deg` 给出第一支叶片的实际方位角，可跨越 360°。`Time RotSpeed_rpm` 只有转速时，程序从首行的 `--azimuth`（默认 0°）积分，相邻两行的转角为 `3 × (rpm前 + rpm后) × Δt` 度。两种输入均按对应方位角从同一风盒取三叶扇区风，并在转矩后写入 `RotSpeedSq_rpm2`。默认七路驱动按恒定 9 rpm 取样，`--rpm` 可指定其他恒定转速。

选择方位或转速排程时，标定清单每条轨迹的 `rotor` 字段指向 `Time RotSpeed_rpm Azimuth_deg WindB1_mps WindB2_mps WindB3_mps` 表。`--rotor-schedule azimuth` 使用其中按原生方位取样的三叶风速和原驱动的执行量。`--rotor-schedule rpm` 还拟合转速平方通道，标准化值为 `(rpm² − 81) / 81`。此量及其双曲正切进入受迫模态、健康和刚度读出。三叶桨距仍逐行输入，模态频率、阻尼和刚度参与系数由清单给定。闭环刚度切线使用各正负扰动轨迹自己的风、桨距、转矩及转速平方差分。前向运行需提供控制器预计或实测的转速轨迹。

```bash
python "$wm/nrel5mw_drivers.py" wind.bts actuators.tsv "$work/rpm-drivers.tsv" \
  --rotor-schedule rotor.tsv --azimuth 0
"$fast" --world-model rollout "$wm/examples/nrel5mw/rotor-schedule/blade1-rpm.wm" 0.015 \
  "$work/rpm-drivers.tsv" "$work/rpm-prediction.tsv"
python "$wm/calibrate.py" "$work/training/calibration.json" "$fast" "$work/fitted-rpm.wm" \
  --rotor-schedule rpm
```

小规模对照使用 6、12 m/s 各一个独立风盒标定，每个风盒含健康、±2% 三条原生轨迹。5、14 m/s 各一个风盒留出，按上节的 +1.5% 预测、±1% 中心差分、0–10 s 时间窗及冻结模型的健康极差评分。三个配对标定模型共用训练对、模态及岭惩罚。`--rpm-drivers` 同时生成按初始方位和各轨迹转速积分取样的八路驱动。评分时用同一排程模型分别读取实测方位和转速积分两套驱动。

```bash
ts=/opt/anaconda3/envs/wfrl-mac/bin/turbsim
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$wind_project/wfcrl-env:$wind_project"
"$py" "$wm/generate_heldout.py" \
  "$work/baseline-inputs" "$native" "$ts" "$work/training" \
  --seeds 6001 12001 --wind-speeds 6 12 --calibration-pairs --jobs 2
"$py" "$wm/generate_heldout.py" \
  "$work/baseline-inputs" "$native" "$ts" "$work/rpm-heldout" \
  --seeds 958237421 1548630719 --wind-speeds 5 14 --rpm-drivers --jobs 2
"$py" "$wm/evaluate_extrapolation.py" "$fast" "$work/rpm-heldout" \
  --rotor-comparison "$work/training" "$work/rotor-evidence" > "$work/rotor-summary.json"
```

下表使用 `wfrl-mac` 预编译 TurbSim 生成的风盒。在同一批原生轨迹上比较随附模型和按转速积分取样的排程模型，误差单位为 %。

| 90 m 风速 | 模型／取样 | 叶尖 NRMSE | 弯矩 NRMSE | 叶尖梯度误差 | 弯矩梯度误差 |
|---:|---|---:|---:|---:|---:|
| 5 m/s | 随附／固定 9 rpm | 8.509 | 9.036 | 10.934 | **90.697** |
| 5 m/s | 配对标定／转速积分 | 5.157 | 5.443 | 11.961 | **55.565** |
| 14 m/s | 随附／固定 9 rpm | **37.160** | **37.521** | **49.781** | **95.564** |
| 14 m/s | 配对标定／转速积分 | **17.953** | **18.426** | 17.753 | **40.837** |

相对原生方位，按转速积分的最大角度偏差在 5、14 m/s 分别为 0.00038°、0.00233°。5 m/s 的弯矩梯度仍超出 20%，14 m/s 只有叶尖梯度达标。同一批训练对和原生方位下，加转速平方降低了两个风速的两路预测误差，弯矩梯度误差分别增加 0.110、0.186 个百分点。每种风速仅有一个留出种子。[排程模型](examples/nrel5mw/rotor-schedule/blade1-rpm.wm) · [评分与来源摘要](examples/nrel5mw/rotor-schedule/comparison.json) · [5 m/s 逐点数据](examples/nrel5mw/rotor-schedule/s958237421.npz) · [14 m/s 逐点数据](examples/nrel5mw/rotor-schedule/s1548630719.npz) · [复算与计时](examples/nrel5mw/rotor-schedule/verification.json)

### 固定执行量的原生反演复核

固定动作的速度对照使用种子 137、零桨距、19.5 kN·m 恒定转矩和单个计算线程。两条路线共用健康参照、未知观测、初值及验收条件，要求经过原生复核的加权 RMS 残差降到初始值的 10% 以内。两次本机计时中，直接物理差分反演分别用时 65.21、65.90 s，残差比均为 0.78%。模型在线反演用时 0.165、0.175 s，加一次原生复核后分别为 21.83、21.98 s，残差比均为 3.93%。对应总加速为 2.987、2.998 倍，均略低于 3 倍目标。离线造样与标定单独计算。下列命令重新生成风盒并执行六次原生计算，其中两次用于两条路线共用的观测和健康参照。

```bash
python "$wm/benchmark_native.py" "$fast" "$(command -v turbsim)"
```

同一固定动作下，给第一支叶片施加 **−1.50% 刚度软化**，模型从叶尖位移和中段弯矩的健康差值反演得到 **−1.4579%**。两路 10 s 预测 NRMSE 为 2.12%、2.40%。按该估计重新运行原生物理仿真，加权 RMS 残差降至初始值的 **2.82%**。对照脚本接受 `--target-stiffness -0.015` 来复现该工况。

第一支叶片的 10 s 闭环结果覆盖四个风种子，跨种子的弯矩梯度精度和无健康参照的绝对反演仍限制刚度辨识。各叶之间的弱耦合梯度误差也更大。固定控制软化试验验证了有健康参照时估计等效刚度并原生回算的用法。完整尾流求解链的导数、多机交互、多区段定位、未知来流与控制偏差联合辨识、实机观测和长期健康演化各需单独建模验证。[误差与刚度信号的同窗比较](https://github.com/snode11/wind-farm-blender/blob/main/docs/development/blade-world-model/README.md#研究判断与优先问题)

## 反演区间

`uncertainty.py` 调用同一有界 Gauss–Newton 反演，在估计点计算刚度标准差和 90%、95% 区间。驱动与观测共用时间轴。绝对模式输入待测响应，差分模式输入逐时刻的“待测响应减健康响应”。观测表含 `Time` 和选用的模型通道，允许用 `NaN` 标记缺测。训练参考包需覆盖观测的启动时间窗，随附包覆盖 0–12 s。可用 `--initial-state` 指定与驱动首行对应的初态，两次模型推演共用该初态。

```bash
wm="$PWD/glue-codes/fast-farm/world_model"
fast="$PWD/install/bin/FAST.Farm"
model="$wm/examples/nrel5mw/blade1.wm"
python "$wm/uncertainty.py" infer "$fast" "$model" drivers.tsv observed.tsv
python "$wm/uncertainty.py" infer-delta "$fast" "$model" drivers.tsv observed-delta.tsv \
    --profile 9 --reference-drivers healthy-drivers.tsv
python "$wm/uncertainty.py" batch "$fast" "$model" cases.json --profile 9
python "$wm/uncertainty.py" synthetic "$fast" "$model" --seed 20261130 --trials 256
python "$wm/uncertainty.py" native "$fast" "$model" --heldout "${TMPDIR%/}/wfrl-fd-heldout"
```

`native` 默认读取参考包中的原生输出，`--heldout` 指定含 `sources.json` 和 `test/` 的独立提取目录。各命令向标准输出写 JSON。Python 中将 `world_model/` 加入导入路径后，可复用同一组训练残差计算多个区间。

```python
from uncertainty import TrainingData, WorldModel, infer_interval

model = WorldModel(fastfarm_path, model_path)
training = TrainingData.load(model)
result = infer_interval(model, training, "infer-delta", drivers_path, observations_path)
```

### 损失剖面与参照驱动

`--profile N`（Python 参数 `profile`）默认取 0，关闭剖面并沿用原有输出。取整数 N ≥ 2 时，在模型刚度上下界之间取含两端的 N 个等距点，加入估计点，按刚度排序并去重。`loss_profile.h` 和 `loss_profile.loss` 一一对应。损失是全部有效观测的归一化残差平方均值，按观测列名选取模型响应和对应的通道极差。差分模式按 Fortran 的运算顺序，先用预测减去观测差值，再减去相同待测驱动与初态下的零刚度变化预测。

输出剖面前，脚本在估计点核对 `|loss − final_loss| ≤ 1e-28 + 1e-10 × |final_loss|`，超出容差即报错。相对项容纳双精度平方和的累加次序差异，绝对项容纳近零残差的舍入误差（归一化 RMS 为 1e-14 时，平方损失为 1e-28）。反演未收敛时没有可核对的估计点，结果中不含剖面。

`grid_min_h` 给出等距网格上的最低损失位置，`profile_min_h` 给出包含估计点后的最低损失位置，并列时均取最小刚度。`monotone_toward` 按包含估计点的全部相邻区间计算。向下界或上界移动时，若损失始终不增且至少一次下降，分别返回 `"lower"` 或 `"upper"`；曲线有起伏或完全平坦时返回 `null`。

`--reference-drivers PATH`（Python 参数 `reference_drivers`）接收健康参照驱动 TSV。两张驱动表须有相同输入列名，时间轴逐行对齐（绝对容差 1e-9 秒）。`reference_driver_differences` 按列名给出全时窗的 RMS 差 `rms` 和最大绝对差 `max_abs`，单位与对应输入列相同。省略选项时结果中没有该字段。参照驱动仅用于计算差异，差分反演的两个模型分支都使用待测驱动。剖面形状与驱动差异均为诊断量，目前没有基于这些量的可信度阈值或自动拒报规则。

### 批量区间

`batch` 接收 JSON 数组，例如以下 `cases.json`。相对输入路径以清单所在目录为基准。每项可选 `start_h`、`initial_state`、`reference_drivers`、`profile` 和 `id`。清单项中的 `profile` 优先于命令行的 `--profile`。各项共享同一个模型和一次加载的训练数据；清单含 `infer-delta` 时加载配对训练数据，仅含 `infer` 时只加载健康训练数据。`--reference` 可指定共同的训练参考包。

```json
[
  {"id": "absolute", "mode": "infer", "drivers": "drivers.tsv", "observations": "observed.tsv"},
  {"id": "paired", "mode": "infer-delta", "drivers": "drivers.tsv", "observations": "observed-delta.tsv", "reference_drivers": "healthy-drivers.tsv"}
]
```

标准输出是按清单顺序排列的 JSON 数组，每项与相同参数的单次调用具有相同的结果字段和值。`id` 用于定位个案错误。

### 标准差与边界

对每个有效观测，用模型中的通道极差分别归一化“观测减拟合”残差和固定驱动的刚度灵敏度，记为 `e`、`j`。单参数 Gauss–Newton 曲率为 `H = Σ j²`。同一时刻的通道误差允许相关。设有效观测数为 `m`、通道有效数为 `n_c`，残差矩阵的每列取 `B_tc = e_tc / √n_c`，缺测处的残差和灵敏度置零。以 `C = m/(m−1) BᵀB` 估计零均值误差的通道协方差，扣除一个拟合参数的自由度。

时间相关采用各通道共用的 AR(1) 系数 `ρ`，由逐通道去均值后的相邻有效残差对估计。相邻数据不足时使用同窗训练残差估计，若仍不可辨识则按持续相关处理。令 `S(ρ) = Σₜᵤ ρ^|t−u| jₜᵀ C jᵤ`，残差贡献的刚度方差为 `Vᵣ = max(S(0), S(ρ)) / H²`。取较大值可避免因相关项抵消而夸大精度。输出的有效时刻数为有效时刻数乘以 `S(0) / max(S(0), S(ρ))`。在有区间的原生案例中，每条轨迹有 401 个时刻，折算后约为 1.92–10.59 个。

**绝对观测。** 对 `train/*/healthy` 中的六个工况，各自在健康驱动上计算原生响应减去模型健康响应，按通道极差归一化为 `a_g`。用待测估计点的灵敏度投影得到等效刚度偏移 `b_g = Σ(j a_g) / H`。模型方差取六个偏移的样本方差（分母 5），并输出投影均值。

**健康差分。** 每组的 `minus2`、`plus2` 分别与本组 `healthy` 配对。记训练端点为 `s = −0.02` 或 `+0.02`，待测与健康轨迹各自的实际驱动为 `u_s`、`u_0`。训练差值误差为

```text
E_g(s) = [y_native(s, u_s) − y_native(0, u_0)] − [ŷ(s, u_s) − ŷ(0, u_s)]
```

两条原生轨迹各自保留闭环执行量。两条模型轨迹都用待测驱动 `u_s`，与 `infer-delta` 一致。这样，反馈转矩和桨距差对响应的影响也计入 `E_g(s)`。六组训练对在 0–10 s 内的三叶来流逐点相同，待测与健康的最大绝对转矩差为 0.03630 kN·m，最大桨距差为 0.00633°。

按待测观测的时间窗、通道和有效掩码，取 `d_g = E_g(s) / 通道极差`，取该训练端点在固定 `u_s` 下的刚度灵敏度并按同一极差归一化为 `j_g`。等效刚度偏移为 `b_g = Σ(j_g d_g) / Σ(j_g²)`，相对增益误差为 `q_g = b_g / s`。用与待测估计值同号的一端，每个工况贡献一个增益。模型项为 `model_sd_h = |h估计| × c`，其中 `c = √(样本方差(q_g) + 均值(q_g)²)`。Fortran 点估计保留系统偏差，因此尺度同时计入均值和组间波动，样本方差按六个工况取分母 5。`model_gain_scale` 输出 `c`，`train_projection_mean_h` 输出 `h估计 × 均值(q_g)`。

对叶尖位移 `B1N049_TDxr` 和截面弯矩 `B1N025_MyL` 的完整 0–10 s 窗，六组归一化差值误差向量在正负端的余弦为 −0.972 至 −0.905，正端与负端的 RMS 比为 0.918–1.083。零扰动时同一健康轨迹与自身相减，差值误差为零。据此采用过零、正负端分别估计的一阶增益。这六个工况也用于 `blade1.wm` 的标定。训练只有一个非零绝对幅度，无法从这批数据检验 ±1% 或 ±1.5% 处的线性关系，也无法估计独立重复测量的噪声底。下表给出每次留出一个训练工况后的尺度范围。

| 训练端点 | 增益均值 | 增益样本标准差 | 模型增益尺度 c | 留一工况后的 c 范围 |
|---|---:|---:|---:|---:|
| −2% | +0.00469 | 0.01410 | 0.01486 | 0.00961–0.01654 |
| +2% | −0.00920 | 0.01400 | 0.01675 | 0.01249–0.01845 |

`sd_h = √(Vᵣ + model_sd_h²)` 表示截断前的局部 Laplace 标准差，两项按协方差为零合成。`h`、标准差和区间端点均用刚度变化率表示，`0.01` 对应 1 个百分点。在模型允许范围内采用均匀先验，对局部正态重新归一化，取含指定概率的最短区间。点估计触界时保留边界处的损失斜率，按局部二次近似的中心 `h + Σ(j e) / H` 计算单侧区间。`at_bound` 和 `bound` 描述点估计，`truncated90`、`truncated95` 表示相应区间的端点达到模型边界。未收敛返回 `did_not_converge`，估计值、触界标记及区间均为空。[SciPy 截断正态分布](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.truncnorm.html)

### 合成覆盖率

主模型为 `blade1.wm`。随机种子 20261130，每种模式 256 次，共用同一批均匀抽取的真值 `h ∈ [−0.02, 0.02]` 和从六组训练工况等概率抽取的健康驱动。模型生成叶尖位移 `B1N049_TDxr` 与截面弯矩 `B1N025_MyL` 的无噪声响应。窗口为 0–10 s、步长 0.025 s，共 401 点，初态和反演初值均为零。

绝对观测在模型响应上加健康绝对残差。健康差分在同一驱动的模型响应差上加 `(h/s) E_g(s)`，按合成真值选同号训练端点。每个连续块从六组中有放回抽一组，两通道共用该组和原启动时刻。训练健康残差从滞后 1 累加正的样本自相关至首次非正，将各组各通道的 `1 + 2Σρₖ` 取中位数并向上取整，得到共用块长 **20 点（0.50 s）**。同样计算负、正端差值误差的相关长度，分别为 21、22 点。误差估计和块长均只使用 `train/`。

| 观测模式 | 名义区间 | 覆盖／全部尝试 | 覆盖／已出区间 | 已出区间宽度中位数（百分点） |
|---|---:|---:|---:|---:|
| 健康差分 | 90% | 256/256（100%） | 256/256（100%） | 0.0625 |
| 健康差分 | 95% | 256/256（100%） | 256/256（100%） | 0.0745 |
| 绝对观测 | 90% | 247/256（96.48%） | 247/248（99.60%） | 3.4353 |
| 绝对观测 | 95% | 247/256（96.48%） | 247/248（99.60%） | 3.7056 |

健康差分 256 次均收敛，1 次点估计触界。绝对观测 8 次未收敛，已出区间的 248 次中有 52 次触界。按全部尝试计，未收敛算未覆盖。两种模式的 90% 经验覆盖率均超过 85%–95% 目标的上限，相应的 95% Wilson 蒙特卡洛区间分别为 98.52%–100%、93.45%–98.14%。这组结果衡量在同一训练误差库中抽块的覆盖表现。

按块换组会削弱贯穿整条轨迹的偏移。在每个训练端点固定该组灵敏度，用六组同号差值误差分别计算两种抽样方差。全窗选一组时，对整条轨迹的投影取方差。每 20 点独立选一组时，将各块投影的方差相加。两端各六个灵敏度下，分块抽样的投影标准差为整条抽样的 57.7%–62.9%。`blade1-gradsup.wm` 的区间覆盖率待验证。

### 原生轨迹逐例检验

以下比较使用存档的 NREL 5 MW 原生仿真输出，观测通道及 0–10 s 窗与合成检验一致。闭环工况的目标风速为 8 m/s、湍流强度 8%。种子 91、137 来自参考包，184721037、760391053 来自独立留出目录。固定控制软化工况使用种子 137、零桨距和 19.5 kN·m 恒定转矩。表中真值、估计和端点以 % 表示，标准差以百分点表示，覆盖判定使用未舍入端点。

| 健康差分工况 | 真值 | 估计 | 标准差 | 90% 区间 | 95% 区间 | 覆盖真值（90% / 95%） |
|---|---:|---:|---:|---|---|---|
| s91 | +1.50 | +1.4331 | 0.0374 | [+1.372, +1.495] | [+1.360, +1.506] | 否 / 是 |
| s91 | +1.00 | +0.9572 | 0.0323 | [+0.904, +1.010] | [+0.894, +1.020] | 是 / 是 |
| s91 | −1.00 | −0.9644 | 0.0260 | [−1.007, −0.922] | [−1.015, −0.913] | 是 / 是 |
| s137 | +1.50 | +1.4478 | 0.0286 | [+1.401, +1.495] | [+1.392, +1.504] | 否 / 是 |
| s137 | +1.00 | +0.9671 | 0.0187 | [+0.936, +0.998] | [+0.931, +1.004] | 否 / 是 |
| s137 | −1.00 | −0.9729 | 0.0196 | [−1.005, −0.941] | [−1.011, −0.935] | 是 / 是 |
| s137 固定控制 | −1.50 | −1.4579 | 0.0282 | [−1.504, −1.412] | [−1.513, −1.403] | 是 / 是 |
| s184721037 | +1.50 | +1.4773 | 0.0325 | [+1.424, +1.531] | [+1.414, +1.541] | 是 / 是 |
| s184721037 | +1.00 | +0.9868 | 0.0206 | [+0.953, +1.021] | [+0.946, +1.027] | 是 / 是 |
| s184721037 | −1.00 | −0.9930 | 0.0235 | [−1.032, −0.954] | [−1.039, −0.947] | 是 / 是 |
| s760391053 | +1.50 | +1.4615 | 0.0302 | [+1.412, +1.511] | [+1.402, +1.521] | 是 / 是 |
| s760391053 | +1.00 | +0.9762 | 0.0201 | [+0.943, +1.009] | [+0.937, +1.016] | 是 / 是 |
| s760391053 | −1.00 | −0.9826 | 0.0190 | [−1.014, −0.951] | [−1.020, −0.945] | 是 / 是 |

| FD 绝对观测工况 | 真值 | 估计及触界 | 标准差 | 90% 区间 | 95% 区间 | 覆盖真值（90% / 95%） |
|---|---:|---|---:|---|---|---|
| s184721037 | +1.50 | −2.0000 下界 | 10.291 | [−2.000, +1.549] | [−2.000, +1.772] | 是 / 是 |
| s184721037 | +1.00 | −2.0000 下界 | 10.431 | [−2.000, +1.547] | [−2.000, +1.771] | 是 / 是 |
| s184721037 | −1.00 | −2.0000 下界 | 11.097 | [−2.000, +1.540] | [−2.000, +1.768] | 是 / 是 |
| s760391053 | +1.50 | +1.4425 界内 | 9.124 | [−1.583, +2.000] | [−1.790, +2.000] | 是 / 是 |
| s760391053 | +1.00 | 未收敛 | — | — | — | 无区间 |
| s760391053 | −1.00 | −1.0046 界内 | 9.029 | [−2.000, +1.586] | [−2.000, +1.792] | 是 / 是 |

13 项健康差分反演均收敛且点估计在界内。模型项为 0.0143–0.0247 个百分点，残差项为 0.0093–0.0287 个百分点。90% 和 95% 区间的宽度中位数分别为 0.0856 和 0.1020 个百分点，所有区间均排除零。**90% 区间覆盖 10/13（76.92%），低于 85%。95% 区间覆盖 13/13。** 三个漏盖案例的点估计均低于正向真值。两个独立留出种子的六个差分案例在两个水平上均覆盖，每个种子的三例共用来流。

绝对观测的两个水平按全部尝试均覆盖 5/6，按已出区间均覆盖 5/5。种子 184721037 的三个真值均估在 −2% 下界，种子 760391053 的 +1% 案例未收敛。实机观测和独立健康参照测量的区间覆盖率待验证。

## 物理模型

模型文件首行为 `FASTFARM_PHYSICS_3` 时，同一组命令改用转子与叶片的物理方程。每叶取挥舞 1–3 阶和摆振 1–2 阶，三叶通过转子加速度耦合，并计入重力、离心力、科氏力、叶片自重的几何刚度和变桨速率。参数全部来自 BeamDyn 矩阵和机组输入文件，没有拟合系数。气动载荷有两种来源，由模型文件第二行决定：`aerodynamics given` 从驱动表读取，`aerodynamics blade_element` 由模型按来流、桨距和叶片运动计算。[方程与核验结果](../../../风电叶片健康项目申报/可微世界模型_物理主干改造方案.md) · [Fortran 实现](../src/FAST_Farm_WorldModel_Physics.f90)

**当前限制：**

- 自行计算载荷时，种子 73、91、137 通过开发响应门槛，结论仅限 8 m/s、零桨距、0–10 s 的 1 号叶片。当前模型**未作独立验收**。种子 301、302、303 的[独立验收](../../../风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#独立验收结果)只对来流和叶片速度取在叶片轴线的冻结版本 `010c4cad9` 有效。没有随附的物理模型文件，须用 `build_physics.py` 生成。
- 5、8、11、14、18 m/s 各一条 120 s 健康开发轨迹的[对照](../../../风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#多风速健康推演)全部完成。20–120 s 的叶尖挥舞、摆振和节点 25 弯矩误差，在给定原生方位角和转速时为原生标准差的 1.3%–7.0%，自由转子在 5–11 m/s 为 1.4%–8.7%，在 14、18 m/s 为 17.5%–23.9%。自由转子的方位误差在 120 s 时为 1.1°–19.4°，最早在 34.9 s（14 m/s）超过 5°。14 m/s 以上超过 10 s 的推演应给定实测方位角和转速，或定期用实测转子状态重置。叶尖挥舞的均值偏小 2–49 mm，随平均挥舞增大，原因未确定。这组结果不是独立验收，也没有检验刚度导数。
- 自行计算载荷时，`tangent` 给出的刚度导数随内部步长收敛，由 ±1%、±2% 刚度作有限差分的导数未通过步长减半检验。
- 启动首秒内，外段节点会换到另一支入流解，载荷随之跳变。`tangent` 和 `adjoint` 不包含切换时刻随刚度的移动，与细分步长后的有限差分相比，节点 25 弯矩在 0.05–10 s 相差 4.4%–8.7%，在 1–10 s 相差 1.4%–3.0%。种子 73 的刚度变化 0.1% 时已有节点切换，用中心差分核对导数时，刚度步长应不大于 10⁻⁴。
- 载荷由驱动表给出时，8 m/s 的种子 91 在 1–10 s 的健康叶尖挥舞误差为 14.7%，超过 10% 门槛。叶尖摆振的刚度导数误差为 31%–38%，不能用于摆振刚度反演。
- 给定转速时，发电机转速与功率在默认步长下未通过步长检验。三个种子在 1–10 s 的步长减半变化占原生误差的 25.7%–26.3%，要求小于 10%。自由转子的转速和功率通过该项检验。
- 给定原生载荷的自由转子，轴扭矩误差为原生标准差的 19%–29%，给定转速时为 0.92%–0.94%。用自由转子分析 2–4 Hz 的传动链振动时须计入该误差。

`build_physics.py` 读取机组的 `.fst` 输入和健康、±1% 刚度的 BeamDyn 矩阵，生成模型文件。截面数据重建的质量、刚度矩阵及刚度导数与 BeamDyn 矩阵相差超过 10⁻⁶ 时拒绝生成。`--stations` 选择 1 号叶片的输出节点，`--substeps` 为每个驱动区间的内部步数，默认 4。`--aerodynamics blade_element` 把气动节点、翼型极曲线和叶片截面数据一并写入模型文件，`--moment-station` 选择输出弯矩的节点，默认 25。叶片截面数据的长度由程序固定，长度不符的模型文件读入时报错，须重新生成。

```bash
matrices="$PWD/风电叶片健康项目申报/模态核验数据/停机模态复算.zip"
python "$wm/build_physics.py" path/to/turbine.fst "$matrices" "$work/rotor.wm"
```

传动链与叶片共用隐式中点步。`rotor` 行依次为齿轮比、发电机效率、三叶与轮毂的转动惯量。`shaft` 行依次为 ElastoDyn 的 `GenIner`（高速轴，kg·m²）、`DTTorSpr`（N·m/rad）、`DTTorDmp`（N·m·s/rad）。发电机惯量只进入发电机方程。

驱动表的列依次如下，区间内线性变化。自行计算载荷的模型不读气动载荷的各列，表中也不得出现：

| 列 | 含义 |
|---|---|
| `PitchB1_deg` 至 `PitchB3_deg` | 三叶桨距。桨距速率取区间斜率 |
| `GenTq_kNm` | 高速轴的发电机转矩 |
| `AeroTqB1_kNm` 至 `AeroTqB3_kNm` | 各叶气动载荷对转轴的力矩，按变形后的叶片计算，与 AeroDyn 的 `RtAeroMxh` 一致 |
| `AeroB1Mode1` 至 `AeroB3Mode5` | 各叶气动载荷在五个质量归一化模态上的投影，依次为挥舞 1、摆振 1、挥舞 2、挥舞 3、摆振 2，沿随桨距转动的叶根轴 |
| `Azimuth_deg`、`RotSpeed_rpm` | 可选，须同时给出。给出时转子按表运动，省略时由转矩积分 |

- **转速方式。** 自由转子由气动转矩、轴扭矩和叶片运动共同驱动。给定方位角和转速时，轴扭转角和发电机转速仍由模型积分，轴扭矩不改变给定的转子运动。两种方式都直接使用高速轴发电机转矩。
- **输出。** 1 号叶片所选节点和其余两叶叶尖的位移（m）、1 号叶片所选节点的速度（m/s）、轴扭转角 `ShaftTwist_rad`（rad）、高速轴转速 `GenSpeed`（rpm）、方位角 `Azimuth`（°）、转子转速 `RotSpeed`（rpm）和功率 `GenPwr`（kW）。叶片速度相对于随转子转动、不随桨距转动的坐标，沿叶根轴投影。功率等于效率乘以 `GenTq_kNm` 和发电机角速度（rad/s）。
- **初态。** 缺省为重力和离心力作用下的叶片静力平衡，叶片相对静止，不含气动载荷。轴扭转角为零，发电机转速为齿轮比乘以初始转子转速。给定转速时使用驱动表首行转速。
- **续算。** `state` 写出 `FASTFARM_PHYSICS_STATE_3`，下一行为方位角（rad）、转子角速度（rad/s）、轴扭转角（rad）、发电机角速度（rad/s），随后每叶两行，依次为五个模态的位移和速度。给定转子运动时，首行方位角对齐到与保存值相差不足半圈的值，转速取表中值，传动链状态从文件恢复。第 1 版缺少传动链数据，第 2 版缺少二阶摆振，两版的模型和状态文件读入时明确报错，须重新生成。
- **求导与反演。** `tangent` 和 `adjoint` 覆盖刚度、全部驱动列和初态。初态方向与状态格式相同。伴随文件首行为 `FASTFARM_PHYSICS_ADJOINT_3`，末尾按状态格式给出初态梯度。`infer`、`infer-delta` 估计 1 号叶片的刚度。`basis` 只适用于经验模型。

### 由来流计算气动载荷

模型在 AeroDyn 的 19 个节点上求解叶素动量方程，叶片扭转取准静态平衡，三叶通过桨盘平均来流相互耦合。来流取自 TurbSim 周期风盒的一个 y–z 截面，每条命令末尾用 `--wind` 指定：

```bash
python "$wm/build_physics.py" path/to/turbine.fst "$matrices" "$work/coupled.wm" --aerodynamics blade_element
python "$wm/nrel5mw_drivers.py" --wind-section wind.bts "$work/section" --duration 10 --x-range -14 5
"$fast" --world-model rollout "$work/coupled.wm" 0 "$work/pitch-torque.tsv" "$work/out.tsv" --wind "$work/section"
```

- **截面范围。** `--duration` 为仿真时长，`--x-range` 为叶片节点在流向上的范围（m），随风速和转速变化。18 m/s 的 120 s 算例中 1 号叶片到达 −14.0 m，宜留出余量。节点或时间超出截面时，命令指出叶片和节点后停止，不外推。驱动表的时间就是仿真时间，续算时须保留原值，用于选择来流。
- **3 s 偏移。** FAST.Farm 在第一个低分辨率步（0–3 s）提供 3–6 s 的风，截面默认按此读取。`--no-first-step-offset` 改用实际时间。
- **弯矩输出。** 1 号叶片节点 25 有两个截面弯矩通道（N·m），取同一分量。`B1N025_MyL` 按 BeamDyn 的节点求和计算，用于和原生的 `N025_MyL` 比较，带有同样的离散误差。`B1N025_MyPhys` 为节点外侧载荷的积分，是物理弯矩。[两者的差别](../../../风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#输出)。弯矩含加速度，桨距和转速的变化率取以该时刻结束的区间，表的首行取以它开始的区间。因此从状态文件续算时，若前后区间的变化率不同，首行弯矩与连续推演不同，其余各行一致。
- **与 AeroDyn 的差别。** 来流和叶片速度取在气动中心，与 AeroDyn 相同。该点的速度计入转子转动和变桨，不计弯曲和扭转自身的角速度。诱导因子和斜流修正采用 AeroDyn 的限幅。入流角的解落在 AeroDyn 搜索区间与零之间时，AeroDyn 判为无解，本模型仍求出该解。切向来流不大于零或仍无解时命令停止。
- **桨距范围。** 叶素动量方程的载荷在失速附近和轴向来流过零时有跳变，隐式步在跳变处可能没有解，命令以 `equations of motion not converged` 停止。种子 73、91、137 的恒桨距起动 10 s 检验中，−2.5° 至 4° 的测试角度均完成，−3° 至 −6° 有部分算例停止，4° 以上的恒桨距起动未检验。初始桨距 8.6° 和 14.8° 的两条闭环健康推演在 5.5°–16.0° 的桨距范围内完成 120 s。来流取在叶片轴线的冻结版本在种子 301、给定 12 rpm 时，−2.5° 和 −2° 也会中止，见[诊断量](../../../风电叶片健康项目申报/可微世界模型_物理主干改造方案.md#独立样本的诊断量)。

## 从源码构建

从 OpenFAST v3.5.3 源码根目录启用 `BUILD_FASTFARM`。GNU 编译器需保持 IEEE NaN 检查有效，可使用下列配置。安装目录由 `CMAKE_INSTALL_PREFIX` 指定。本机使用 Apple silicon、GCC 16.2 和 Accelerate。复现该配置时在 `cmake -S` 前指定 `CC=gcc-16 CXX=g++-16 FC=gfortran`，并追加 `-DBLA_VENDOR=Apple -DFASTFARM_CONSERVATIVE_GNU_ARM64=ON`。该选项仅调整三处原生风场耦合代码的优化级别和指令调度。

```bash
build_root=$(mktemp -d)
cmake -S . -B "$build_root/build" -DBUILD_FASTFARM=ON -DOPENMP=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_SKIP_INSTALL_RPATH=ON \
  -DCMAKE_Fortran_FLAGS_RELEASE="-O2 -fno-fast-math -DNDEBUG" -DCMAKE_INSTALL_PREFIX="$build_root/install"
cmake --build "$build_root/build" --target FAST.Farm --parallel
cmake --install "$build_root/build/glue-codes/fast-farm"
fast="$build_root/install/bin/FAST.Farm"
```
