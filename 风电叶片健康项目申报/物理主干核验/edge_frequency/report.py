"""Write the report from computed values. All sums use unrounded numbers."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
GROUP={'truncation':'五模态截断','extension':'轴向预伸长的切线项','prestress':'张力分布、剪切与伸长后的离心力臂','bent':'弯曲平衡、截面转动与周期响应净额¹','integration':'两种积分方法的净差','unexplained':'未解释余量'}
LABEL={
'modes':'高阶动态自由度，5 → 30',
'mode10':'其中仅第 10 阶轴向模态',
'pair':'其中仅摆振 1 与第 10 阶的科氏耦合²',
'pressure':'有限元轴力分布替代外侧梯形张力',
'shear':'初应力作用中的横剪修正',
'stretch':'轴向预伸长，保持初应力',
'lever':'伸长改变离心力臂',
'rotary':'旋转项的截面转动惯量，定构形',
'rotary_total':'转动惯量，含力偶与平衡响应³',
'precone_static':'离心预锥横向静挠曲',
'gravity_static':'重力横向静挠曲',
'precone_forcing':'预锥横载，含两端各自的周期响应',
'gravity_forcing':'重力横载，含两端各自的周期响应',
'precone_excess':'预锥横载，替换模型已有响应后的净影响',
'gravity_excess':'重力横载，替换模型已有响应后的净影响',
'gravity_variable':'轴向重力刚度，仅周期部分',
'gravity_axial':'轴向重力刚度，均值与周期项一起',
'curvature':'非线性弯曲曲率',
'section_spin':'截面扭转使弯曲刚度转向',
'dynamic_equilibrium':'周期运动替代逐方位静平衡',
'extension_torsion':'拉扭刚度耦合',
'torsion_dynamics':'准静态扭转之外的动态自由度'}
PATH={'five':'五模态，含曲率与准静态扭转','drop_wm_spin':'扣除模型截面自旋对弯曲的影响','drop_wm_curve':'扣除模型的剩余曲率修正',
'modes':'补齐停机谱基','damping_axes':'阻尼采用梁的初始材料轴','pressure':'换成有限元平衡轴力','shear':'计入初应力的剪切项',
'stretch':'保持轴力，加入预伸长切线','lever':'离心载荷取伸长后的力臂','precone':'加入预锥离心横载并求静平衡',
'gravity':'加入重力横载并求静平衡','rotary':'加入截面旋转惯性并重求静平衡','periodic':'围绕周期解求扰动极点'}
def write(r):
    s=r['identification']
    t=r['time']
    v=r['validation']
    lin=r['linear']
    p=r['prediction']
    d=r['budget']
    c=d['controls']
    a=d['paired']
    fit=s['windows']['0-120']
    x=r['inputs']
    z=v['rotating_11']
    st=v['parked_5']
    ax=c['axial_check']
    con=c['convergence']
    sy=s['synthetic']
    kc=lin['key_mode']
    rs=c['running_summary']
    j=c['schur']
    lines=[]
    def emit(x=''):
        if lines and not x.startswith('|'): lines.append('\n')
        lines.append(x.strip()+'\n')
    emit(f"""# 一阶摆振频率偏差的离线分解

**{r['verdict']}。** 近零空气密度算例中，16 子步模型的一阶摆振频率比原生高 **{p['measured_gap_mHz']:.6f} mHz**。五模态截断和预伸长切线是两项主要来源。沿下列分解顺序，两项合计 {p['main_mHz']:.6f} mHz，占 {p['main_pct']:.2f}%。截断几乎都来自第 {kc['mode']} 阶轴向模态通过科氏项对一阶摆振的反馈。两边阻尼比接近，不足以排除这两种频移。

适用范围为近零空气密度的健康叶片，规定转子 {x['rotor_rpm']} rpm、三叶桨距 {x['pitch_deg']}°、预锥 {x['precone_deg']}°、轴倾角 {x['tilt_deg']}°、{x['wind_mps']} m/s、密度 {x['density_kg_m3']:.6g} kg/m³。离线结构方程忽略微小气动力。按 [固定判据](criteria.md) 诊断，该结论不外推到有气动的闭环或独立验收。

## 频差分解与预测

下表按“模型减原生”记正负。分母用两条轨迹的未舍入全窗频差，含残差合计为 100%。这是同一条连续替换路径，各项可以相加。

| 来源 | 贡献 mHz | 占频差 |
|---|---:|---:|""")
    for key,row in p['groups'].items():
        emit(f"| {GROUP[key]} | {row['mHz']:+.6f} | {row['percent']:.2f}% |")
    emit(f"""
¹ 净额先扣除模型已有的曲率和截面自旋，再加入几何精确梁的完整弯曲平衡、截面惯性、周期响应以及微小的阻尼轴差异。顺序影响单项分配。下文给出拆分和反向对照。

从模型轨迹识别的频率 {fit['16']['f_hz']:.10f} Hz 出发，加上结构修正 {p['structure_correction_mHz']:+.6f} mHz 和积分修正 {p['time_correction_mHz']:+.6f} mHz，**预测原生 {p['predicted_hz']:.10f} Hz**。对判据取值 {p['criterion_target_hz']:.6f} Hz 的误差为 {p['error_to_target_mHz']:+.6f} mHz，对复算的 {fit['native']['f_hz']:.10f} Hz 为 {p['error_to_refit_mHz']:+.6f} mHz。预测不使用原生频率或阻尼来拟合任何修正。两种余量的差别来自目标值的保留位数。

独立检验绝对值时，直接给完整参照施加积分频移为 {p['direct_hz']:.10f} Hz，对判据取值 {p['direct_error_mHz']:+.6f} mHz。五模态周期极点加中点频移为 {p['model_predicted_hz']:.10f} Hz，对 16 步轨迹 {p['model_vs_fit_mHz']:+.6f} mHz。周期稳态小扰动极点与有限振幅启动轨迹的拟合值存在口径差异。残余小于跨窗频差极差，不能凭该余量区分启动瞬态、周期边带、微量气动力或旋转中积分误差。

## 双向单项试验

左列是单独加入后减加入前，右列是去掉后减去掉前，单位 mHz。方向一致的作用在原始两列中符号相反。对模型已含项，左列从单独关闭该项的五模态算到开启，避免加两遍。主要来源按两边绝对值均 ≥0.10 且物理方向一致判定。表中分项、合计和交互对照有重叠，不能相加。未舍入的四个端点在 [results.json](results.json) 的 `budget.paired`。所有差值由 [budget.py](budget.py) 调用 [periodic.py](periodic.py)、[beam.py](beam.py) 和 [reduced.py](reduced.py) 计算。

| 试验 | 加到五模态 | 从完整参照去掉 | 主要来源 |
|---|---:|---:|---|""")
    for key,row in a.items():
        major=('截断内项' if key in ('pair','mode10') else '是') if row['major'] else '否'
        emit(f"| {LABEL[key]} | {row['add_mHz']:+.6f} | {row['remove_mHz']:+.6f} | {major} |")
    emit(f"""
² 科氏配对需要轴向坐标。左列在五模态补齐的空间只切换这一对反对称元素，另列只增加第 10 阶的直接结果。右列在含准静态随动的坐标切断对应科氏块。若在原始未随动坐标直接删去该块，结果为 {1000*(c['pair_removed_ref_hz']-c['reference']['fd_hz']):+.6f} mHz，会同时影响静挠曲相关的耦合。两种定义均指向同一来源。

³ 定构形试验只切换截面旋转产生的陀螺项和离心力偶的增量，保留弹性加速度质量。合并试验的五模态端还包括原有扭转方程里的惯性力偶，参照端关闭该力偶后重求平衡。两行都没有去掉已在停机质量中的转动惯量。

### 单项试验怎样隔离

- **模态与静态随动。** 低阶端给线性模型补齐动力坐标，保留原五模态的弯扭增量，用质量对偶把该增量映回节点。参照端对轴向和扭转块求静力跟随量 −Kₕₕ⁻¹Kₕₗ，变换中包括一阶、二阶时间导数，再删高阶动态坐标。全维变换前后的差为 {c['lift_error_mHz']:+.2e} mHz。缩回五个自由振动坐标得 {c['reduced_ref_hz']:.9f} Hz。如果用停机振型直接锁死所有轴向位移和扭转，得到 {c['plain_five_hz']:.9f} Hz，混入人为约束。纯线性对照和仅切断科氏对均不依赖该直接锁死试验。
- **初应力与伸长。** 在相同轴向重力和转速下先解直梁有限元轴向平衡。用离散轴力 N=EAε 取代外侧梯形累计值，再将张力乘中心线斜率平方改为斜率平方减横剪平方。五模态端比较轴力不变时的伸长切线与零伸长切线。参照端保持平衡轴力、静转角和刚度，在线性化的切向量及虚功力臂里扣去 εd，d 为第三截面轴。伸长对离心力臂的反馈另列。张力分布、剪切、力臂的反向试验扣除同一离散修正块。
- **静挠曲。** 固定预锥角与旋转轴，只切换基准半径上的横向离心载荷，或只切换横向重力，保留轴向重力和自旋软化。左列把相应单载荷的静平衡切线增量投影到五模态，右列在完整静平衡族中只去该横载并重求解。两列均用周期系数求极点。另列真实周期解中切换载荷的结果，以及用梁的对应切线变化替换模型原有变化的净额。三种口径不能并计。
- **重力刚度。** 五模态切换 g_z K_w 的变化部分或全部，横载保留。参照相应以 g_z 的周平均或零代替瞬时值，并重求周期运动。方位 0°、180° 的冻结频率相差 {c['gravity_extrema']['span_mHz']:.6f} mHz，不能把这个范围当作净频移或识别误差。
- **曲率和扭转。** 分开控制固定截面自旋时的非线性弯曲能、弯曲主轴随截面自旋转动、轴向应变与扭转的耦合、扭转动态自由度。几何精确梁以截面轴 d 的横向分量和展向导数扣除与模型同定义的额外曲率虚功，保留其余应力。去自旋时只使弯曲刚度方向随最短弯转，保留预扭和扭转方程。动态扭转试验在静态随动之外释放或锁定扭转惯性坐标。
- **周期背景。** 逐方位求静平衡所得的时变切线与真正周期轨道上的切线分别求极点。两者的差只计一次。开关为离线诊断用的受控改项，不代表已实现的模型。

## 可加的计算路径

符号在本表中为后一步减前一步。所有步骤都保留轴向重力的方位变化。将模型已有弯扭项先扣除后，几何精确梁的弯扭作用随静平衡一起恢复。

| 结构计算 | 阻尼振动频率 Hz | 增量 mHz |
|---|---:|---:|""")
    for row in d['path']:
        emit(f"| {PATH[row['name']]} | {row['hz']:.10f} | {row['shift_mHz']:+.7f} |")
    emit(f"""
交换静载顺序时，重力先加为 {c['alternative_static_order_mHz']['gravity_first']:+.6f} mHz，预锥后加为 {c['alternative_static_order_mHz']['cone_last']:+.6f} mHz。两种顺序总量一致。这里的顺序差和两端开关的差异是交互，均未再计为独立来源。

## 为什么是第 {kc['mode']} 阶

[独立谱计算](spectrum.py) 只复用输入及矩阵解析器，按 Legendre 插值独立装配旋转和张力。用 [物理方程](../../../glue-codes/fast-farm/src/FAST_Farm_WorldModel_Physics.f90) 的 `pitched` 与 `blade_terms` 定号。正桨距将轴分量变换为 (cosβ cosγ, sinβ cosγ, sinγ)，在本例为 ({', '.join(f'{v:.8f}' for v in lin['axis'])})，桨距反号时五模态为 {lin['other_pitch_sign_hz']:.9f} Hz。与算例的[模型文件结构部分](case/model_structure.txt)按振型顺序和符号核对，K₀、C₀、K_T、K_w 及九个惯性块的最大相对峰值差为 {max(c['model_source_check'].values()):.2e}。

不含重力、阻尼和静挠曲时，停机五模态与全维分别为 {lin['parked_five_hz']:.10f}、{lin['parked_all_hz']:.10f} Hz。旋转后分别为 {lin['five_hz']:.10f}、{lin['all_hz']:.10f} Hz，补齐后的变化 {lin['all_minus_five_mHz']:+.6f} mHz。去掉科氏项后变为 {lin['no_gyro_five_hz']:.10f}、{lin['no_gyro_all_hz']:.10f} Hz，差仅 {1000*(lin['no_gyro_five_hz']-lin['no_gyro_all_hz']):.6f} mHz。

| 停机序号 | 该阶 Hz | 加至该阶的摆振 Hz | 该步增量 mHz | 轴向动能 % | 扭转动能 % |
|---:|---:|---:|---:|---:|---:|""")
    for row in lin['rows'][3:13]:
        emit(f"| {row['mode']} | {row['parked_hz']:.7f} | {row['hz']:.10f} | {row['increment_mHz']:+.8f} | {row['axial_pct']:.6f} | {row['torsion_pct']:.6f} |")
    emit(f"""
序号按停机频率升序，世界模型存储的第 4、5 列顺序与此不同。全序列在 `linear.rows`。第 {kc['mode']} 阶停机 {kc['parked_hz']:.9f} Hz，按各坐标的 φᵢ(Mφ)ᵢ 求和，轴向 {kc['axial_pct']:.8f}%，扭转 {kc['torsion_pct']:.3e}%，横向 {kc['transverse_pct']:.3e}%（含两弯曲转角），后两者仅为浮点噪声。质量归一化的 |G₂,₁₀| 为 {abs(kc['g_edge_per_s']):.7f} s⁻¹，G=2∫μΦᵀ[Ωa]×Φ ds。其主要分量为绕 x 的旋转使摆振 y 速度驱动 z 轴向运动，并经反向科氏力作用回摆振。消去轴向坐标后低频端的有效质量增加，频率下降。无重力、无阻尼的全维线性计算中只断开这对元素，频率回升 {lin['key_pair_recovery_mHz']:.6f} mHz。

## 预伸长为何使频率降低

五模态已有离心张力刚化。轴向静伸长还改变了横剪与截面转角的关系。记 D 为中心线位移导数算子，P 为 z 轴叉乘截面转角的算子，H=D+P，S 为平动截面刚度。直梁在应变 ε 下，横剪增量由 H 变为 H+εP。保持轴力 N 时，刚度增量包含

$$
\\int [\\varepsilon(H^T S P + P^T S H)+\\varepsilon^2 P^T S P-N\\varepsilon P^T P]\\,ds
$$

另含拉扭刚度。逐项加到五模态时，交叉项、二次项、应力力臂项和纯拉扭项分别为 {', '.join(f'{y:+.7f}' for y in ax['cross_quadratic_stress_et_mHz'])} mHz。主要降频来自交叉项。显式展开与残差复步求导的刚度相对峰值差为 {ax['relative_K_residual']:.2e}。仅刚度项为 {ax['K_only_mHz']:+.7f} mHz，开关表还包含阻尼几何变化。轴向伸长与第 10 阶轴向振动分别改变刚度和动态惯性，不能合称同一模态误差。
""")
    emit(f"""
## 离线参照和两项检验

[beam.py](beam.py) 在同一固根谱单元上重建 BeamDyn 离散弱式。叶根固定，几何多项式最高六次，使用相对根部的 Wiener–Milenković 转动插值、梯形积分及截面刚度与质量。平衡残差含截面内力、力矩、内力与变形切线的叉积、拉扭项、重力、离心力和截面惯性力偶。对残差复步求导，以转动切线张量的逆把参数增量换为空间小转角，速度项包含材料阻尼、平动科氏项及截面惯量。仅使用本叶片截面质量、刚度在材料轴下为对角矩阵的情况。

| 检验 | 离线 Hz | 对照 Hz | 离线减对照 mHz | 判定 |
|---|---:|---:|---:|---|
| a · 5 阶停机，固根摆振 | {st['rebuilt_hz'][1]:.11f} | {st['archive_hz'][1]:.11f} | {st['edge_delta_mHz']:+.3e} | 通过 |
| b · 11 阶，零桨距零重力，自然频率 | {z['fn_hz']:.10f} | {z['archive_fn_hz']:.6f} | {z['fn_hz_error_mHz']:+.6f} | 通过 |

- a 使用 {st['stations']} 个积分点，重建 K、M 的峰值相对差为 {st['K_rel_peak']:.2e}、{st['M_rel_peak']:.2e}，全部固根频率的最大相对差为 {st['max_relative_freq_error']:.2e}。归档取自 [停机模态复算.zip](../../模态核验数据/停机模态复算.zip) 的 `single/5/healthy.sum.yaml`。
- b 使用 {v['parked_11']['stations']} 个积分点、加密系数 {v['parked_11']['refinement']}。与 [转动自由振动核对](https://github.com/snode11/wind-farm-blender/blob/bf731ad77bec32c1ff6653a875e11a6b1973d081/docs/development/blade-world-model/%E8%BD%AC%E5%8A%A8%E8%87%AA%E7%94%B1%E6%8C%AF%E5%8A%A8%E6%A0%B8%E5%AF%B9.md) 的全窗 ERA 自然频率比较，直接用连续自然频率判断。无材料阻尼为 {z['undamped_hz']:.9f} Hz。另按归档的 0.0025 s、ρ∞=0.8 估算后为 {z['alpha_fn_hz']:.9f} Hz，相差 {z['alpha_fn_hz_error_mHz']:+.6f} mHz。未用其他网格的升频差来校正本工况。
- 5 阶目标工况无重力静平衡，叶尖 x/y/z 为 {', '.join(f'{y*1000:.5f}' for y in c['no_g']['tip_m'])} mm，轴向应变积分为 {1000*c['no_g']['stretch_integral_m']:.5f} mm，阻尼振动频率 {c['no_g']['fd_hz']:.10f} Hz。含重力、0° 时，叶尖 x/y/z 为 {', '.join(f'{y*1000:.5f}' for y in c['static0']['tip_m'])} mm，与原生轨迹首行的 y 差 {c['axis_zero_tip_y_difference_mm']:+.3e} mm。静平衡最大力与力矩残差分别为 {c['static0']['max_force_residual_N']:.2e} N、{c['static0']['max_moment_residual_Nm']:.2e} N·m。
- [periodic.py](periodic.py) 用整周 {len(c['phase_deg'])} 个等距方位解周期平衡，对扰动 exp(λt)p(t) 作 Fourier 配点，沿一阶摆振分支求极点，以 Im λ/(2π) 对照时域识别值。五模态和完整参照分别为 {c['model']['fd_hz']:.10f}、{c['reference']['fd_hz']:.10f} Hz。完整参照扰动相对残差 {c['reference']['relative_residual']:.2e}。改用 7、15 点后，结构修正分别改变 {con['7']['correction_delta_mHz']:+.3e}、{con['15']['correction_delta_mHz']:+.3e} mHz。逐方位静解与周期解分列在 `budget.controls`。完整参照用的是周期解，不把某个方位的冻结频率当时域频率。

### 原生算例输出的矩阵

[BeamDyn.f90](../../../modules/beamdyn/src/BeamDyn.f90) 在初始加速度求解后调用 `BD_GenerateDynamicElementGA2` 并写 `BD_WriteMassStiff`。这里的 K_BD 是带运行状态的动态切线，单独 K、M 缺少速度项与旋转基运动学。[该算例](case/running_matrices.yaml)的 K 非对称度 max|K−Kᵀ|/max|K| 为 {rs['K_relative_asymmetry']:.6g}。强行按对称解的下三角、上三角读入会分别得到 {rs['symmetric_solver_hz']:.9f} 和 {rs['upper_triangle_hz']:.9f} Hz，保留非对称性但仍只用 K、M 时为 {rs['ordinary_eig_hz']:.9f} Hz。这解释了为什么不能用 {rs['symmetric_solver_hz']:.5f} Hz 代表停机或旋转极点。没有将差值逐元素归因或用于预测。

## 识别与时间离散

[signals.py](signals.py) 使用 [fit.py](fit.py)，读取 [tip_edge.npz](tip_edge.npz) 中近零空气密度的健康叶尖摆振。常数和 1P–6P 与挥舞、摆振两条衰减正弦联合拟合。下表均为 f_d，不用 f_n。时间窗含两端。

| 窗口 s | 原生 Hz | 16 步 Hz | 差 mHz |
|---|---:|---:|---:|""")
    for name,q in s['windows'].items():
        emit(f"| {name} | {q['native']['f_hz']:.10f} | {q['16']['f_hz']:.10f} | {q['gap_mHz']:.6f} |")
    emit(f"""
原生、16 步与配对差值的极差分别为 {s['ranges']['native']['width_mHz']:.6f}、{s['ranges']['16']['width_mHz']:.6f}、{s['ranges']['gap_mHz']['width_mHz']:.6f} mHz。配对范围为 {s['ranges']['gap_mHz']['min_mHz']:.6f} 至 {s['ranges']['gap_mHz']['max_mHz']:.6f} mHz。极差只描述窗口敏感性。实际全窗的 1P 振幅分别为 {fit['native']['oneP_amp_m']:.6f}、{fit['16']['oneP_amp_m']:.6f} m。

合成信号的已知摆振 f_d={sy['f_hz']} Hz、ζ={sy['zeta']*100:.4f}%，含模拟重力的 {sy['oneP_m']} m 一转一次分量、2P、常数和衰减挥舞。跨窗最大频率误差 {sy['max_error_mHz']:.3e} mHz，阻尼比最大绝对误差 {sy['max_abs_zeta_error']:.3e}。这是无噪声、与拟合式同族的算法核对，实际识别的不确定性仍按上表处理。

| 方法 | 轨迹 f_d Hz | 阻尼比 % | 1.1 Hz 无阻尼频移 mHz | 按轨迹频率与阻尼估算 mHz | 去离散后 Hz |
|---|---:|---:|---:|---:|---:|""")
    for key in ('native','4','8','16'):
        name='原生广义 α' if key=='native' else f'中点 {key} 步'
        emit(f"| {name} | {fit[key]['f_hz']:.10f} | {fit[key]['zeta']*100:.7f} | {t['undamped_1p1_mHz'][key]:+.6f} | {t['at_fit_mHz'][key]:+.6f} | {t['continuous_hz'][key]:.10f} |")
    emit(f"""
原生按 0.00125 s、ρ∞=0 的广义 α 法构造位移、速度、算法加速度的三状态放大矩阵，对振荡根取对数。中点法按 Δt={x['driver_dt']}/子步数，用 log[(1+λΔt/2)/(1−λΔt/2)]/Δt。4、8 步相对 16 步的轨迹频差为 {t['measured_vs16_mHz']['4']:+.6f}、{t['measured_vs16_mHz']['8']:+.6f} mHz，公式给出 {t['predicted_vs16_mHz']['4']:+.6f}、{t['predicted_vs16_mHz']['8']:+.6f} mHz。两边都降频，原生的降幅较大。预测使用各自离线极点计算积分修正。它是单振子估算，不能完全覆盖旋转基、边带与模块耦合积分误差。

## 修改建议及适用限制

最小候选是保留五个动态坐标，在固定转速与桨距下对第 10 阶轴向自由度做低频消元。记 g=Gₗₐ，加入有效质量 ggᵀ/Kₐₐ，归一化摆振对角元增加 {j['M22']:.8f}，本离线切线试算频移 {j['shift_mHz']:+.6f} mHz。若需同时处理第二主因，可在矩阵生成时求离散轴向平衡并投影预伸长、剪切与张力修正，不以常数偏频标定。二者合用的本工况离线频移为 {j['with_preload_terms_mHz']:+.6f} mHz。该试算仅覆盖部分梁效应，新模型需另行验证。另一种做法是显式增加该轴向坐标，需要修改状态与接口。

变速与变桨时质量修正依赖转速、桨距和刚度，须同步考虑转子反作用、切线、伴随及初态。需要重新核验摆振幅相、刚度导数、挥舞、弯矩、转子与功率、步长和长时稳定性。当前气动中心版本的 401–403 以及 5005、5008、5011、5014、5018 的独立结论只覆盖各自版本和条件。301–303 属于轴线冻结版本。原有证据不改写也不自动转用于新模型，独立复验须用未用过的种子。多风速验收本就未判定叶尖摆振刚度导数。参见 [物理主干说明](../../可微世界模型_物理主干改造方案.md#一阶摆振频率偏差)。

## 复算入口

从仓库根目录运行。只需本目录的文件、[停机模态复算.zip](../../模态核验数据/停机模态复算.zip) 和 [build_physics.py](../../../glue-codes/fast-farm/world_model/build_physics.py) 所在目录的脚本，不调用仿真程序。输出为本目录下的 [results.json](results.json) 和本报告。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python 风电叶片健康项目申报/物理主干核验/edge_frequency/run.py
```

[run.py](run.py) 汇总识别、积分、线性谱及两项检验，检验通过才进入归因和预测。[report.py](report.py) 由未舍入输出生成本文。所用方程对应 [build_physics.py](../../../glue-codes/fast-farm/world_model/build_physics.py)、[Physics](../../../glue-codes/fast-farm/src/FAST_Farm_WorldModel_Physics.f90)、[Blade](../../../glue-codes/fast-farm/src/FAST_Farm_WorldModel_Blade.f90) 及 [BeamDyn](../../../modules/beamdyn/src/BeamDyn.f90) 的局部源码。""")
    (D/'report.md').write_text(''.join(lines))
if __name__=='__main__':
    write(json.loads((D/'results.json').read_text()))
