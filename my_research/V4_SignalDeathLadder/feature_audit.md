# V4 Signal Death Ladder — 源码与指标审计

## Stage 3 锁定空间 F3

- `V4_ProbeF_FewShotCKM/spatial.py::read_recording`：信号轴 `[3,114,10]` 转成 `[packet,antenna,tone]`；每子载波填非有限幅值并截零，非有限相位失效为零。窗口中心 `10*TARGET_FRAMES+5`，±15 包，共 31 包。未使用历史 lag 补偿、外部同步缓存或跨录像统计。
- `spatial.py::spatial`：每包除以三天线 × 114 子载波总 L2；移除按包共同幅值增益，非逐样本 InstanceNorm，也不是从幅值逐包减均值。天线相对强度在中间张量保留，但 F3 不显式保留天线功率或幅值比（幅值比属于历史 F1）。F3 对每个天线对 CIR 和每个天线的频率自相关形状再分别归一；不能恢复绝对功率。
- `F3` 的 96 维是 3 对共轭频率响应 IFFT 的非相干功率边缘各 16 taps，`log1p`；72 维是 3 天线去子载波均值的功率自相关前 24 taps。它保存延迟谱与形状，不保留完整未压缩 3×3 复协方差实虚部/符号相位；CIR 不是绝对 ToF。此处在子载波轴变换，没有 0.89 Hz 多普勒上界；31 包池化会消除窗口内时间顺序。
- `V4_Stage2B_CleanComplexTF_ProtoAudit/guard_and_io.py::load_history` 把段均值广播后与帧级 F3 拼接成 336 维。这里 F7 为**段级** 168 维 F3 均值；池化后再拼广播均值等于重复同一向量，不冒称 336 维逐帧 CKM。独立复刻 `raw_and_features.py::f7_windows` 与源函数逐维比较。

## ours_v2 的 5×24×50 原生时频支路

- 路径：`SpecCNNProtoProbe/run_probe.py::read_spec/spectrogram` → `TimeFreqProtoProbe/run_probe.py::raw_read` → `DopplerPhysicalAudit/audit.py::frame_signals`。原始 CSIamp 仅填补非有限值、截非负；不做逐录像幅值归一化，也不逐包减 3×114 均值。共轭乘积使用原始幅值与相位。FFT 前**按链路、按 128 包窗口去时间均值**，抛弃静态 DC，保留受幅值尺度影响的动态功率；不是完全幅值尺度不变。
- 5 通道为单链路复 CSI `H` 的 folded power 均值/标准差、跨天线共轭 `C` 的 folded power 均值/标准差、CSIamp 动态谱均值。先正负频率合并，再跨链路聚合并 `log1p`。没有显式静态绝对功率、天线比例或完整 3×3 有符号复协方差。以 100 Hz 计，128 点首个非 DC bin **0.78125 Hz**，覆盖到 **50 Hz**，没有在 0.89 Hz 上方截断；折叠同时丢弃多普勒方向。TF105 另为 105 维统计支路，不等于 5 通道。
- `FreqTimeSpecNet/train.py::fit` / `GeoProtoFreqTime/train.py::fit` 用训练段、跨时间 fit 的通道×频带标准化，不在 held clip 上 fit。`GlobalAuditAndRootFix/verify_phys_root_router.py` 对齐验证同一 `TARGET_FRAMES`；谱窗口均匀铺满录像，不存在将 50 个谱窗当作严格的骨盆逐帧配对，当前支路无固定 −3/−4 帧平移。

## 原生 MetaFi++ 阳性对照

- 原论文的本地 `MetaFi++/paper_extract.txt` 和 `official_code/test.py` 使用 **二维 PCK**（代码函数名为 `compute_pck_pckh`），不是 Abs/Rel/PA MPJPE。`official_code/train.py::Mydata.__getitem__` 读取原始幅值，逐包按有限值均值补洞后逐帧 min-max；相位虽也读取但不作为该 CSI 输入。本包装的通用原始清洗改按子载波跨天线/包的中位数补幅值、负幅截零，再按同样的逐帧全域 min-max；本地 `MetaFi++/my_work/reproduce_metafi_pp.py::_pose_metrics` 是 MM-Fi 3D 适配，记录未对齐绝对 MPJPE 与 PA-MPJPE，不等同于原论文。
- 本次只读导入 `MetaFi++/my_work/models/mynetwork.py::posenet/weights_init` 的现有 MM-Fi 适配。网络保留原 `BatchNorm1d/2d` 与 `[B,1,3,114,10]` 幅值输入；`ChannelTrans.py::ChannelTransformer` 所用的注意力子层原本已有 `InstanceNorm2d`（原仓库 `official_code/models/ChannelTrans.py` 亦同）；保持原样，没有新增逐样本输入标准化。按 `BaselineLOROBenchmark/recipes.py` 的本地配方：SGD momentum=0.9、lr=0.001 线性衰减、MSE、batch 32、CUDA FP16 AMP、每训练段 64 个代表帧；评估统一 50 帧。直接从 MAT 构建输入，不读原仓库缓存或 E04 依赖。

## 不可混淆的比较

- 阶梯各格是诊断性预测，不是对物理可观测性的数学上限证明。Rung 3 是同人同房随机段切分的正对照，不是 LORO；同房动作 probe 与历史 ours_v2 27.90%（跨房）只和同口径 LORO 作参照。
- 每人仅一个动作录像，同人留段不存在训练中已见的测试动作类。因此跳过同人留段动作分类；同人 `action_static` 必须回退到训练几何中位，不能借其他人的标签。

## Pre-Flight：量纲、泄漏与正式运行前验收

### CSIamp 量纲与改动范围

在 81 段冒烟的单次 MAT 读取中，抽 `E01/S01/A01`、`E01/S02/A10`、`E01/S03/A19` 各 1 帧（每帧 3×114×10）。全部 **10,260 / 10,260** 幅值满足 `abs(10**(CSIamp/10) - round(10**(CSIamp/10))) <= 1e-6` 且反算功率为正，最大残差 **1.75e-10**；`10*log10(2)` 精确匹配 2 项，`10*log10(49)` 匹配 1 项。强支持存储量是 `10 log10(P)` / `20 log10(|H|)`，不据此推断绝对射频功率、设备校准或未抽查房间的分布。正式运行在 E01–E03 各抽 3 帧复查，统计随 `step0.inspected` 落盘。

| 特征 | 审计结论与正式口径 |
|---|---|
| F1_power_3 | **已修复二次取 log**。直接对原存储 dB 按天线求包 × 子载波均值；相当于线性功率几何均值的 dB，不是线性功率算术均值的 dB。 |
| F2_amp_raw | 原实现直接对存储值取统计，没有二次 log。保留 signed dB 的均值 / 标准差 / IQR；负 dB 是合法输入。 |
| F3_amp_deagc | 无第二次 log。对每个包减三天线 × 114 子载波的共同 dB 均值；`10**((a-m)/20) = 10**(a/20)/10**(m/20)`，即线性幅值除以该包幅值的几何均值。不是逐天线归一化，保留相对强度。这里的 F3 与历史 Stage 3 空间 F3（本实验的 F7）不同。 |
| F4_cov_raw | **已修复 dB 直接乘复指数**。`A=10**(dB/20)`、`H=A*exp(j*phase)`；按包聚合 `H_a*conj(H_b)` 的实/虚部，并记录 `mean(A**2)`；是共轭交叉二阶矩，未扣均值，非居中协方差。 |
| F5_cov_ratio | 使用修正后共轭积的单位复相量，聚合实/虚部。正幅值因子归一化后消除；非有限相位的样本置零，不把它们当零相差有效样本。 |
| F6_dyn_psd_wide | 对**线性幅值**及 F5 的逐包相量实/虚部分别去时均值、取 Hann PSD，100 Hz 下积分到 `[0,.9,2.5,6,15]` Hz 四段。`log1p` 施加于积分谱功率，非 dB 二次取 log。 |
| F7_F3_locked | **不改历史输入语义**。独立兼容支路仍用 `max(存储值,0)*exp(j*phase)`，逐包 L2、31 包、归一 CIR / 自相关。`test_f7_parity` 对历史函数最大绝对误差 **0.0**；额外测试覆盖原始 dB 进入兼容支路的行为。不将其冒称为量纲修正后的 F3。 |

非有限幅值继续按帧内同子载波有限值中位数填补（整带不可用时补 0 dB）；相位无效时复信号置零。Rung 0 使用线性 A 与物理交叉积，F8 随 F2/F4/F6 更新并保留锁定 F7。MetaFi++ 仍使用本实验原有的**存储幅值**预处理（中位数补洞、截负、逐帧 min-max），其输入不经过 `10**(dB/20)`，原烟测结果得以回放。历史 Stage 3 F3 与 ours_v2 原生频谱支路均沿用历史读法，把截非负的存储值当复幅值；本次仅作审计，不修改历史文件或重算其指标。ours_v2 谱窗去 DC、折叠正负多普勒，非 DC 为 0.78125–50 Hz，无固定 −3/−4 帧偏移，也不保留完整静态复协方差或绝对功率；历史 F3 保留归一化 CIR/频率自相关形状，绝对功率与相位符号不在 F3 中。

### 切分、负对照与报告

- `within_room_loso` 内层按训练受试者分组，`cross_room_loro` 内层两个源房互验（房间及其受试者互斥）；标准化与 Ridge/RBF 都在内层 fit 上拟合，外层 held 标签不参与选参。段级 27 类动作 Probe 仅评估同房跨人与跨房 LORO，同人留段跳过。81 段烟测只有 E01，LORO 路径由合成双源房测试验证。
- Rung 0 Ridge 对 `block50`、`random80`、`frame_shuffle` 及 lag sweep 使用 `10, 100, 1e3, 1e4, 1e5, 1e6`。Block 内层用前缀训练、后块验证；随机／洗牌臂在外层训练帧内 3 折。Frame shuffle 只置换外层训练标签，不把查询帧 GT 引入 fit。选中 α 的计数写入 `rung0.ridge_alpha_counts`。
- Rung 3 加入 `room_static`、`room_action_static`：每关节只用 80% 训练段拟合几何中位数；缺房+动作时回退房间，缺房再回退全局 sentinel。新增两臂进入正式 Holm 族。仅有 E01 的烟测中 `room_action_static` 与 `action_static` 重合是预期行为。报告内嵌对象的房间键改为原生字符串，冒烟 `report.md` 中无 `np.str_(`。

### MetaFi++ 配方、收敛诊断与吞吐

- **本地 MM-Fi 3D 适配对照**：`MetaFi++/my_work/models/mynetwork.py::weights_init` 对 Conv2d 权重 Xavier normal、BN scale/bias=1/0，未匹配的层保留默认初始化；保留 41 个原 BN 和 1 个原生注意力 InstanceNorm2d。正式训练：m 单位绝对 3D 坐标、MSE (m²)、SGD momentum=.9、batch 32、lr=.001 线性衰减、30 epochs、CUDA FP16 AMP，64 个分层训练帧/段；预测乘 1000 转回 mm。与 `BaselineLOROBenchmark/recipes.py` 的 MM-Fi MetaFi++ 配方及初始化函数相同；该配方在 CPU 初始化再迁移，本脚本在目标设备上应用同一初始化函数，因此不声称种子级同权重。Rung 3 用类 P1 的段留出、固定 50 评估帧、末轮模型，不复用 Step 20b 的 LORO 与内层 best checkpoint。
- **原论文不是 Abs 也不是 Rel MPJPE**：Zhou et al., DOI `10.1109/JIOT.2023.3262940`，本地原文 §IV 式 (7) / Table II 汇报按躯干尺度归一的二维 PCK（官方 `test.py` 的函数名是 `compute_pck_pckh`），原论文训练 50 epochs；本地 MM-Fi 3D 适配的绝对 MPJPE / PA-MPJPE 和本实验新增 Root / Rel 指标并非原论文口径。
- 验证口径：每轮记录样本加权 `train_loss`（m²）与受试者等权 `val_abs` / `val_root` / `val_rel`（mm），第 1 轮、每 5 轮和末轮打印。验证只监控，不选参、不早停、不回传。2 轮 × 3 batch 共 6 次 mini-batch 后，正常臂 Z 均值/SD 为 **376.80 / 148.02 mm**，GT 为 **3132.35 / 125.40 mm**；均值差约 **−2755.56 mm**。预测 Z pooled RMSE **2760.16 mm**，全零 Z comparator **3134.86 mm**，历史口径受试者等权聚合 MSE 后开根为 **2761.68 mm**。主要是烟测未收敛下绝对深度均值严重低估，不是严格全零输出；米/毫米路径未发现错误，不能据此判断正式收敛表现。
- 训练帧/查询帧拆分在读 MAT 前固定；每个 MAT 一次读取同时服务特征和输入预打包。仅保存按 split 需要的 64/50 帧 float32 数组，两个训练臂和每轮验证复用，不做第二份整套 stack，不写历史缓存。全量内存 CSI pack **678,144,960 B = 0.678 GB（0.632 GiB）**，不含特征、线程临时数组、模型及 CUDA；全量门控要求 `mat_open_events == mat_unique == 240570`。烟测清单已验证 **24057 / 24057**，重复打开 0、违规 0、无非有限特征或指标。


## 二次 Pre-Flight：阶段解耦与单变量对照

- `F7_linear_fixed` 与 `F7_F3_locked` 共用 `f7_windows`：同样的 31 包窗口、每包 L2、3 对 CIR 的前后各 16 taps + `log1p`、3 根天线的 24 taps 频率自相关。唯一差异是用于构造复 CSI 的幅值：`10**(dB/20)` 对比历史 `max(dB,0)`；两者都将非有限相位对应的复信号置零，共用同一 signed dB 补洞规则。F8 仍拼接锁定 F7，不因这个单变量对照改变定义。`f7_linear_minus_locked.csv` 及 `metrics_summary.json` 给出在相同协议、范围和模型下的差值（linear − locked，负值表示修正后误差更小）。两路都进入碰撞曲线，不依赖哪一路被选为探索性最佳。
- `step0.nonfinite_by_kind` 将原始 `CSIamp` / `CSIphase` 分别按 `nan`、`neg_inf`、`pos_inf` 统计，含各房间结果。对所有幅值 −Inf，分类计数同位置相位是精确零、其他有限值，或三种非有限；每房记录至多 8 个明细（MAT 帧号 1-based；天线、子载波、包索引 0-based），包含相位和实际写入的替换 dB 值。替换来源区分帧内同子载波中位数与整带无有限值时的 `0 dB` 回退。`log10(0)` 是与 −Inf 相符的解释，不能由有限/零相位单独证明原始功率为零。
- Rung 0 三条臂各新增 `/static_mean`：外层训练帧骨盆坐标算术均值 + 以骨盆为原点的相对姿态算术均值。所有比较在相同查询帧上打分；`frame_shuffle_minus_static_mean` 单独记录分房 Abs / Root / Rel / PA 差值，用于检查实际负对照是否接近常数。合成零信号测试验证差值为零；真实三房尚未执行，不能预先断言该差值。
- `--stage step0_to_2` 不分配 Rung 3 输入 pack、不初始化/训练 MetaFi++；物理特征仍须每段读取 297 个 MAT。单独 `--stage rung3` 仅从训练/查询段所需 64/50 帧读取 `CSIamp`，与合跑时的同帧预处理一致，不再扫描其余 MAT，也不做相位、物理特征和浅层探针。
