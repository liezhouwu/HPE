# H1 源码与协议审计（运行前锁定）

## 历史 ours_v2 的读取、训练与路由

- 读取链：`gemini/SpecCNNProtoProbe/run_probe.py::spectrogram/read_spec` ← `gemini/TimeFreqProtoProbe/run_probe.py::raw_read` ← `gemini/DopplerPhysicalAudit/audit.py::frame_signals`。一段 297 个原始 MAT，每帧 10 包。原函数沿每链路窗口去均值、乘 Hann、FFT 后折叠正负频率，Nyquist 只计一次。24 个整数对数频带从 128 点 FFT 的 64 个正频率取和（0.78125–50 Hz）。原窗口起点 `round(linspace(0,2842,50))`，步长 58/59 包，首末中心 64/2906；不是 `TARGET_FRAMES` 的 GT 物理帧中心。
- 网络：`gemini/FreqTimeSpecNet/models.py::FreqTimeNet(dropout,mix=True)`，ChannelGate + GroupNorm 频时可分离残差卷积 + 两层源域 MixStyle + 空洞逐通道时间卷积 + 时间注意力均值/标准差 + 分段池化 + LayerNorm 分类头。历史 ~104K，原定义只读导入；无 BN / IN。MixStyle 仅训练阶段做跨房统计混合，并非逐样本 InstanceNorm 层。
- 训练链：`gemini/FreqTimeSpecNet/train.py` 定义 80 epoch 原骨干训练配方；`gemini/GeoProtoFreqTime/run_step20c2.py::train_fold` 调 `train.py::fit` 与 `losses.py::loss_terms`，原训练按 2 源房互验锁超参、全源重拟合 seed 42/43/44。AdamW lr=.002、CosineAnnealingLR、batch=32、80 epoch；按训练录像 × 时间拟合每通道×频带均值/标准差（下限 1e-6）。频/时遮盖宽度 1–4 / 1–8，联合遮盖以 0.5 概率启用；通道乘 exp(N(0,.1²)) 以 0.5 概率启用。几何软 CE（0.9 真类、0.1 按 35 mm 原型距离散布）+ λ(10 Rel MPJPE_m + 5 YZ Root L2_m)。仅从历史 JSON 读取 E01/E02/E03 分折配置，wd=.01、dropout=.4、λ=1/1/3；不做目标选参，不读权重、特征、logit 缓存。
- B 重提原生 TF105：只读解析 `TimeFreqProtoProbe/run_probe.py` 中两个纯函数 `folded_doppler`、`envelope_rhythm`，逐段直接从 legacy 原始 CSI 构建；L2 LogisticRegression 的 C 取 `SpecCNNProtoProbe/spec_cnn_proto_E01_E03.json` 的源域选择，以当前折源域重新拟合。融合系数、CNN/TF 温度、Rel 门控复用 `GeoProtoFreqTime/step20c2_E01_E03.json` 源域记录，Root 每轴配置复用 `GlobalAuditAndRootFix/outputs/phys_root_router_results.json` 的 V3（X 源域常量）；对应实现 `verify_phys_root_router.py::inputs/predict`。历史原型拟合用每源房前 8 人，训练 refit 使用源房全部人；去受试者中心的根差在源房内求取。B 从随机初始化重新训练，不读取旧预测。默认只有 seed 42，正式复核可用 `--seeds 42,43,44`；因此默认分支与历史完整集成 27.90% / 112.111 mm 的差异必须报告，不能把单种子或 2-epoch 冒烟宣称为历史严格复现。把 B0_tf 与 B0 的差计为采样网格差异；B1/B2/B3 的主对照是 B0_tf。

## 统一的 5 通道物理口径

先构造每包 `A`、`H=A exp(j phase)`、三对 `C=H_i conj(H_j)`，天线对顺序 (0,1),(1,2),(0,2)。对去窗均值后加窗的信号 `x`，每个正频率格 `p=(|FFT(x)[k]|²+|FFT(x)[−k]|²)/(N·sum(Hann²))`；Nyquist 半权。分带后对链路求矩，再 `log1p`：

| 通道 | 操作 |
|---|---|
| 1 / 2 | H 带功率的跨链路均值 / 标准差 |
| 3 / 4 | C 带功率的跨链路均值 / 标准差 |
| 5 | A 动态带功率的跨链路均值（无标准差通道） |

`legacy_db` 每 MAT 同子载波有限幅值中位补洞（全无效时 0），截负 dB 到 0，保存历史构造的 complex64 H/C，再进入 complex128 FFT。`linear_amp` 用 `10**(CSIamp/20)`；−Inf 直接变成 0 幅值，NaN/+Inf 用同帧同子载波有限 dB 中位替换（无有限值时置零幅值）；两支非有限相位均置零复响应。`linear_amp` 使用 float64 幅值/FFT 功率/带统计/log1p 与 complex128 H/C/FFT，最后张量才转 float32；第 5 通道的动态谱由真实线性幅值计算，不是对 dB 再取对数。

## 支持集隔离与对照

- B0、B0_tf 和 2×2：B0 原均匀，B0_tf/B2 以 `10*f+5` 居中，B1/B3 对齐 `10*(f+4)+5`。lag=−4 中心 145–2895、128 包半开窗整体 `[81,2959)` 在 `[0,2970)` 内，无补零。C 共用 128 包 5×24×50 四格，保持同一数值输入，1.28 秒尺度对快速动作存在平滑。C 模型每帧输出 16 个相对关节和零均值 dRoot，补零骨盆；用 SmoothL1 加 16 条原生骨架边向量的 L2（骨架顺序参照 `V3_DualVQ_TTA_Probe/model_dualvq_tta.py::PARENTS`）。绝对指标使用历史口径的源域静态根 + dRoot，仅为辅助。源域每关节 3D 几何中位及 dRoot 3D 几何中位均不含 held 标签；`action_static_oracle` 用 held 动作标签仅作上界。时序扰动均为确定性 held 输入扰动；clip-label shuffle 在源房内置换完整训练目标并独立拟合；无目标预处理统计。
- A 固定 31 包，先按子载波划 6 个相邻组在**同一包内**求复均值，再对 18 条组链路做宽带功率特征，不扩展时间支持。`<=140` 和 `>=156` 对应目标帧最后 139 / 首 161（24 / 23 样本，2.2 s 间距）。逐 lag 检验包索引不交叉，并额外验证所有 lag 的 31 包训练与查询并集也不交叉；前 15 与后 15 丢弃中心，各自独立扫 lag，不拼接跨查询帧。Ridge 分目标各自只在前缀/后块训练内部选 alpha。A 的 dRoot 使用外层训练帧骨盆均值居中；C 的 dRoot 使用单段中心化评分，两个口径不可直接等同。A 洗牌/反转/半滚动只改变查询侧 CSI 顺序，切分与 GT 不变。
- A 正式默认每房 90 段、共 270 段，10 人各 9 段；动作按 3 个连续动作块分层，每人每块 3 段并按受试者轮换；先前完整只读 240,570 MAT 已超过 120 s，此次全量范围不得冒称只需 120 秒。可用 `--a-all` 评估全部 810 段；A 单跑默认 270 段只读取其 80,190 个 MAT；B/C/合跑正式仍只扫 240,570 个 MAT 一次。烟测按要求 6 人 162 段都做 A。全合跑保留四组 2×2 张量加历史网格 B0 共约 97.2 MB float32；无持久化 CSI 缓存。切开多条 CLI 会各自读取原始 MAT；想保证三部分共享一次扫描请用 `--stage all`。
- E01–E03 真实正式统计为 30 人等权、同受试者配对 10,000 次双侧符号翻转（seed 42）+ A/B/C 各自独立 Holm 校正；冒烟 6 人输出仅作计算链验证。


实测参数量：`FreqTimeNet(mix=True)=101,216`，`CProbe=61,771`。原生均匀窗合成回归中，新提取器与历史 `spectrogram()` 张量最大绝对误差为 0；这只验证频谱实现，不代表训练指标已复现。正式源域固定 C=0.03（三折一致）。
