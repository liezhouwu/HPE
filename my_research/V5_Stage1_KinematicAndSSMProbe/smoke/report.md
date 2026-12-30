# V5 Stage 1 · smoke

81 段、9 人。MAT 唯一打开 24,057 个，重复读取 0 次，违规 0 次。
墙钟 101.5 s，进程 CPU 250.6 s，峰值工作集 1025 MiB。
mat_io_s=11.142 s / feature_extract_s=56.083 s / mod1_s=7.052 s / mod2_s=27.187 s
MAT I/O and feature wall shares are estimated from measured worker durations; Module 1 and Module 2 are timed directly.

## 数据与关节

[Part 0 归档复核](../part0_h1_recheck.md)

关节顺序见 H1 `neural.py` 和 SSMTTAScreen `model.py` 的原生父节点序列。原始 Y 朝下。解剖检查与两个垂直高度属性使用 −Y，姿态与 dRoot 代理保留原生 XYZ。均值单位 mm。

| idx | joint |
|---:|---|
| 0 | pelvis |
| 1 | right_hip |
| 2 | right_knee |
| 3 | right_ankle |
| 4 | left_hip |
| 5 | left_knee |
| 6 | left_ankle |
| 7 | spine |
| 8 | thorax |
| 9 | neck |
| 10 | head |
| 11 | left_shoulder |
| 12 | left_elbow |
| 13 | left_wrist |
| 14 | right_shoulder |
| 15 | right_elbow |
| 16 | right_wrist |

{'head': 634.4273313486708, 'neck': 576.0701435979669, 'pelvis': -36.260658612679975, 'right_ankle': -750.9219721319595, 'left_ankle': -759.4429298710112}

左右对应骨段长度比 [1.0, 0.993, 1.0, 0.995, 0.988, 1.013]。
幅值非有限项 1040 个，其中配对非零相位 0 个。

## Module 1

大动态组偏 Spearman 最高的臂为 `ssm_conj_unit_full`，lag=-4，原始 ρ=0.5568，偏 ρ=0.5394，最小检索改善 16.78 mm。
主检索间隔为 50 帧网格上的 10 个索引，原始 10 Hz 时间约 5.5 秒。补充指标使用 5 个索引。Spearman 和检索共用三角矩阵与查询遮罩，PA 检索逐配对做相似变换。CIR 保留全部 114 个延迟 bin。
Family M1: large_18 / lag=-4 / min_gap=10, two preregistered SSM arms, three controls, and three Rel endpoints (18 tests). PA and sensitivity use separate families.

## Module 2

全动作组 GT 属性解码器的最大平均收益为 9.83 mm。大动态组最高 W4 R² 为 0.0256（`total_limb_speed_log`，lag=-4）。
主协议 27 折。每折在源数据重拟合 q25、骨盆高度参考和 scaler。未见房的高度偏移使用来源房 pooled 均值。
Oracle 与连续姿态瓶颈取前 9 维。主频与左右不对称性仍参与可观测性评估，频谱熵随 Oracle CSV 输出。
Main Rel/PA errors use 50 real TARGET_FRAMES with per-frame alignment for PA. Clip-median errors are retained as *_vs_clip_med.
Frame dynamics tests compare window width, adding dB, and lag independently (10 Hz). Attribute CSVs include MAE, Spearman and population gt_std.

| Group | loao_const_gmed Rel-MPJPE (mm) | loao_const_gmed PA-MPJPE (mm) |
|---|---:|---:|
| all_27 | 123.848516880 | 102.215605910 |
| large_18 | 138.057497798 | 105.427757234 |
| static_root_9 | 95.430555045 | 95.791303261 |

首段两种 lag 全部特征块的多普勒极性翻转最大差值 2.22e-15。

CPU dRoot 代理分房相关性如下。历史 C1 的 Pearson r 在归档中缺失。

| 房间 | X | Y | Z |
|---|---:|---:|---:|
| E01 | 0.0893 | -0.1409 | 0.0030 |
| E02 | 0.1486 | -0.1362 | 0.0323 |
| E03 | 0.0063 | -0.0497 | -0.0191 |

## 裁决

`PENDING_FULL`。
烟测只覆盖 9 人和 9 个动作。30 人门槛在完整输入上生效。
