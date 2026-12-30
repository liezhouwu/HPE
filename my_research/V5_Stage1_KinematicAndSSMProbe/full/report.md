# V5 Stage 1 · full

810 段、30 人。MAT 唯一打开 240,570 个，重复读取 0 次，违规 0 次。
墙钟 1928.3 s，进程 CPU 3257.7 s，峰值工作集 2896 MiB。
mat_io_s=194.868 s / feature_extract_s=589.489 s / mod1_s=260.372 s / mod2_s=883.560 s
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

{'head': 683.9450719698166, 'neck': 625.1414252672886, 'pelvis': -20.33815131093573, 'right_ankle': -750.0084636926566, 'left_ankle': -755.1434883932149}

左右对应骨段长度比 [1.0, 0.997, 1.013, 1.006, 0.997, 1.001]。
幅值非有限项 10039 个，其中配对非零相位 0 个。

## Module 1

大动态组偏 Spearman 最高的臂为 `ssm_conj_log_cir_dyn`，lag=-4，原始 ρ=0.4640，偏 ρ=0.4547，最小检索改善 11.35 mm。
主检索间隔为 50 帧网格上的 10 个索引，原始 10 Hz 时间约 5.5 秒。补充指标使用 5 个索引。Spearman 和检索共用三角矩阵与查询遮罩，PA 检索逐配对做相似变换。CIR 保留全部 114 个延迟 bin。
Family M1: large_18 / lag=-4 / min_gap=10, two preregistered SSM arms, three controls, and three Rel endpoints (18 tests). PA and sensitivity use separate families.

## Module 2

全动作组 GT 属性解码器的最大平均收益为 10.35 mm。大动态组最高 W4 R² 为 0.0688（`dom_freq_hz`，lag=0）。
主协议 81 折。每折在源数据重拟合 q25、骨盆高度参考和 scaler。未见房的高度偏移使用来源房 pooled 均值。
Oracle 与连续姿态瓶颈取前 9 维。主频与左右不对称性仍参与可观测性评估，频谱熵随 Oracle CSV 输出。
Main Rel/PA errors use 50 real TARGET_FRAMES with per-frame alignment for PA. Clip-median errors are retained as *_vs_clip_med.
Frame dynamics tests compare window width, adding dB, and lag independently (10 Hz). Attribute CSVs include MAE, Spearman and population gt_std.

| Group | loao_const_gmed Rel-MPJPE (mm) | loao_const_gmed PA-MPJPE (mm) |
|---|---:|---:|
| all_27 | 118.577100054 | 105.010795671 |
| large_18 | 128.332980510 | 104.292383192 |
| static_root_9 | 99.065339141 | 106.447620631 |

首段两种 lag 全部特征块的多普勒极性翻转最大差值 2.22e-15。

CPU dRoot 代理分房相关性如下。历史 C1 的 Pearson r 在归档中缺失。

| 房间 | X | Y | Z |
|---|---:|---:|---:|
| E01 | -0.0389 | -0.0775 | 0.0283 |
| E02 | -0.0733 | -0.0382 | 0.0222 |
| E03 | -0.0869 | -0.0463 | 0.0380 |

## 裁决

`UNLOCK_STAGE2_M1_ONLY`。
机制 1 单独通过时先审查旋转和置换歧义。
