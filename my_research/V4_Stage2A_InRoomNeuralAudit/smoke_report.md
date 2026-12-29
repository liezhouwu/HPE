# V4 Stage 2A 同房神经时空上限与单人适配审计

运行模式 `smoke`，9 人、243 段。
运行环境 `cuda`，NVIDIA GeForce RTX 5060 Laptop GPU，PyTorch 2.13.0+cu130。
总耗时 23.7 秒。

## 单测与开销

- `test_adapter_zero_init_identity`
- `test_bn_and_in_free`
- `test_no_e04_guard`
- `test_pca_pelvis_zero`
- `test_signed_doppler_polarity_sensitivity`
- `test_tier1_strict_isolation`

| 臂 | 参数数目 | 口径 |
| --- | --- | --- |
| A1_K9_DynOnly | 124,502 | 总量 |
| A1_K9_DynOnly_Mean | 124,406 | 总量 |
| A2_K9_DualStream | 172,220 | 总量 |
| A3_K9_DualStream_ResV2 | 172,220 | 总量 |
| B1_K1_Adapter_RelOnly | 6,364 | 适配可训练 |
| B2_K1_Adapter_Joint | 7,999 | 适配可训练 |

双流单段前向 1.748 ms，batch=1，预热后同步计时 50 次，输入已在计算设备。

| 阶段 | 秒 | 训练步数 | 计时样本数 |
| --- | --- | --- | --- |
| K9 training | 1.21 | 72 | 36 |
| K9 inference | 0.55 | 0 | 108 |
| inner pretraining | 0.25 | 18 | 6 |
| source adaptation | 8.60 | 864 | 576 |
| source inference | 3.30 | 0 | 1152 |
| outer pretraining | 0.20 | 18 | 3 |
| K1 adaptation | 0.30 | 27 | 18 |
| shuffled K1 adaptation | 0.30 | 27 | 18 |
| K1 inference | 0.85 | 0 | 144 |

## 历史回放与评估口径

冻结 ours_v2 的 E01–E03 复现目标为 223.848 / 180.933 / 112.111 / 97.943 mm。入口强校验四项误差均小于 0.05 mm。
所有表按受试者等权聚合。Root RMSE 先等权聚合受试者 MSE 再开方。
内层单源房互验使用拟合房 GT 计算根中心、几何中位姿态及 EB 方差。外层迁移使用冻结 V3 预测与 Probe F 的 EB 公式。
K=1 适配每次仅访问锚点受试者，查询逐人独立推理。

冒烟每房 3 人，K=9 与 K=1 的查询每次对应 2 名非查询受试者。归档参照按这 9 名查询受试者匹配，归档训练预算沿用原实验。

## 标尺 A（K=9）

| 臂 | 房间 | Abs (mm) | Root (mm) | Rel (mm) | PA (mm) | Root RMSE XYZ (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| A1_K9_DynOnly | Overall | 245.755 | 202.980 | 119.505 | 103.747 | 154.349 / 92.422 / 143.380 |
| A1_K9_DynOnly | E01 | 237.760 | 191.231 | 117.281 | 105.785 | 108.667 / 70.634 / 180.409 |
| A1_K9_DynOnly | E02 | 260.792 | 216.318 | 125.322 | 102.215 | 169.867 / 104.861 / 130.911 |
| A1_K9_DynOnly | E03 | 238.713 | 201.391 | 115.911 | 103.241 | 175.520 / 98.185 / 109.493 |
| A1_K9_DynOnly_Mean | Overall | 245.522 | 202.890 | 119.545 | 103.795 | 154.514 / 91.752 / 143.462 |
| A1_K9_DynOnly_Mean | E01 | 238.115 | 191.969 | 117.293 | 105.819 | 108.626 / 70.503 / 181.157 |
| A1_K9_DynOnly_Mean | E02 | 260.279 | 216.224 | 124.734 | 102.150 | 170.084 / 104.918 / 130.199 |
| A1_K9_DynOnly_Mean | E03 | 238.172 | 200.478 | 116.608 | 103.416 | 175.771 / 96.316 / 109.429 |
| A2_K9_DualStream | Overall | 241.633 | 198.495 | 119.518 | 103.569 | 150.932 / 89.497 / 142.606 |
| A2_K9_DualStream | E01 | 234.852 | 188.561 | 116.398 | 105.412 | 108.042 / 69.803 / 178.362 |
| A2_K9_DualStream | E02 | 255.594 | 209.623 | 126.116 | 102.046 | 164.803 / 98.258 / 131.318 |
| A2_K9_DualStream | E03 | 234.453 | 197.300 | 116.040 | 103.250 | 171.779 / 97.479 / 109.326 |
| A3_K9_DualStream_ResV2 | Overall | 240.137 | 198.537 | 116.897 | 99.776 | 150.968 / 89.497 / 142.621 |
| A3_K9_DualStream_ResV2 | E01 | 232.052 | 188.591 | 112.218 | 99.686 | 108.043 / 69.811 / 178.386 |
| A3_K9_DualStream_ResV2 | E02 | 253.664 | 209.656 | 122.299 | 97.555 | 164.816 / 98.271 / 131.337 |
| A3_K9_DualStream_ResV2 | E03 | 234.696 | 197.362 | 116.176 | 102.086 | 171.862 / 97.460 / 109.322 |
| Upper/Nystrom_GPR/F3 | Overall | 225.611 | 176.720 | 120.809 | 100.903 | 141.378 / 83.849 / 126.794 |
| Upper/Nystrom_GPR/F3 | E01 | 203.953 | 152.625 | 113.648 | 99.942 | 111.614 / 63.438 / 135.769 |
| Upper/Nystrom_GPR/F3 | E02 | 231.741 | 176.487 | 127.487 | 98.948 | 132.242 / 88.274 / 130.570 |
| Upper/Nystrom_GPR/F3 | E03 | 241.138 | 201.047 | 121.294 | 103.820 | 173.255 / 96.308 / 112.907 |
| ours_v2 | Overall | 221.252 | 178.669 | 113.547 | 98.541 | 144.037 / 79.034 / 122.533 |
| ours_v2 | E01 | 223.963 | 181.883 | 110.219 | 98.848 | 135.004 / 63.118 / 138.187 |
| ours_v2 | E02 | 224.307 | 181.306 | 117.160 | 96.280 | 153.251 / 81.775 / 116.271 |
| ours_v2 | E03 | 215.486 | 172.817 | 113.262 | 100.494 | 143.275 / 89.823 / 111.482 |
| Baseline_3D_EB | Overall | 238.778 | 199.770 | 113.547 | 98.541 | 148.907 / 83.846 / 146.140 |
| Baseline_3D_EB | E01 | 261.858 | 224.077 | 110.219 | 98.848 | 135.504 / 63.020 / 196.280 |
| Baseline_3D_EB | E02 | 229.521 | 188.640 | 117.160 | 96.280 | 151.795 / 92.044 / 118.107 |
| Baseline_3D_EB | E03 | 224.955 | 186.594 | 113.262 | 100.494 | 158.482 / 92.988 / 107.682 |

## 标尺 B（K=1）

| 臂 | 房间 | Abs (mm) | Root (mm) | Rel (mm) | PA (mm) | Root RMSE XYZ (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | Overall | 238.796 | 199.770 | 113.611 | 98.554 | 148.907 / 83.846 / 146.140 |
| B1_K1_Adapter_RelOnly | E01 | 261.907 | 224.077 | 110.247 | 98.861 | 135.504 / 63.020 / 196.280 |
| B1_K1_Adapter_RelOnly | E02 | 229.555 | 188.640 | 117.461 | 96.294 | 151.795 / 92.044 / 118.107 |
| B1_K1_Adapter_RelOnly | E03 | 224.926 | 186.594 | 113.124 | 100.508 | 158.482 / 92.988 / 107.682 |
| B2_K1_Adapter_Joint | Overall | 239.603 | 200.704 | 113.619 | 98.549 | 149.576 / 84.839 / 146.223 |
| B2_K1_Adapter_Joint | E01 | 261.896 | 224.066 | 110.247 | 98.861 | 135.063 / 63.002 / 196.752 |
| B2_K1_Adapter_Joint | E02 | 230.983 | 190.201 | 117.461 | 96.294 | 152.907 / 93.320 / 118.284 |
| B2_K1_Adapter_Joint | E03 | 225.929 | 187.845 | 113.150 | 100.493 | 159.674 / 94.420 / 106.963 |
| GPR_Gated/F3/B2 | Overall | 232.164 | 191.452 | 113.547 | 98.541 | 159.272 / 79.985 / 129.269 |
| GPR_Gated/F3/B2 | E01 | 221.309 | 177.923 | 110.219 | 98.848 | 121.536 / 64.388 / 150.584 |
| GPR_Gated/F3/B2 | E02 | 224.365 | 181.590 | 117.160 | 96.280 | 150.047 / 84.947 / 117.210 |
| GPR_Gated/F3/B2 | E03 | 250.818 | 214.842 | 113.262 | 100.494 | 197.020 / 88.495 / 117.124 |
| ours_v2 | Overall | 221.252 | 178.669 | 113.547 | 98.541 | 144.037 / 79.034 / 122.533 |
| ours_v2 | E01 | 223.963 | 181.883 | 110.219 | 98.848 | 135.004 / 63.118 / 138.187 |
| ours_v2 | E02 | 224.307 | 181.306 | 117.160 | 96.280 | 153.251 / 81.775 / 116.271 |
| ours_v2 | E03 | 215.486 | 172.817 | 113.262 | 100.494 | 143.275 / 89.823 / 111.482 |
| Baseline_3D_EB | Overall | 238.778 | 199.770 | 113.547 | 98.541 | 148.907 / 83.846 / 146.140 |
| Baseline_3D_EB | E01 | 261.858 | 224.077 | 110.219 | 98.848 | 135.504 / 63.020 / 196.280 |
| Baseline_3D_EB | E02 | 229.521 | 188.640 | 117.160 | 96.280 | 151.795 / 92.044 / 118.107 |
| Baseline_3D_EB | E03 | 224.955 | 186.594 | 113.262 | 100.494 | 158.482 / 92.988 / 107.682 |

| 房间 | 臂 | LR | 候选 epoch | WD | Root/Rel 限幅 (mm) | 源域验证配对数 |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | B1_K1_Adapter_RelOnly | 0.0003 | 15 | 0.01 | 100 / 50 | 12 |
| E01 | B2_K1_Adapter_Joint | 0.0003 | 15 | 0.01 | 100 / 50 | 12 |
| E02 | B1_K1_Adapter_RelOnly | 0.001 | 30 | 0.01 | 150 / 80 | 12 |
| E02 | B2_K1_Adapter_Joint | 0.001 | 30 | 0.01 | 150 / 80 | 12 |
| E03 | B1_K1_Adapter_RelOnly | 0.001 | 30 | 0.05 | 100 / 50 | 12 |
| E03 | B2_K1_Adapter_Joint | 0.001 | 15 | 0.01 | 150 / 80 | 12 |

最低总体 Abs 的 A 臂 `A3_K9_DualStream_ResV2` 与 B 臂 `B1_K1_Adapter_RelOnly`，B−A 的 Root 差值为 +1.233 mm，Rel 差值为 -3.287 mm。

## 物理归因与反作弊对照

| 臂 | 对照操作 | ΔAbs | ΔRoot | ΔRel | ΔPA |
| --- | --- | --- | --- | --- | --- |
| A3_K9_DualStream_ResV2 | doppler_flip | -0.364 | +0.000 | -0.387 | +0.002 |
| A3_K9_DualStream_ResV2 | frame_shuffle | +0.069 | +0.105 | -0.021 | +0.003 |
| B1_K1_Adapter_RelOnly | doppler_flip | -0.011 | +0.000 | -0.009 | +0.000 |
| B1_K1_Adapter_RelOnly | frame_shuffle | -0.001 | +0.000 | -0.001 | +0.000 |
| B1_K1_Adapter_RelOnly | clip_label_shuffle | +0.028 | +0.000 | +0.013 | -0.004 |

| K=1 臂 | 锚点 Abs 均值 | 中位数 | SD | 最差锚点 | 最差 Abs | 相对 EB 最大恶化 | 对应锚点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | 238.796 | 238.082 | 25.642 | S01 | 304.007 | +0.578 | S12 |
| B2_K1_Adapter_Joint | 239.603 | 237.846 | 25.649 | S01 | 304.362 | +3.626 | S12 |

| K=1 臂 | 锚点 | Abs (mm) | 相对 EB ΔAbs (mm) |
| --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | S01 | 304.007 | +0.007 |
| B1_K1_Adapter_RelOnly | S02 | 243.632 | +0.091 |
| B1_K1_Adapter_RelOnly | S03 | 238.082 | +0.051 |
| B1_K1_Adapter_RelOnly | S11 | 214.193 | -0.045 |
| B1_K1_Adapter_RelOnly | S12 | 240.024 | +0.578 |
| B1_K1_Adapter_RelOnly | S13 | 234.447 | -0.434 |
| B1_K1_Adapter_RelOnly | S21 | 218.251 | +0.052 |
| B1_K1_Adapter_RelOnly | S22 | 214.632 | -0.332 |
| B1_K1_Adapter_RelOnly | S23 | 241.896 | +0.195 |
| B2_K1_Adapter_Joint | S01 | 304.362 | +0.362 |
| B2_K1_Adapter_Joint | S02 | 243.478 | -0.063 |
| B2_K1_Adapter_Joint | S03 | 237.846 | -0.186 |
| B2_K1_Adapter_Joint | S11 | 213.739 | -0.499 |
| B2_K1_Adapter_Joint | S12 | 243.072 | +3.626 |
| B2_K1_Adapter_Joint | S13 | 236.140 | +1.259 |
| B2_K1_Adapter_Joint | S21 | 219.245 | +1.046 |
| B2_K1_Adapter_Joint | S22 | 215.340 | +0.375 |
| B2_K1_Adapter_Joint | S23 | 243.203 | +1.502 |

## 受试者配对符号翻转与 Holm 校正

N=9，seed=42，10,000 次双侧置换。差值为左臂减右臂。

### Family A

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| A1_K9_DynOnly | ours_v2 | abs_mpjpe_mm | +24.503 | 2/9 | 0.05039 | 1.00000 |
| A1_K9_DynOnly | ours_v2 | root_err_mm | +24.311 | 3/9 | 0.09579 | 1.00000 |
| A1_K9_DynOnly | ours_v2 | rel_mpjpe_mm | +5.957 | 3/9 | 0.13019 | 1.00000 |
| A1_K9_DynOnly | ours_v2 | pa_mpjpe_mm | +5.206 | 0/9 | 0.00270 | 0.09719 |
| A1_K9_DynOnly | Baseline_3D_EB | abs_mpjpe_mm | +6.977 | 2/9 | 0.41266 | 1.00000 |
| A1_K9_DynOnly | Baseline_3D_EB | root_err_mm | +3.210 | 3/9 | 0.78522 | 1.00000 |
| A1_K9_DynOnly | Baseline_3D_EB | rel_mpjpe_mm | +5.957 | 3/9 | 0.13019 | 1.00000 |
| A1_K9_DynOnly | Baseline_3D_EB | pa_mpjpe_mm | +5.206 | 0/9 | 0.00270 | 0.09719 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | +20.144 | 3/9 | 0.11339 | 1.00000 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | root_err_mm | +26.261 | 3/9 | 0.06979 | 1.00000 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | -1.305 | 5/9 | 0.79432 | 1.00000 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | +2.844 | 3/9 | 0.19958 | 1.00000 |
| A2_K9_DualStream | ours_v2 | abs_mpjpe_mm | +20.381 | 3/9 | 0.06459 | 1.00000 |
| A2_K9_DualStream | ours_v2 | root_err_mm | +19.826 | 3/9 | 0.17358 | 1.00000 |
| A2_K9_DualStream | ours_v2 | rel_mpjpe_mm | +5.971 | 3/9 | 0.10879 | 1.00000 |
| A2_K9_DualStream | ours_v2 | pa_mpjpe_mm | +5.029 | 0/9 | 0.00270 | 0.09719 |
| A2_K9_DualStream | Baseline_3D_EB | abs_mpjpe_mm | +2.855 | 3/9 | 0.83712 | 1.00000 |
| A2_K9_DualStream | Baseline_3D_EB | root_err_mm | -1.275 | 4/9 | 0.89031 | 1.00000 |
| A2_K9_DualStream | Baseline_3D_EB | rel_mpjpe_mm | +5.971 | 3/9 | 0.10879 | 1.00000 |
| A2_K9_DualStream | Baseline_3D_EB | pa_mpjpe_mm | +5.029 | 0/9 | 0.00270 | 0.09719 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | +16.022 | 3/9 | 0.17438 | 1.00000 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | root_err_mm | +21.775 | 3/9 | 0.11719 | 1.00000 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | -1.291 | 5/9 | 0.78472 | 1.00000 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | +2.666 | 3/9 | 0.21238 | 1.00000 |
| A3_K9_DualStream_ResV2 | ours_v2 | abs_mpjpe_mm | +18.886 | 4/9 | 0.07719 | 1.00000 |
| A3_K9_DualStream_ResV2 | ours_v2 | root_err_mm | +19.868 | 3/9 | 0.17358 | 1.00000 |
| A3_K9_DualStream_ResV2 | ours_v2 | rel_mpjpe_mm | +3.350 | 5/9 | 0.27597 | 1.00000 |
| A3_K9_DualStream_ResV2 | ours_v2 | pa_mpjpe_mm | +1.235 | 3/9 | 0.08229 | 1.00000 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | abs_mpjpe_mm | +1.359 | 4/9 | 0.95790 | 1.00000 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | root_err_mm | -1.233 | 4/9 | 0.90181 | 1.00000 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | rel_mpjpe_mm | +3.350 | 5/9 | 0.27597 | 1.00000 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | pa_mpjpe_mm | +1.235 | 3/9 | 0.08229 | 1.00000 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | +14.527 | 3/9 | 0.16878 | 1.00000 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | root_err_mm | +21.817 | 3/9 | 0.11719 | 1.00000 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | -3.912 | 7/9 | 0.33857 | 1.00000 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | -1.127 | 6/9 | 0.32387 | 1.00000 |

### Family B

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | ours_v2 | abs_mpjpe_mm | +17.544 | 3/9 | 0.06379 | 1.00000 |
| B1_K1_Adapter_RelOnly | ours_v2 | root_err_mm | +21.102 | 3/9 | 0.04770 | 1.00000 |
| B1_K1_Adapter_RelOnly | ours_v2 | rel_mpjpe_mm | +0.064 | 4/9 | 0.70483 | 1.00000 |
| B1_K1_Adapter_RelOnly | ours_v2 | pa_mpjpe_mm | +0.014 | 5/9 | 0.23958 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | abs_mpjpe_mm | +0.018 | 4/9 | 0.87771 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | root_err_mm | +0.000 | 0/9 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | rel_mpjpe_mm | +0.064 | 4/9 | 0.70483 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | pa_mpjpe_mm | +0.014 | 5/9 | 0.23958 | 1.00000 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | abs_mpjpe_mm | +6.632 | 4/9 | 0.60924 | 1.00000 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | root_err_mm | +8.318 | 4/9 | 0.57494 | 1.00000 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | rel_mpjpe_mm | +0.064 | 4/9 | 0.70483 | 1.00000 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | pa_mpjpe_mm | +0.014 | 5/9 | 0.23958 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | abs_mpjpe_mm | +18.351 | 2/9 | 0.05509 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | root_err_mm | +22.036 | 3/9 | 0.04770 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | rel_mpjpe_mm | +0.072 | 4/9 | 0.66793 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | pa_mpjpe_mm | +0.009 | 6/9 | 0.47215 | 1.00000 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | abs_mpjpe_mm | +0.825 | 2/9 | 0.01370 | 0.32877 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | root_err_mm | +0.934 | 2/9 | 0.02380 | 0.54735 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | rel_mpjpe_mm | +0.072 | 4/9 | 0.66793 | 1.00000 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | pa_mpjpe_mm | +0.009 | 6/9 | 0.47215 | 1.00000 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | abs_mpjpe_mm | +7.439 | 4/9 | 0.55824 | 1.00000 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | root_err_mm | +9.252 | 4/9 | 0.51895 | 1.00000 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | rel_mpjpe_mm | +0.072 | 4/9 | 0.66793 | 1.00000 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | pa_mpjpe_mm | +0.009 | 6/9 | 0.47215 | 1.00000 |

### Family C

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | abs_mpjpe_mm | +0.364 | 3/9 | 0.46255 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | root_err_mm | +0.000 | 0/9 | 1.00000 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | rel_mpjpe_mm | +0.387 | 3/9 | 0.17508 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | pa_mpjpe_mm | -0.002 | 6/9 | 0.96020 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | abs_mpjpe_mm | -0.069 | 6/9 | 0.17518 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | root_err_mm | -0.105 | 7/9 | 0.05329 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | rel_mpjpe_mm | +0.021 | 3/9 | 0.10909 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | pa_mpjpe_mm | -0.003 | 5/9 | 0.79202 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | abs_mpjpe_mm | +0.011 | 3/9 | 0.22638 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | root_err_mm | +0.000 | 0/9 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | rel_mpjpe_mm | +0.009 | 3/9 | 0.20098 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | pa_mpjpe_mm | -0.000 | 5/9 | 0.91451 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | abs_mpjpe_mm | +0.001 | 4/9 | 0.31947 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | root_err_mm | +0.000 | 0/9 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | rel_mpjpe_mm | +0.001 | 5/9 | 0.35706 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | pa_mpjpe_mm | -0.000 | 6/9 | 0.71813 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | abs_mpjpe_mm | -0.028 | 6/9 | 0.11359 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | root_err_mm | +0.000 | 0/9 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | rel_mpjpe_mm | -0.013 | 6/9 | 0.37056 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | pa_mpjpe_mm | +0.004 | 6/9 | 0.46505 | 1.00000 |

## 阶段 2A 判定

最低总体 Abs 的 A 臂在 **E03** 的 Abs 为 **234.696 mm**，总体 Rel 为 **116.897 mm**。
正式物理判定待全量运行。

正式运行估计 25.9 分钟。估时按冒烟实测的单步和单查询时间外推。
Gap 采用预设操作口径。B−A 的 Root 或 Rel 差值达到 10 mm 即记为大 Gap。

```cmd
python -B -u V4_Stage2A_InRoomNeuralAudit\run_stage2a.py --mode full --device cuda
```
