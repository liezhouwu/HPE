# V4 Stage 2A 同房神经时空上限与单人适配审计

运行模式 `full`，30 人、810 段。
运行环境 `cuda`，NVIDIA GeForce RTX 5060 Laptop GPU，PyTorch 2.13.0+cu130。
总耗时 1378.7 秒。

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

双流单段前向 2.165 ms，batch=1，预热后同步计时 50 次，输入已在计算设备。

| 阶段 | 秒 | 训练步数 | 计时样本数 |
| --- | --- | --- | --- |
| K9 training | 605.90 | 48600 | 120 |
| K9 inference | 2.00 | 0 | 360 |
| inner pretraining | 41.99 | 3000 | 6 |
| source adaptation | 474.65 | 43200 | 1920 |
| source inference | 55.26 | 0 | 17280 |
| outer pretraining | 42.84 | 3000 | 3 |
| K1 adaptation | 11.58 | 900 | 60 |
| shuffled K1 adaptation | 11.59 | 900 | 60 |
| K1 inference | 14.60 | 0 | 2160 |

## 历史回放与评估口径

冻结 ours_v2 的 E01–E03 复现目标为 223.848 / 180.933 / 112.111 / 97.943 mm。入口强校验四项误差均小于 0.05 mm。
所有表按受试者等权聚合。Root RMSE 先等权聚合受试者 MSE 再开方。
内层单源房互验使用拟合房 GT 计算根中心、几何中位姿态及 EB 方差。外层迁移使用冻结 V3 预测与 Probe F 的 EB 公式。
K=1 适配每次仅访问锚点受试者，查询逐人独立推理。

## 标尺 A（K=9）

| 臂 | 房间 | Abs (mm) | Root (mm) | Rel (mm) | PA (mm) | Root RMSE XYZ (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| A1_K9_DynOnly | Overall | 220.818 | 173.375 | 118.405 | 103.712 | 136.038 / 77.831 / 132.950 |
| A1_K9_DynOnly | E01 | 202.522 | 150.062 | 118.391 | 103.940 | 115.180 / 75.819 / 117.311 |
| A1_K9_DynOnly | E02 | 222.087 | 171.241 | 121.123 | 104.210 | 136.653 / 77.132 / 128.721 |
| A1_K9_DynOnly | E03 | 237.845 | 198.823 | 115.701 | 102.986 | 153.552 / 80.467 / 150.653 |
| A1_K9_DynOnly_Mean | Overall | 223.973 | 176.503 | 118.866 | 104.329 | 140.462 / 78.440 / 133.193 |
| A1_K9_DynOnly_Mean | E01 | 203.388 | 150.200 | 118.963 | 104.729 | 115.175 / 76.791 / 117.622 |
| A1_K9_DynOnly_Mean | E02 | 224.656 | 174.689 | 120.838 | 104.099 | 140.088 / 78.514 / 130.502 |
| A1_K9_DynOnly_Mean | E03 | 243.875 | 204.622 | 116.796 | 104.158 | 162.168 / 79.982 / 149.517 |
| A2_K9_DualStream | Overall | 205.743 | 154.372 | 122.717 | 106.202 | 117.735 / 79.264 / 117.685 |
| A2_K9_DualStream | E01 | 191.843 | 133.709 | 123.697 | 106.244 | 95.233 / 76.639 / 103.884 |
| A2_K9_DualStream | E02 | 204.463 | 150.148 | 122.955 | 104.396 | 116.061 / 73.658 / 113.066 |
| A2_K9_DualStream | E03 | 220.923 | 179.259 | 121.501 | 107.967 | 138.005 / 86.888 / 134.064 |
| A3_K9_DualStream_ResV2 | Overall | 203.764 | 154.534 | 119.722 | 102.707 | 117.740 / 79.551 / 117.774 |
| A3_K9_DualStream_ResV2 | E01 | 188.952 | 134.203 | 119.443 | 101.690 | 95.539 / 76.717 / 104.553 |
| A3_K9_DualStream_ResV2 | E02 | 203.405 | 150.543 | 120.826 | 101.562 | 116.665 / 74.388 / 113.008 |
| A3_K9_DualStream_ResV2 | E03 | 218.934 | 178.855 | 118.896 | 104.869 | 137.293 / 86.984 / 133.830 |
| Upper/Nystrom_GPR/F3 | Overall | 207.784 | 160.880 | 117.492 | 99.807 | 128.782 / 75.324 / 120.094 |
| Upper/Nystrom_GPR/F3 | E01 | 189.085 | 138.056 | 115.721 | 98.790 | 110.265 / 73.325 / 103.084 |
| Upper/Nystrom_GPR/F3 | E02 | 212.277 | 161.449 | 120.518 | 100.893 | 127.285 / 75.290 / 117.814 |
| Upper/Nystrom_GPR/F3 | E03 | 221.989 | 183.136 | 116.238 | 99.739 | 146.268 / 77.304 / 136.971 |
| ours_v2 | Overall | 223.848 | 180.933 | 112.111 | 97.943 | 154.935 / 73.072 / 119.331 |
| ours_v2 | E01 | 216.986 | 172.558 | 111.870 | 97.941 | 148.075 / 69.868 / 106.391 |
| ours_v2 | E02 | 210.056 | 163.689 | 113.135 | 97.685 | 134.383 / 70.872 / 117.881 |
| ours_v2 | E03 | 244.502 | 206.554 | 111.327 | 98.204 | 178.967 / 78.194 / 132.305 |
| Baseline_3D_EB | Overall | 225.166 | 182.908 | 112.111 | 97.943 | 153.738 / 73.684 / 124.925 |
| Baseline_3D_EB | E01 | 215.705 | 171.209 | 111.870 | 97.941 | 139.406 / 70.217 / 117.552 |
| Baseline_3D_EB | E02 | 215.185 | 170.204 | 113.135 | 97.685 | 140.185 / 74.029 / 118.030 |
| Baseline_3D_EB | E03 | 244.607 | 207.312 | 111.327 | 98.204 | 178.383 / 76.664 / 138.092 |

## 标尺 B（K=1）

| 臂 | 房间 | Abs (mm) | Root (mm) | Rel (mm) | PA (mm) | Root RMSE XYZ (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | Overall | 225.264 | 182.908 | 113.106 | 98.224 | 153.738 / 73.684 / 124.925 |
| B1_K1_Adapter_RelOnly | E01 | 215.882 | 171.209 | 113.030 | 98.119 | 139.406 / 70.217 / 117.552 |
| B1_K1_Adapter_RelOnly | E02 | 215.505 | 170.204 | 114.221 | 98.122 | 140.185 / 74.029 / 118.030 |
| B1_K1_Adapter_RelOnly | E03 | 244.405 | 207.312 | 112.067 | 98.430 | 178.383 / 76.664 / 138.092 |
| B2_K1_Adapter_Joint | Overall | 225.333 | 182.978 | 113.104 | 98.223 | 152.171 / 75.959 / 127.182 |
| B2_K1_Adapter_Joint | E01 | 212.258 | 166.815 | 113.030 | 98.119 | 129.361 / 73.159 / 122.025 |
| B2_K1_Adapter_Joint | E02 | 216.531 | 171.303 | 114.219 | 98.121 | 141.538 / 74.597 / 118.916 |
| B2_K1_Adapter_Joint | E03 | 247.209 | 210.815 | 112.064 | 98.430 | 180.833 / 79.952 / 139.624 |
| GPR_Gated/F3/B2 | Overall | 222.490 | 179.779 | 112.111 | 97.943 | 150.237 / 73.881 / 124.128 |
| GPR_Gated/F3/B2 | E01 | 210.809 | 165.473 | 111.870 | 97.941 | 132.624 / 70.891 / 116.168 |
| GPR_Gated/F3/B2 | E02 | 212.899 | 167.495 | 113.135 | 97.685 | 137.225 / 74.184 / 116.520 |
| GPR_Gated/F3/B2 | E03 | 243.761 | 206.371 | 111.327 | 98.204 | 176.899 / 76.461 / 138.389 |
| ours_v2 | Overall | 223.848 | 180.933 | 112.111 | 97.943 | 154.935 / 73.072 / 119.331 |
| ours_v2 | E01 | 216.986 | 172.558 | 111.870 | 97.941 | 148.075 / 69.868 / 106.391 |
| ours_v2 | E02 | 210.056 | 163.689 | 113.135 | 97.685 | 134.383 / 70.872 / 117.881 |
| ours_v2 | E03 | 244.502 | 206.554 | 111.327 | 98.204 | 178.967 / 78.194 / 132.305 |
| Baseline_3D_EB | Overall | 225.166 | 182.908 | 112.111 | 97.943 | 153.738 / 73.684 / 124.925 |
| Baseline_3D_EB | E01 | 215.705 | 171.209 | 111.870 | 97.941 | 139.406 / 70.217 / 117.552 |
| Baseline_3D_EB | E02 | 215.185 | 170.204 | 113.135 | 97.685 | 140.185 / 74.029 / 118.030 |
| Baseline_3D_EB | E03 | 244.607 | 207.312 | 111.327 | 98.204 | 178.383 / 76.664 / 138.092 |

| 房间 | 臂 | LR | 候选 epoch | WD | Root/Rel 限幅 (mm) | 源域验证配对数 |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | B1_K1_Adapter_RelOnly | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |
| E01 | B2_K1_Adapter_Joint | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |
| E02 | B1_K1_Adapter_RelOnly | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |
| E02 | B2_K1_Adapter_Joint | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |
| E03 | B1_K1_Adapter_RelOnly | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |
| E03 | B2_K1_Adapter_Joint | 0.0003 | 15 | 0.05 | 100 / 50 | 180 |

最低总体 Abs 的 A 臂 `A3_K9_DualStream_ResV2` 与 B 臂 `B1_K1_Adapter_RelOnly`，B−A 的 Root 差值为 +28.375 mm，Rel 差值为 -6.616 mm。

## 物理归因与反作弊对照

| 臂 | 对照操作 | ΔAbs | ΔRoot | ΔRel | ΔPA |
| --- | --- | --- | --- | --- | --- |
| A3_K9_DualStream_ResV2 | doppler_flip | +0.190 | +0.000 | -0.673 | -0.443 |
| A3_K9_DualStream_ResV2 | frame_shuffle | +5.518 | +5.872 | +0.619 | +0.512 |
| B1_K1_Adapter_RelOnly | doppler_flip | -0.001 | +0.000 | -0.012 | -0.004 |
| B1_K1_Adapter_RelOnly | frame_shuffle | +0.006 | +0.000 | +0.001 | +0.003 |
| B1_K1_Adapter_RelOnly | clip_label_shuffle | +0.207 | +0.000 | +0.165 | +0.230 |

| K=1 臂 | 锚点 Abs 均值 | 中位数 | SD | 最差锚点 | 最差 Abs | 相对 EB 最大恶化 | 对应锚点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | 225.264 | 217.264 | 19.915 | S21 | 277.526 | +2.608 | S28 |
| B2_K1_Adapter_Joint | 225.333 | 216.578 | 22.925 | S21 | 293.306 | +15.406 | S21 |

| K=1 臂 | 锚点 | Abs (mm) | 相对 EB ΔAbs (mm) |
| --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | S01 | 267.733 | +0.249 |
| B1_K1_Adapter_RelOnly | S02 | 218.711 | +0.845 |
| B1_K1_Adapter_RelOnly | S03 | 215.453 | -0.569 |
| B1_K1_Adapter_RelOnly | S04 | 212.887 | +0.197 |
| B1_K1_Adapter_RelOnly | S05 | 213.417 | -1.029 |
| B1_K1_Adapter_RelOnly | S06 | 207.266 | +0.323 |
| B1_K1_Adapter_RelOnly | S07 | 197.773 | +1.909 |
| B1_K1_Adapter_RelOnly | S08 | 215.716 | -1.272 |
| B1_K1_Adapter_RelOnly | S09 | 201.761 | -1.231 |
| B1_K1_Adapter_RelOnly | S10 | 208.104 | +2.352 |
| B1_K1_Adapter_RelOnly | S11 | 219.465 | +1.886 |
| B1_K1_Adapter_RelOnly | S12 | 226.461 | -0.992 |
| B1_K1_Adapter_RelOnly | S13 | 220.549 | +2.300 |
| B1_K1_Adapter_RelOnly | S14 | 212.513 | -0.367 |
| B1_K1_Adapter_RelOnly | S15 | 208.247 | +0.628 |
| B1_K1_Adapter_RelOnly | S16 | 214.656 | -0.834 |
| B1_K1_Adapter_RelOnly | S17 | 211.053 | +0.274 |
| B1_K1_Adapter_RelOnly | S18 | 215.818 | +0.284 |
| B1_K1_Adapter_RelOnly | S19 | 213.458 | -0.244 |
| B1_K1_Adapter_RelOnly | S20 | 212.837 | +0.269 |
| B1_K1_Adapter_RelOnly | S21 | 277.526 | -0.374 |
| B1_K1_Adapter_RelOnly | S22 | 251.418 | -0.322 |
| B1_K1_Adapter_RelOnly | S23 | 229.485 | -0.650 |
| B1_K1_Adapter_RelOnly | S24 | 269.609 | -0.686 |
| B1_K1_Adapter_RelOnly | S25 | 236.554 | -2.163 |
| B1_K1_Adapter_RelOnly | S26 | 245.964 | -0.543 |
| B1_K1_Adapter_RelOnly | S27 | 228.885 | +0.452 |
| B1_K1_Adapter_RelOnly | S28 | 245.679 | +2.608 |
| B1_K1_Adapter_RelOnly | S29 | 232.359 | +0.885 |
| B1_K1_Adapter_RelOnly | S30 | 226.572 | -1.228 |
| B2_K1_Adapter_Joint | S01 | 267.335 | -0.149 |
| B2_K1_Adapter_Joint | S02 | 213.778 | -4.088 |
| B2_K1_Adapter_Joint | S03 | 209.074 | -6.948 |
| B2_K1_Adapter_Joint | S04 | 209.647 | -3.043 |
| B2_K1_Adapter_Joint | S05 | 207.475 | -6.971 |
| B2_K1_Adapter_Joint | S06 | 203.330 | -3.614 |
| B2_K1_Adapter_Joint | S07 | 196.069 | +0.204 |
| B2_K1_Adapter_Joint | S08 | 210.598 | -6.391 |
| B2_K1_Adapter_Joint | S09 | 203.621 | +0.629 |
| B2_K1_Adapter_Joint | S10 | 201.652 | -4.100 |
| B2_K1_Adapter_Joint | S11 | 221.344 | +3.764 |
| B2_K1_Adapter_Joint | S12 | 231.646 | +4.194 |
| B2_K1_Adapter_Joint | S13 | 224.077 | +5.829 |
| B2_K1_Adapter_Joint | S14 | 209.521 | -3.359 |
| B2_K1_Adapter_Joint | S15 | 208.109 | +0.490 |
| B2_K1_Adapter_Joint | S16 | 215.122 | -0.368 |
| B2_K1_Adapter_Joint | S17 | 211.395 | +0.616 |
| B2_K1_Adapter_Joint | S18 | 218.034 | +2.500 |
| B2_K1_Adapter_Joint | S19 | 210.986 | -2.716 |
| B2_K1_Adapter_Joint | S20 | 215.079 | +2.511 |
| B2_K1_Adapter_Joint | S21 | 293.306 | +15.406 |
| B2_K1_Adapter_Joint | S22 | 257.658 | +5.918 |
| B2_K1_Adapter_Joint | S23 | 226.859 | -3.276 |
| B2_K1_Adapter_Joint | S24 | 273.864 | +3.570 |
| B2_K1_Adapter_Joint | S25 | 242.245 | +3.528 |
| B2_K1_Adapter_Joint | S26 | 243.692 | -2.815 |
| B2_K1_Adapter_Joint | S27 | 226.209 | -2.224 |
| B2_K1_Adapter_Joint | S28 | 244.110 | +1.038 |
| B2_K1_Adapter_Joint | S29 | 238.909 | +7.436 |
| B2_K1_Adapter_Joint | S30 | 225.242 | -2.558 |

## 受试者配对符号翻转与 Holm 校正

N=30，seed=42，10,000 次双侧置换。差值为左臂减右臂。

### Family A

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| A1_K9_DynOnly | ours_v2 | abs_mpjpe_mm | -3.030 | 18/30 | 0.63344 | 1.00000 |
| A1_K9_DynOnly | ours_v2 | root_err_mm | -7.558 | 20/30 | 0.27137 | 1.00000 |
| A1_K9_DynOnly | ours_v2 | rel_mpjpe_mm | +6.294 | 1/30 | 0.00010 | 0.00360 |
| A1_K9_DynOnly | ours_v2 | pa_mpjpe_mm | +5.769 | 0/30 | 0.00010 | 0.00360 |
| A1_K9_DynOnly | Baseline_3D_EB | abs_mpjpe_mm | -4.348 | 20/30 | 0.35866 | 1.00000 |
| A1_K9_DynOnly | Baseline_3D_EB | root_err_mm | -9.533 | 22/30 | 0.05409 | 0.37866 |
| A1_K9_DynOnly | Baseline_3D_EB | rel_mpjpe_mm | +6.294 | 1/30 | 0.00010 | 0.00360 |
| A1_K9_DynOnly | Baseline_3D_EB | pa_mpjpe_mm | +5.769 | 0/30 | 0.00010 | 0.00360 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | +13.034 | 9/30 | 0.00350 | 0.04900 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | root_err_mm | +12.495 | 8/30 | 0.00900 | 0.09899 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | +0.913 | 12/30 | 0.37206 | 1.00000 |
| A1_K9_DynOnly | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | +3.905 | 5/30 | 0.00010 | 0.00360 |
| A2_K9_DualStream | ours_v2 | abs_mpjpe_mm | -18.105 | 21/30 | 0.00810 | 0.09719 |
| A2_K9_DualStream | ours_v2 | root_err_mm | -26.561 | 24/30 | 0.00120 | 0.01920 |
| A2_K9_DualStream | ours_v2 | rel_mpjpe_mm | +10.607 | 1/30 | 0.00010 | 0.00360 |
| A2_K9_DualStream | ours_v2 | pa_mpjpe_mm | +8.259 | 1/30 | 0.00010 | 0.00360 |
| A2_K9_DualStream | Baseline_3D_EB | abs_mpjpe_mm | -19.423 | 23/30 | 0.00030 | 0.00540 |
| A2_K9_DualStream | Baseline_3D_EB | root_err_mm | -28.536 | 27/30 | 0.00020 | 0.00440 |
| A2_K9_DualStream | Baseline_3D_EB | rel_mpjpe_mm | +10.607 | 1/30 | 0.00010 | 0.00360 |
| A2_K9_DualStream | Baseline_3D_EB | pa_mpjpe_mm | +8.259 | 1/30 | 0.00010 | 0.00360 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | -2.041 | 13/30 | 0.47075 | 1.00000 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | root_err_mm | -6.508 | 19/30 | 0.03550 | 0.31947 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | +5.225 | 4/30 | 0.00020 | 0.00440 |
| A2_K9_DualStream | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | +6.395 | 3/30 | 0.00010 | 0.00360 |
| A3_K9_DualStream_ResV2 | ours_v2 | abs_mpjpe_mm | -20.084 | 21/30 | 0.00440 | 0.05719 |
| A3_K9_DualStream_ResV2 | ours_v2 | root_err_mm | -26.400 | 23/30 | 0.00130 | 0.01950 |
| A3_K9_DualStream_ResV2 | ours_v2 | rel_mpjpe_mm | +7.611 | 2/30 | 0.00010 | 0.00360 |
| A3_K9_DualStream_ResV2 | ours_v2 | pa_mpjpe_mm | +4.764 | 1/30 | 0.00010 | 0.00360 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | abs_mpjpe_mm | -21.402 | 24/30 | 0.00030 | 0.00540 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | root_err_mm | -28.375 | 27/30 | 0.00020 | 0.00440 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | rel_mpjpe_mm | +7.611 | 2/30 | 0.00010 | 0.00360 |
| A3_K9_DualStream_ResV2 | Baseline_3D_EB | pa_mpjpe_mm | +4.764 | 1/30 | 0.00010 | 0.00360 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | abs_mpjpe_mm | -4.020 | 18/30 | 0.13159 | 0.78952 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | root_err_mm | -6.346 | 20/30 | 0.03890 | 0.31947 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | rel_mpjpe_mm | +2.229 | 10/30 | 0.02800 | 0.27997 |
| A3_K9_DualStream_ResV2 | Upper/Nystrom_GPR/F3 | pa_mpjpe_mm | +2.900 | 6/30 | 0.00020 | 0.00440 |

### Family B

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| B1_K1_Adapter_RelOnly | ours_v2 | abs_mpjpe_mm | +1.416 | 16/30 | 0.70863 | 1.00000 |
| B1_K1_Adapter_RelOnly | ours_v2 | root_err_mm | +1.975 | 16/30 | 0.64714 | 1.00000 |
| B1_K1_Adapter_RelOnly | ours_v2 | rel_mpjpe_mm | +0.995 | 7/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | ours_v2 | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | abs_mpjpe_mm | +0.099 | 16/30 | 0.64884 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | root_err_mm | +0.000 | 0/30 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | rel_mpjpe_mm | +0.995 | 7/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | Baseline_3D_EB | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | abs_mpjpe_mm | +2.774 | 5/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | root_err_mm | +3.129 | 5/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | rel_mpjpe_mm | +0.995 | 7/30 | 0.00010 | 0.00240 |
| B1_K1_Adapter_RelOnly | GPR_Gated/F3/B2 | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | ours_v2 | abs_mpjpe_mm | +1.485 | 16/30 | 0.72993 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | root_err_mm | +2.044 | 16/30 | 0.67313 | 1.00000 |
| B2_K1_Adapter_Joint | ours_v2 | rel_mpjpe_mm | +0.994 | 7/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | ours_v2 | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | abs_mpjpe_mm | +0.167 | 16/30 | 0.84362 | 1.00000 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | root_err_mm | +0.069 | 15/30 | 0.93821 | 1.00000 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | rel_mpjpe_mm | +0.994 | 7/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | Baseline_3D_EB | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | abs_mpjpe_mm | +2.843 | 8/30 | 0.00030 | 0.00270 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | root_err_mm | +3.198 | 7/30 | 0.00020 | 0.00240 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | rel_mpjpe_mm | +0.994 | 7/30 | 0.00010 | 0.00240 |
| B2_K1_Adapter_Joint | GPR_Gated/F3/B2 | pa_mpjpe_mm | +0.280 | 2/30 | 0.00010 | 0.00240 |

### Family C

| 左臂 | 右臂 | 指标 | Δ mm | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | abs_mpjpe_mm | -0.190 | 15/30 | 0.69463 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | root_err_mm | +0.000 | 0/30 | 1.00000 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | rel_mpjpe_mm | +0.673 | 11/30 | 0.29387 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/doppler_flip | pa_mpjpe_mm | +0.443 | 12/30 | 0.37626 | 1.00000 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | abs_mpjpe_mm | -5.518 | 26/30 | 0.00010 | 0.00200 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | root_err_mm | -5.872 | 25/30 | 0.00010 | 0.00200 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | rel_mpjpe_mm | -0.619 | 25/30 | 0.00010 | 0.00200 |
| A3_K9_DualStream_ResV2 | A3_K9_DualStream_ResV2/frame_shuffle | pa_mpjpe_mm | -0.512 | 22/30 | 0.00050 | 0.00700 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | abs_mpjpe_mm | +0.001 | 15/30 | 0.65763 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | root_err_mm | +0.000 | 0/30 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | rel_mpjpe_mm | +0.012 | 11/30 | 0.00230 | 0.02990 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/doppler_flip | pa_mpjpe_mm | +0.004 | 9/30 | 0.01750 | 0.19248 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | abs_mpjpe_mm | -0.006 | 22/30 | 0.00370 | 0.04440 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | root_err_mm | +0.000 | 0/30 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | rel_mpjpe_mm | -0.001 | 15/30 | 0.83892 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/frame_shuffle | pa_mpjpe_mm | -0.003 | 15/30 | 0.10509 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | abs_mpjpe_mm | -0.207 | 25/30 | 0.00010 | 0.00200 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | root_err_mm | +0.000 | 0/30 | 1.00000 | 1.00000 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | rel_mpjpe_mm | -0.165 | 24/30 | 0.00010 | 0.00200 |
| B1_K1_Adapter_RelOnly | B1_K1_Adapter_RelOnly/clip_label_shuffle | pa_mpjpe_mm | -0.230 | 29/30 | 0.00010 | 0.00200 |

## 阶段 2A 判定

最低总体 Abs 的 A 臂在 **E03** 的 Abs 为 **218.934 mm**，总体 Rel 为 **119.722 mm**。
**本次审计触发 3 天线 WiFi 跨人上限门槛。** 复核论文目标与卖点。
Gap 采用预设操作口径。B−A 的 Root 或 Rel 差值达到 10 mm 即记为大 Gap。

```cmd
python -B -u V4_Stage2A_InRoomNeuralAudit\run_stage2a.py --mode full --device cuda
```
