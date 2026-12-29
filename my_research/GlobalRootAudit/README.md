# 第 19b 步：GlobalRootAudit（global-root-v2）

## 核心裁决
- **H19a：** 五层正交分解为 room、subject、action_main、subj_x_action_spot、dynamic；方差和守恒。自动判定垂直轴为 `1`（方向 `1`）。
- **H19b：** 轴独立路由绝对 MPJPE 为 224.200 mm；共享 `(T, gamma0)` 对照为 224.699 mm。
- **H19c：** 最佳特征组由每个外层折的源域 Inner-LORO 误差独立选择；总体源域选择为 `feat_all_plus_tf105`，各折见表 3。

## 哨兵核对

```json
{
  "constant_geom_median_rel_mm": 115.35697996908331,
  "step18b_rel_mm": 112.60312006628097,
  "oracle_frame_root_abs_mm": 112.60312006628098
}
```

## 表 1：H19a 根方差正交拆解（占比 %）

| 成分 | X | Y | Z |
|---|---:|---:|---:|
| room | 12.88 | 2.29 | 0.17 |
| subject | 26.32 | 17.89 | 26.23 |
| action_main | 11.59 | 43.39 | 26.33 |
| subj_x_action_spot | 19.81 | 11.14 | 38.43 |
| dynamic | 29.40 | 25.28 | 8.84 |

## 表 2：绝对 MPJPE / 根误差（mm）

| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |
|---|---:|---:|---:|---:|---:|---:|
| `const_root_step18b_rel` | 226.017 / 183.267 | 241.823 / 202.442 | 194.404 / 144.917 | 219.534 / 175.598 | 211.596 / 165.161 | 246.919 / 209.042 |
| `const_root_const_rel` | 227.957 / 183.267 | 243.743 / 202.442 | 196.385 / 144.917 | 222.485 / 175.598 | 213.242 / 165.161 | 248.145 / 209.042 |
| `oracle_action27_root_step18b_rel` | 219.319 / 171.136 | 232.733 / 185.354 | 192.491 / 142.701 | 216.374 / 166.823 | 203.823 / 151.224 | 237.760 / 195.362 |
| `oracle_room_mean_root_step18b_rel` | 207.483 / 161.694 | 225.848 / 183.479 | 170.751 / 118.123 | 191.427 / 141.638 | 208.472 / 161.754 | 222.549 / 181.690 |
| `oracle_room_plus_action_root_step18b_rel` | 200.321 / 148.449 | 217.287 / 166.453 | 166.389 / 112.443 | 188.544 / 132.389 | 200.954 / 148.159 | 211.464 / 164.800 |
| `oracle_rec_mean_root_step18b_rel` | 136.424 / 53.510 | 157.186 / 80.265 | 94.899 / 0.000 | 137.098 / 55.175 | 136.223 / 52.174 | 135.951 / 53.181 |
| `routed_action27_root_axis_step18b_rel` | 224.200 / 181.011 | 239.629 / 199.779 | 193.343 / 143.476 | 217.381 / 172.608 | 210.229 / 163.731 | 244.991 / 206.695 |
| `routed_action27_root_shared_step18b_rel` | 224.699 / 181.624 | 240.125 / 200.413 | 193.848 / 144.047 | 217.634 / 172.975 | 210.735 / 164.385 | 245.730 / 207.513 |
| `routed_action27_root_axis_perm_step18b_rel` | 226.772 / 184.130 | 242.366 / 203.111 | 195.585 / 146.167 | 219.904 / 175.806 | 212.925 / 166.820 | 247.488 / 209.764 |
| `phys_ridge_best_root_step18b_rel` | 228.341 / 185.954 | 244.718 / 205.554 | 195.586 / 146.753 | 221.681 / 177.754 | 218.848 / 174.220 | 244.493 / 205.887 |
| `phys_ridge_best_root_perm_step18b_rel` | 228.130 / 186.102 | 243.591 / 204.698 | 197.209 / 148.908 | 223.816 / 180.390 | 215.562 / 171.145 | 245.013 / 206.769 |
| `oracle_frame_root_step18b_rel` | 112.603 / 0.000 | 121.455 / 0.000 | 94.899 / 0.000 | 112.518 / 0.000 | 113.425 / 0.000 | 111.867 / 0.000 |

注：表 2 每个根 RMSE XYZ 为骨盆关节 index=0 的 XYZ 均方根；相对姿态冻结主干哨兵见上。

## 表 3：H19c 物理特征探针（same-room 与 strict-cross-room）

| 特征组 | same-room mean R² X/Y/Z | strict-cross-room R² X/Y/Z | strict-cross-room RMSE X/Y/Z (mm) | α=10⁶ 比例 X/Y/Z |
|---|---|---|---|---|
| `feat_rssi_amp` | [-1.455, -0.134, -0.535] | [-0.764, -0.101, -0.005] | [137.0, 66.4, 115.8] | [0.33, 0.67, 0.67] |
| `feat_tof_proxy` | [-0.982, -0.024, -0.358] | [-0.868, -0.09, -0.015] | [142.9, 66.1, 116.4] | [0.33, 0.33, 0.67] |
| `feat_aoa_proxy` | [-0.893, -0.062, -0.583] | [-0.764, -0.067, -0.033] | [137.9, 65.4, 117.6] | [0.33, 0.67, 0.0] |
| `feat_tf105` | [-1.05, -0.007, -0.402] | [-0.744, 0.015, 0.003] | [134.9, 62.8, 115.4] | [0.33, 0.0, 0.33] |
| `feat_all_phys` | [-0.972, -0.253, -0.555] | [-0.7, -0.115, -0.015] | [134.8, 66.8, 116.3] | [0.67, 0.67, 0.67] |
| `feat_all_plus_tf105` | [-0.918, -0.082, -0.415] | [-0.832, -0.037, -0.033] | [138.2, 64.4, 117.2] | [0.33, 0.0, 0.67] |

每折 Inner-LORO 选出的特征组：

| held | feature | Inner-LORO 3D RMSE (mm) |
|---|---|---:|
| E01 | `feat_tf105` | 108.951 |
| E02 | `feat_rssi_amp` | 117.196 |
| E03 | `feat_all_plus_tf105` | 97.743 |

## 表 4：配对检验

| arm | ref | metric | Δ mm | p | Holm p |
|---|---|---|---:|---:|---:|
| `const_root_step18b_rel` | `const_root_const_rel` | abs_mpjpe_mm | -1.941 | 9.999e-05 | 0.0011 |
| `routed_action27_root_axis_step18b_rel` | `const_root_step18b_rel` | abs_mpjpe_mm | -1.816 | 0.0005999 | 0.0048 |
| `routed_action27_root_axis_step18b_rel` | `const_root_step18b_rel` | root_err_mm | -2.256 | 0.0008999 | 0.006299 |
| `routed_action27_root_shared_step18b_rel` | `const_root_step18b_rel` | abs_mpjpe_mm | -1.317 | 0.0141 | 0.08459 |
| `routed_action27_root_shared_step18b_rel` | `const_root_step18b_rel` | root_err_mm | -1.643 | 0.0151 | 0.08459 |
| `routed_action27_root_axis_step18b_rel` | `routed_action27_root_axis_perm_step18b_rel` | abs_mpjpe_mm | -2.572 | 0.0002 | 0.002 |
| `routed_action27_root_axis_step18b_rel` | `routed_action27_root_axis_perm_step18b_rel` | root_err_mm | -3.118 | 0.0003 | 0.0027 |
| `phys_ridge_best_root_step18b_rel` | `const_root_step18b_rel` | abs_mpjpe_mm | +2.324 | 0.2701 | 1 |
| `phys_ridge_best_root_step18b_rel` | `const_root_step18b_rel` | root_err_mm | +2.687 | 0.3012 | 1 |
| `phys_ridge_best_root_step18b_rel` | `phys_ridge_best_root_perm_step18b_rel` | abs_mpjpe_mm | +0.210 | 0.913 | 1 |
| `phys_ridge_best_root_step18b_rel` | `phys_ridge_best_root_perm_step18b_rel` | root_err_mm | -0.148 | 0.9456 | 1 |

## H19b 每折参数

| held | γx/γy/γz | Tx/Ty/Tz | shared γ0 | shared T |
|---|---|---|---:|---:|
| E01 | [0, 1.0, 1.0] | [0.5, 0.5, 0.5] | 1 | 0.5 |
| E02 | [0.2, 1.0, 1.0] | [0.5, 0.5, 0.5] | 1 | 0.5 |
| E03 | [0, 1.0, 1.0] | [0.5, 0.5, 0.5] | 1 | 0.5 |

## 复现

从 `benchmark_research/gemini` 根目录运行：

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -B GlobalRootAudit/test_probe.py
if ($LASTEXITCODE -ne 0) { throw "GlobalRootAudit v2 tests failed" }
python -B -u GlobalRootAudit/run_probe.py --device cuda --workers 4
```

- `root_phys_features_E01_E03.npz`：global-root-v2 原始幅值物理代理特征。
- `step18b_logits_E01_E03.npz`：global-root-v2，每个 outer fold 独立保存 OOF/held logits。
- `global_root_audit_E01_E03.json`：完整逐折、分组和配对统计。
