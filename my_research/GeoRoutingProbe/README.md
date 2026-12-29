# 第 18a 步｜几何感知原型路由

常数 **115.357 mm**；按真动作选择源域原型的 Oracle **81.095 mm**（-34.262 mm）。两个复现误差均小于 0.05 mm。Oracle 只用于诊断固定原型库。

- **Inner-LORO**：固定收缩 CE 为 113.409 mm；同一搜索网格改用源域内跨人 select 为 114.067 mm，差 -0.658 mm。第 17 步原报告为 113.899 mm，其温度与收缩网格不同，单列作为历史参照。
- **熵门控**：在各自校准后，CE 熵门控相对固定门控 -0.314 mm。
- **几何感知训练**：保持 `source_norm` 与熵门控，相对 CE +1.013 mm。
- **房间对齐**：几何路由 `room_norm` 相对 `source_norm` -0.429 mm（Holm p=0.0009999）；相对联合置换 -2.682 mm（Holm p=0.0009999）。
- `ce_inner_loro_entropy`：113.096 mm，较常数 -2.261 mm，3/3 折改善，Holm p=0.0009999，达到校正后显著下降。
- `geo_router_source_norm`：114.108 mm，较常数 -1.249 mm，3/3 折改善，Holm p=0.0009999，达到校正后显著下降。
- `geo_router_room_norm`：113.679 mm，较常数 -1.678 mm，3/3 折改善，Holm p=0.0009999，达到校正后显著下降。

训练原型由内层训练房构建；最终原型严格使用外层 fit 的 432 段，路由权重用全部 540 段源域录像重拟合。`source_norm` 使用路由器相应训练集的统计量；`room_norm` 在每个房间分别用该房间全部无标签录像标准化，属于传导式设置，要求推理时能取得目标房间录像集合。每段只广播一份相对姿态，时序动态恢复率为 0，不评估绝对位置改进。

## 27 类跨房间分类

| Held | 源域 Top-1 / Top-5 | 房间 Top-1 / Top-5 | 源域 Fisher | 房间 Fisher |
|---|---:|---:|---:|---:|
| E01 | 27.41% / 75.56% | 27.04% / 77.41% | 0.05845 | 1.474e-29 |
| E02 | 22.96% / 59.63% | 21.48% / 56.30% | 0.05434 | 1.474e-29 |
| E03 | 21.48% / 59.26% | 19.63% / 62.96% | 0.06683 | 1.474e-29 |
| 三折等权 | 23.95% / 64.81% | 22.72% / 65.56% | 0.05987 | 1.474e-29 |
| 第 17 步历史参照 | 23.21% / 64.81% | — | 0.0599 | — |

本步诊断用各标准化口径的 CE 线性头，C 由对应的固定收缩 Inner-LORO 姿态目标选定；第 17 步分类诊断用 select 准确率选 C。Fisher 比只衡量房间均值差；逐房中心化会按构造消去该差异，不证明分类或姿态已对齐。

## 七臂 Held 结果

每格为相对 MPJPE / PA-MPJPE（mm）。

| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |
|---|---:|---:|---:|---:|---:|---:|
| `constant_geom_median` | 115.357 / 102.716 | 124.859 / 101.248 | 96.353 / 105.652 | 116.283 / 103.856 | 115.554 / 101.717 | 114.234 / 102.574 |
| `ce_inner_loro_fixed` | 113.409 / 99.185 | 122.510 / 97.900 | 95.208 / 101.755 | 113.474 / 99.925 | 114.247 / 98.059 | 112.507 / 99.570 |
| `ce_inner_loro_entropy` | 113.096 / 98.987 | 122.032 / 97.476 | 95.223 / 102.009 | 113.293 / 99.650 | 114.018 / 98.274 | 111.975 / 99.037 |
| `geo_router_source_norm` | 114.108 / 101.037 | 123.062 / 99.275 | 96.200 / 104.561 | 114.878 / 101.976 | 114.466 / 100.070 | 112.981 / 101.064 |
| `geo_router_room_norm` | 113.679 / 100.682 | 122.381 / 98.533 | 96.275 / 104.981 | 114.437 / 101.949 | 113.997 / 99.683 | 112.602 / 100.414 |
| `geo_router_room_norm_perm` | 116.361 / 103.330 | 125.745 / 102.114 | 97.593 / 105.761 | 117.037 / 104.417 | 116.891 / 102.420 | 115.155 / 103.151 |
| `oracle_action27_proto` | 81.095 / 65.590 | 89.078 / 66.956 | 65.129 / 62.859 | 79.054 / 64.834 | 84.287 / 66.815 | 79.943 / 65.122 |

## 每折校准

| Held | 路由器 | C 或 wd | T | gamma0 | 内层 MPJPE (mm) | Held 平均 gamma |
|---|---|---:|---:|---:|---:|---:|
| E01 | `ce_inner_loro_fixed` | 0.03 | 0.5 | 0.4 | 114.516 | 0.4000 |
| E01 | `ce_inner_loro_entropy` | 0.03 | 0.5 | 0.8 | 114.424 | 0.3600 |
| E01 | `geo_router_source_norm` | 0.001 | 1 | 0.6 | 114.843 | 0.2804 |
| E01 | `geo_router_room_norm` | 0.001 | 0.5 | 0.4 | 114.618 | 0.2494 |
| E01 | `ce_select_fixed_matched_grid` | 0.1 | 0.5 | 0.4 | 108.293 | 0.4000 |
| E01 | `room_norm_ce_diagnostic` | 0.03 | 0.5 | 0.4 | 114.049 | — |
| E02 | `ce_inner_loro_fixed` | 0.03 | 0.5 | 0.6 | 113.185 | 0.6000 |
| E02 | `ce_inner_loro_entropy` | 0.03 | 0.5 | 1 | 112.624 | 0.4523 |
| E02 | `geo_router_source_norm` | 0.001 | 1 | 0.8 | 114.157 | 0.3073 |
| E02 | `geo_router_room_norm` | 0.001 | 0.5 | 0.6 | 113.577 | 0.3576 |
| E02 | `ce_select_fixed_matched_grid` | 0.3 | 1 | 0.8 | 102.445 | 0.8000 |
| E02 | `room_norm_ce_diagnostic` | 0.03 | 0.5 | 0.6 | 112.510 | — |
| E03 | `ce_inner_loro_fixed` | 0.01 | 0.5 | 0.4 | 114.691 | 0.4000 |
| E03 | `ce_inner_loro_entropy` | 0.03 | 0.5 | 0.8 | 114.733 | 0.3234 |
| E03 | `geo_router_source_norm` | 0.001 | 1 | 0.8 | 114.827 | 0.3201 |
| E03 | `geo_router_room_norm` | 0.001 | 1 | 1 | 114.621 | 0.3954 |
| E03 | `ce_select_fixed_matched_grid` | 1 | 2 | 0.6 | 107.256 | 0.6000 |
| E03 | `room_norm_ce_diagnostic` | 0.03 | 0.5 | 0.4 | 114.540 | — |

`ce_select_fixed_matched_grid` 是独立校准对照，只有该行使用 fit → select。置换同时重排概率向量和逐样本 gamma，保持二者配对。PyTorch 线性头有 2,862 个参数；L-BFGS 的损失、迭代数和梯度记录在 JSON 中。

## 30 人配对检验

差值为实验臂减参照，负数有利。10,000 次双侧符号翻转，10 项联合 Holm 校正。

| 实验臂 | 参照 | 指标 | 差值 (mm) | p | Holm p |
|---|---|---|---:|---:|---:|
| `ce_inner_loro_entropy` | `constant_geom_median` | relative_mpjpe_mm | -2.261 | 9.999e-05 | 0.0009999 |
| `ce_inner_loro_entropy` | `constant_geom_median` | pa_mpjpe_mm | -3.729 | 9.999e-05 | 0.0009999 |
| `geo_router_source_norm` | `constant_geom_median` | relative_mpjpe_mm | -1.249 | 9.999e-05 | 0.0009999 |
| `geo_router_source_norm` | `constant_geom_median` | pa_mpjpe_mm | -1.679 | 9.999e-05 | 0.0009999 |
| `geo_router_room_norm` | `constant_geom_median` | relative_mpjpe_mm | -1.678 | 9.999e-05 | 0.0009999 |
| `geo_router_room_norm` | `constant_geom_median` | pa_mpjpe_mm | -2.034 | 9.999e-05 | 0.0009999 |
| `geo_router_room_norm` | `geo_router_room_norm_perm` | relative_mpjpe_mm | -2.682 | 9.999e-05 | 0.0009999 |
| `geo_router_room_norm` | `geo_router_room_norm_perm` | pa_mpjpe_mm | -2.648 | 9.999e-05 | 0.0009999 |
| `geo_router_room_norm` | `geo_router_source_norm` | relative_mpjpe_mm | -0.429 | 0.0003 | 0.0009999 |
| `geo_router_room_norm` | `geo_router_source_norm` | pa_mpjpe_mm | -0.355 | 0.0135 | 0.0135 |

## 复现

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -B my_method/GeoRoutingProbe/test_probe.py
python -B -u my_method/GeoRoutingProbe/run_probe.py --device cpu
```

结果：[geo_routing_E01_E03.json](geo_routing_E01_E03.json)。
