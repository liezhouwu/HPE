# 第 16b 步｜跨房间静态原型路由

常数底线复现为 **115.3570 mm**，与 115.357 mm 的差值为 **0.0000 mm**。按真值二态路由为 **114.364 mm（-0.993）**，按真值 27 类路由为 **81.095 mm（-34.262）**。这是固定原型库下真动作标签的诊断结果，不是任意路由策略的数学上界。

- **零标签二态软路由**：114.827 mm，较常数 -0.530 mm （3/3 折改善，Holm p=0.0024，三折均改善且校正后显著）；较概率置换 -1.152 mm（Holm p=0.0012）。
- **零标签27 类软路由**：118.789 mm，较常数 +3.432 mm （0/3 折改善，Holm p=0.0012，未达到三折均改善且校正后显著的标准）；较概率置换 -2.716 mm（Holm p=0.0012）。

全部 7 臂每段录像 50 帧只输出一个相对姿态，根位移预测为零，录像动态恢复率均为 **0.000%**。路由结果只检验录像级静态姿态先验，不能说明逐帧运动是否可解码。

## Held 结果

每个单元格为相对 MPJPE / PA-MPJPE（mm，越低越好）。

| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |
|---|---:|---:|---:|---:|---:|---:|
| `constant_geom_median` | 115.357 / 102.716 | 124.859 / 101.248 | 96.353 / 105.652 | 116.283 / 103.856 | 115.554 / 101.717 | 114.234 / 102.574 |
| `oracle_binary_proto` | 114.364 / 101.867 | 124.325 / 100.888 | 94.443 / 103.825 | 115.059 / 102.844 | 114.725 / 101.014 | 113.309 / 101.743 |
| `oracle_action27_proto` | 81.095 / 65.590 | 89.078 / 66.956 | 65.129 / 62.859 | 79.054 / 64.834 | 84.287 / 66.815 | 79.943 / 65.122 |
| `soft_binary_amp_dyn` | 114.827 / 102.122 | 124.674 / 100.981 | 95.133 / 104.405 | 115.741 / 103.218 | 115.152 / 101.280 | 113.589 / 101.869 |
| `soft_action27_amp_dyn` | 118.789 / 103.686 | 127.187 / 102.533 | 101.992 / 105.993 | 117.550 / 102.836 | 122.812 / 106.677 | 116.004 / 101.547 |
| `random_binary_proto` | 115.979 / 102.812 | 125.348 / 101.395 | 97.242 / 105.647 | 116.605 / 103.825 | 116.658 / 101.993 | 114.674 / 102.618 |
| `random_action27_proto` | 121.504 / 105.909 | 129.977 / 105.347 | 104.560 / 107.032 | 118.764 / 103.751 | 127.226 / 109.761 | 118.523 / 104.214 |

## 30 人配对检验

Δ 为实验臂减对照，单位 mm。seed 42，10,000 次双侧符号翻转，12 项联合 Holm 校正。

| 实验臂 | 对照 | 端点 | Δ (mm) | p | Holm p |
|---|---|---|---:|---:|---:|
| `oracle_binary_proto` | `constant_geom_median` | `relative_mpjpe_mm` | -0.993 | 0.00010 | 0.00120 |
| `oracle_binary_proto` | `constant_geom_median` | `pa_mpjpe_mm` | -0.849 | 0.00010 | 0.00120 |
| `oracle_action27_proto` | `constant_geom_median` | `relative_mpjpe_mm` | -34.262 | 0.00010 | 0.00120 |
| `oracle_action27_proto` | `constant_geom_median` | `pa_mpjpe_mm` | -37.125 | 0.00010 | 0.00120 |
| `soft_binary_amp_dyn` | `constant_geom_median` | `relative_mpjpe_mm` | -0.530 | 0.00120 | 0.00240 |
| `soft_binary_amp_dyn` | `constant_geom_median` | `pa_mpjpe_mm` | -0.593 | 0.00010 | 0.00120 |
| `soft_binary_amp_dyn` | `random_binary_proto` | `relative_mpjpe_mm` | -1.152 | 0.00010 | 0.00120 |
| `soft_binary_amp_dyn` | `random_binary_proto` | `pa_mpjpe_mm` | -0.690 | 0.00010 | 0.00120 |
| `soft_action27_amp_dyn` | `constant_geom_median` | `relative_mpjpe_mm` | +3.432 | 0.00010 | 0.00120 |
| `soft_action27_amp_dyn` | `constant_geom_median` | `pa_mpjpe_mm` | +0.971 | 0.17198 | 0.17198 |
| `soft_action27_amp_dyn` | `random_action27_proto` | `relative_mpjpe_mm` | -2.716 | 0.00020 | 0.00120 |
| `soft_action27_amp_dyn` | `random_action27_proto` | `pa_mpjpe_mm` | -2.222 | 0.00040 | 0.00120 |

## 协议与复现

只读 E01–E03 已有缓存，共 810 段。每折原型只用 fit 的 432 段真值；分类器在 fit 上训练候选 C，用 108 段 select 选参，再用 540 段 source 重拟合标准化和权重。held 的 270 段只用于推理与评分，真动作标签只用于 Oracle 和评估。置换在同一 held 房间内进行，保持完整概率向量的集合不变。

从 `benchmark_research` 根目录执行（已有 JSON 时用 `--out` 指定新路径）：

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python -B my_method/PrototypeRoutingProbe/test_probe.py
python -B -u my_method/PrototypeRoutingProbe/run_probe.py
```

完整分动作、分受试者结果及各折原型、选参：[prototype_routing_E01_E03.json](prototype_routing_E01_E03.json)。
