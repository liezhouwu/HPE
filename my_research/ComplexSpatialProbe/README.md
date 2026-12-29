# 第 9 步：复数空间相位线性探针审计

本实验只读取 E01–E03 的 9 名受试者、27 个动作，共 243 段原始录像；直接读取每段 297 个 `.mat` 和 `ground_truth.npy`，未使用 `csi_cache`，未接触 E04。每个 64 packet 窗严格来自单段录像，输出为闭式 Ridge 线性探针。

## 结论摘要

- **单录像固定几何内存在明显可解码信息。** 在无重叠 `block_split` 上，lag4 的 `feat_mag`、`feat_dyn_cir`、`feat_cross_phase`、`feat_combined` 的去根 recording dynamic recovery 分别为 **+13.96%、+19.41%、+17.56%、+23.43%**；根位移 recovery 分别为 **+9.57%、+16.19%、+18.18%、+21.20%**。
- **跨人和跨房间没有转正。** Level 2 最好的构型结果是 `feat_cross_phase` 的 −4.14%，Level 3 最好也是 `feat_cross_phase` 的 −7.03%；根位移 recovery 在所有跨人/跨房间特征上均为负。
- **相位保留特征相对无相位基线有描述性增益，但不足以跨环境泛化。** Level 2 `feat_cross_phase` 比 `feat_mag` 高 +1.99 个百分点，Level 3 高 +3.90 个百分点；这些是受试者配对的探索性结果，经过同一比较族的 Holm 校正后不能作为稳定跨域突破。
- **t+4 对齐在单录像内非常关键。** Level 1 block 中，lag0 的 `feat_dyn_cir`/`feat_cross_phase` 仅有 +4.17%/+7.28% 构型 recovery，低于 lag4 的 +19.41%/+17.56%。跨人、跨房间的 lag4 相对 lag0 差异很小，说明时间同步本身成立，但不能解决环境/人的空间映射变化。

## 口径

- `feat_mag`：`log1p(|D|)`，288 维；`feat_dyn_cir`：跨子载波 IFFT 得到动态 CIR，384 维；`feat_cross_phase`：跨子载波相位梯度和跨天线互谱，288 维；`feat_combined`：960 维。CIR 和互谱使用复数相对结构，整体相位旋转测试误差小于 `1e-5`。
- `lag4` 使用 CSI 窗中心 `10*(t+4)+5` 与标签帧 `t` 对齐；`lag0` 使用 `10*t+5`。目标为去根相对姿态和录像内根位移。
- Level 1 交错切分使用奇偶帧互换，反映单录像可解码上限；`block_split` 使用前 25 帧和后 24 帧互换，并丢弃中心第 25 帧。第 24 与第 26 帧的 64 packet 窗无重叠。Level 2 在同房间 3 人中留一人；Level 3 留一房间。
- 特征和目标的均值/标准差、Ridge 权重全部只由当前训练集拟合。alpha 网格为 `{10, 100, 1000, 10000, 100000}`；验证折同样执行 packet overlap purge。

## 三层级主结果

| Level | Feature | Relative recording (%) | Relative pooled (%) | Root recording (%) | Root pooled (%) |
|---|---|---:|---:|---:|---:|
| within_recording_interleaved | `feat_mag` | +13.98 | +16.85 | +17.50 | +24.93 |
| within_recording_interleaved | `feat_dyn_cir` | +20.35 | +23.82 | +26.12 | +35.87 |
| within_recording_interleaved | `feat_cross_phase` | +19.02 | +23.12 | +28.38 | +38.03 |
| within_recording_interleaved | `feat_combined` | +24.84 | +28.82 | +31.25 | +42.30 |
| within_recording_block | `feat_mag` | +13.96 | +16.50 | +9.57 | +15.88 |
| within_recording_block | `feat_dyn_cir` | +19.41 | +22.68 | +16.19 | +25.24 |
| within_recording_block | `feat_cross_phase` | +17.56 | +21.62 | +18.18 | +27.26 |
| within_recording_block | `feat_combined` | +23.43 | +27.25 | +21.20 | +30.43 |
| within_room_cross_subject | `feat_mag` | -6.13 | -2.64 | -25.58 | -0.61 |
| within_room_cross_subject | `feat_dyn_cir` | -7.38 | -3.41 | -55.42 | -1.40 |
| within_room_cross_subject | `feat_cross_phase` | -4.14 | -1.74 | -17.48 | -0.64 |
| within_room_cross_subject | `feat_combined` | -9.46 | -4.27 | -63.81 | -1.82 |
| cross_room | `feat_mag` | -10.93 | -5.25 | -16.99 | -0.89 |
| cross_room | `feat_dyn_cir` | -8.62 | -4.19 | -29.13 | -1.73 |
| cross_room | `feat_cross_phase` | -7.03 | -3.33 | -14.12 | -0.61 |
| cross_room | `feat_combined` | -12.14 | -5.96 | -42.99 | -2.30 |

lag0 只对两个相位特征计算，作为时间对齐对照：

| Level | Feature | Relative recording (%) | Root recording (%) |
|---|---|---:|---:|
| within_recording_interleaved | `feat_dyn_cir_lag0` | +2.67 | +6.75 |
| within_recording_interleaved | `feat_cross_phase_lag0` | +5.43 | +13.40 |
| within_recording_block | `feat_dyn_cir_lag0` | +4.17 | +0.58 |
| within_recording_block | `feat_cross_phase_lag0` | +7.28 | +6.66 |
| within_room_cross_subject | `feat_dyn_cir_lag0` | -7.39 | -28.31 |
| within_room_cross_subject | `feat_cross_phase_lag0` | -4.17 | -11.48 |
| cross_room | `feat_dyn_cir_lag0` | -8.56 | -17.55 |
| cross_room | `feat_cross_phase_lag0` | -6.67 | -8.75 |

## large_18 / static_root_9

| Level | Feature | large_18 relative (%) | static_root_9 relative (%) | large_18 root (%) |
|---|---|---:|---:|---:|
| within_recording_block | `feat_mag` | +16.95 | +7.97 | +9.57 |
| within_recording_block | `feat_dyn_cir` | +23.33 | +11.56 | +16.19 |
| within_recording_block | `feat_cross_phase` | +23.08 | +6.51 | +18.18 |
| within_recording_block | `feat_combined` | +28.27 | +13.73 | +21.20 |
| within_room_cross_subject | `feat_mag` | -1.24 | -15.91 | -25.58 |
| within_room_cross_subject | `feat_dyn_cir` | -1.86 | -18.43 | -55.42 |
| within_room_cross_subject | `feat_cross_phase` | -0.46 | -11.50 | -17.48 |
| within_room_cross_subject | `feat_combined` | -2.28 | -23.83 | -63.81 |
| cross_room | `feat_mag` | -3.35 | -26.10 | -16.99 |
| cross_room | `feat_dyn_cir` | -2.43 | -21.00 | -29.13 |
| cross_room | `feat_cross_phase` | -1.22 | -18.65 | -14.12 |
| cross_room | `feat_combined` | -3.57 | -29.27 | -42.99 |

## 防伪对照

Level 1 block 中把测试段的 50 帧特征在录像内随机打乱，标签保持原序；Level 2/3 对每个测试录像同样在输入特征上打乱。以下是 lag4 主特征在 Level 3 的原序 → shuffle：

| Feature | 原序 relative / root (%) | Shuffle relative / root (%) |
|---|---:|---:|
| `feat_mag` | -10.93 / -16.99 | -12.56 / -17.06 |
| `feat_dyn_cir` | -8.62 / -29.13 | -9.82 / -28.74 |
| `feat_cross_phase` | -7.03 / -14.12 | -7.09 / -13.86 |
| `feat_combined` | -12.14 / -42.99 | -13.56 / -42.72 |

随机打乱在跨房间上没有把负 recovery 恢复为正，说明负结果不是简单由逐帧顺序排列造成；它也不能证明存在可迁移的跨帧机制。

## 配对检验和解释

Level 2/3 使用 9 名受试者作配对单位，进行双侧精确符号翻转；同一报告对全部指标做 Holm 校正。以 `feat_cross_phase` 相对 `feat_mag` 的构型 recovery 为例，Level 2 的平均提升为 +1.99 pp，Level 3 为 +3.90 pp，但校正后不应据此宣称稳定收益。与零动态基线相比，所有跨人和跨房间主结果仍为负。

这一步给出的信息上限很清楚：跨子载波复数相位干涉和跨天线互谱在固定录像几何中确实保留了比幅值谱更多的构型/根位移信息；但这些线索不能直接用一个全局线性映射跨越人物和房间变化。下一步应把相位特征用于估计局部运动约束或房间/人物条件化的观测投影，再与姿态锚点结合，而不是继续增加无条件解码器容量。

## 复现

```powershell
python -B my_method/ComplexSpatialProbe/test_probe.py
python -B -u my_method/ComplexSpatialProbe/probe.py --workers 4
```

完整结果：[complex_spatial_probe_E01_E03.json](./complex_spatial_probe_E01_E03.json)。